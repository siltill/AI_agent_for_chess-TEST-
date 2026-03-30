from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from .engine import GameState
from .engine_providers import EngineProvider, build_provider
from .move import Move

MATE_SCORE = 100_000


@dataclass(slots=True)
class JudgeConfig:
    depth: int = 5
    time_limit: float = 1.0
    version_name: str = "judge_v1"


def to_fen(state: GameState) -> str:
    ranks: list[str] = []
    for row in state.board:
        empty = 0
        rank_chars: list[str] = []
        for piece in row:
            if piece == ".":
                empty += 1
                continue
            if empty > 0:
                rank_chars.append(str(empty))
                empty = 0
            rank_chars.append(piece)
        if empty > 0:
            rank_chars.append(str(empty))
        ranks.append("".join(rank_chars))

    side = "w" if state.white_to_move else "b"
    rights = []
    if state.castling_rights.wk:
        rights.append("K")
    if state.castling_rights.wq:
        rights.append("Q")
    if state.castling_rights.bk:
        rights.append("k")
    if state.castling_rights.bq:
        rights.append("q")
    castling = "".join(rights) if rights else "-"
    if state.en_passant_target is None:
        en_passant = "-"
    else:
        row, col = state.en_passant_target
        en_passant = f"{chr(ord('a') + col)}{8 - row}"
    return (
        f"{'/'.join(ranks)} {side} {castling} {en_passant} "
        f"{state.halfmove_clock} {state.fullmove_number}"
    )


def _material_score_white(state: GameState) -> int:
    values = {"P": 100, "N": 320, "B": 330, "R": 500, "Q": 900, "K": 0}
    score = 0
    for row in state.board:
        for piece in row:
            if piece == ".":
                continue
            value = values.get(piece.upper(), 0)
            score += value if piece.isupper() else -value
    return score


def _convert_rel_to_white(eval_cp: int, side_to_move_white: bool) -> int:
    return int(eval_cp) if side_to_move_white else -int(eval_cp)


def _classification(loss_cp: int) -> str:
    loss = abs(int(loss_cp))
    if loss <= 10:
        return "best"
    if loss <= 40:
        return "strong"
    if loss <= 90:
        return "good"
    if loss <= 180:
        return "inaccuracy"
    if loss <= 320:
        return "mistake"
    return "blunder"


def _confidence_target(label: str) -> float:
    return {
        "best": 0.92,
        "strong": 0.84,
        "good": 0.72,
        "inaccuracy": 0.45,
        "mistake": 0.30,
        "blunder": 0.15,
    }.get(label, 0.5)


def _judge_verdict_text(label: str, cp_loss: int, best_move: str, caused: dict[str, bool]) -> str:
    if caused.get("mating_threat"):
        return f"This move allows a forced mating threat. Better was {best_move}."
    if caused.get("material_loss") and cp_loss >= 900:
        return f"This move likely drops major material (often a queen) within a few moves. Better was {best_move}."
    if caused.get("material_loss"):
        return f"This move loses material and worsens the position. Better was {best_move}."
    if caused.get("forced_loss"):
        return f"This move leads to a near-forced losing position. Better was {best_move}."
    if caused.get("tactical_collapse"):
        return f"This move creates a tactical collapse (fork/skewer/discovered tactic risk). Better was {best_move}."
    if label == "best":
        return "Objectively best move in this position."
    if label == "strong":
        return "Strong practical move close to the best line."
    if label == "good":
        return "Good move with only a small objective concession."
    if label == "inaccuracy":
        return f"Inaccuracy: a stronger move was available ({best_move})."
    if label == "mistake":
        return f"Mistake: this move significantly worsens the position. Better was {best_move}."
    if caused.get("positional_deterioration"):
        return f"Blunder: this move causes major long-term positional damage. Better was {best_move}."
    return f"Blunder: this move causes a large objective collapse. Better was {best_move}."


def _match_uci_move(state: GameState, uci: str) -> Optional[Move]:
    for move in state.generate_legal_moves():
        if move.uci() == uci:
            return move
    return None


class Judge:
    def __init__(self, config: Optional[JudgeConfig] = None) -> None:
        self.config = config or JudgeConfig()
        self.provider: EngineProvider = build_provider(
            name="improved",
            depth=self.config.depth,
            time_limit=self.config.time_limit,
            version_name=self.config.version_name,
        )

    def analyze_position(self, state: GameState) -> dict[str, Any]:
        stats = self.provider.analyze_position(state.clone())
        return {
            "provider": "judge",
            "version": self.config.version_name,
            "best_move": stats.get("selected_move"),
            "eval_cp_rel": int(stats.get("score", 0) or 0),
            "depth": int(stats.get("depth_reached", 0) or 0),
            "nodes": int(stats.get("nodes", 0) or 0),
            "nps": (
                float(stats.get("nodes", 0) or 0) / float(stats.get("time_sec", 0.0) or 1e-9)
                if float(stats.get("time_sec", 0.0) or 0.0) > 0
                else 0.0
            ),
            "time_sec": float(stats.get("time_sec", 0.0) or 0.0),
            "pv_line": list(stats.get("pv_line") or []),
            "candidates": list(stats.get("root_candidates") or []),
            "confidence": float(stats.get("confidence", 0.5) or 0.5),
        }

    def analyze_game(self, record: dict[str, Any]) -> dict[str, Any]:
        state = GameState()
        moves = list(record.get("moves") or [])
        judged_moves: list[dict[str, Any]] = []
        white_series: list[int] = []

        for row in moves:
            move_uci = str(row.get("move", ""))
            side = "white" if state.white_to_move else "black"
            move = _match_uci_move(state, move_uci)
            if move is None:
                legal = state.generate_legal_moves()
                if not legal:
                    break
                move = legal[0]
                move_uci = move.uci()

            fen_before = to_fen(state)
            material_before = _material_score_white(state)
            before = self.analyze_position(state)
            best_move = str(before.get("best_move") or "-")
            best_eval_rel = int(before.get("eval_cp_rel", 0) or 0)
            best_eval_white = _convert_rel_to_white(best_eval_rel, state.white_to_move)
            alternatives = [str(c.get("move")) for c in before.get("candidates", [])[:3] if c.get("move")]

            state.make_move(move)
            fen_after = to_fen(state)
            material_after = _material_score_white(state)
            after = self.analyze_position(state)
            after_eval_white = _convert_rel_to_white(int(after.get("eval_cp_rel", 0) or 0), state.white_to_move)
            opponent_context = {
                "opponent_to_move": "white" if state.white_to_move else "black",
                "opponent_eval_cp_rel": int(after.get("eval_cp_rel", 0) or 0),
                "opponent_best_reply": str(after.get("best_move") or "-"),
                "opponent_pv": list(after.get("pv_line") or []),
            }

            if side == "white":
                cp_loss = max(0, best_eval_white - after_eval_white)
            else:
                cp_loss = max(0, after_eval_white - best_eval_white)
            label = _classification(cp_loss)
            white_series.append(after_eval_white)
            move_no = int((int(row.get("ply", len(judged_moves) + 1)) + 1) // 2)
            phase = "Opening" if move_no <= 10 else ("Middlegame" if move_no <= 35 else "Endgame")

            subjective = {
                "provider": str(
                    row.get("agent")
                    or row.get("ai_info", {}).get("model")
                    or ("Human" if row.get("agent", "").lower() == "human" else "Unknown")
                ),
                "eval_cp": int(row.get("subjective_eval_cp", row.get("search_score_cp", 0)) or 0),
                "confidence": float(row.get("subjective_confidence", row.get("ai_info", {}).get("confidence", 0.5)) or 0.5),
                "reasoning": row.get("subjective_reasoning", row.get("ai_info", {})),
                "planned_line": list(row.get("subjective_planned_line", row.get("ai_info", {}).get("pv_line", [])) or []),
                "fallback_used": bool(row.get("used_fallback", False)),
            }
            target_conf = _confidence_target(label)
            mismatch = abs(float(subjective["confidence"]) - target_conf)

            caused = {
                "material_loss": (material_after < material_before - 120 if side == "white" else material_after > material_before + 120),
                "tactical_collapse": cp_loss >= 280,
                "mating_threat": abs(int(after.get("eval_cp_rel", 0) or 0)) >= MATE_SCORE - 1000,
                "forced_loss": abs(after_eval_white) >= 550,
                "positional_deterioration": 130 <= cp_loss < 280,
            }
            objective_verdict = _judge_verdict_text(label, cp_loss, best_move, caused)

            judged_moves.append(
                {
                    "ply": int(row.get("ply", len(judged_moves) + 1) or len(judged_moves) + 1),
                    "move_no": move_no,
                    "side": side,
                    "move": move_uci,
                    "phase": phase,
                    "fen_before": fen_before,
                    "fen_after": fen_after,
                    "eval_before_cp": best_eval_white,
                    "eval_after_cp": after_eval_white,
                    "eval_delta_cp": after_eval_white - best_eval_white,
                    "best_move": best_move,
                    "alternatives": alternatives,
                    "centipawn_loss": int(cp_loss),
                    "classification": label,
                    "caused": caused,
                    "subjective": subjective,
                    "opponent_context": opponent_context,
                    "judge": {
                        "eval_cp": after_eval_white,
                        "best_move": best_move,
                        "alternatives": alternatives,
                        "classification": label,
                        "centipawn_loss": int(cp_loss),
                        "objective_verdict": objective_verdict,
                        "critical_mistake": False,
                        "point_of_no_return": False,
                        "missed_best_move": best_move if move_uci != best_move else None,
                        "confidence_vs_reality_mismatch": round(mismatch, 3),
                    },
                }
            )

        result = str(record.get("result", "draw"))
        loser = "black" if result == "white_win" else ("white" if result == "black_win" else None)
        losing_moves = [m for m in judged_moves if loser and m["side"] == loser]
        critical_move: Optional[dict[str, Any]] = None
        if losing_moves:
            critical_move = max(losing_moves, key=lambda m: int(m["centipawn_loss"]))
            critical_move["judge"]["critical_mistake"] = True

            threshold = -260 if loser == "white" else 260
            for move in losing_moves:
                eval_after = int(move["judge"]["eval_cp"])
                if (loser == "white" and eval_after <= threshold) or (loser == "black" and eval_after >= threshold):
                    move["judge"]["point_of_no_return"] = True
                    break

        return {
            "judge": {
                "provider": "AI_Improved",
                "version": self.config.version_name,
                "depth": self.config.depth,
                "time_limit": self.config.time_limit,
            },
            "moves": judged_moves,
            "critical_ply": int(critical_move["ply"]) if critical_move else None,
            "eval_series_white_cp": white_series,
        }
