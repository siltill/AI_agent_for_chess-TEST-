from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional
import json
import random
import threading
import time

from .analysis import classify_move_quality, generate_game_report
from .engine_providers import build_provider
from .engine import GameState
from .evaluation import evaluate_white
from .learning import LearningDatabase
from .move import Move

Mode = str
Side = str
ProgressCallback = Callable[[int, int, dict], None]
OPENING_POOL_DEFAULT: list[list[str]] = [
    ["e2e4", "c7c5"],
    ["e2e4", "e7e5", "g1f3", "b8c6"],
    ["d2d4", "d7d5", "c2c4"],
    ["d2d4", "g8f6", "c2c4", "e7e6"],
    ["c2c4", "e7e5"],
    ["g1f3", "d7d5", "g2g3"],
]
SEARCH_HARD_TIMEOUT_GRACE_SEC = 1.2


@dataclass(slots=True)
class AgentConfig:
    name: str
    depth: int
    time_limit: float
    use_learning: bool = True
    version: str = "v1"


class MatchRunner:
    def __init__(
        self,
        learning_db: Optional[LearningDatabase] = None,
        reports_dir: str | Path = "FinalProject/AI_Compare/reports",
    ) -> None:
        self.learning_db = learning_db
        self.reports_dir = Path(reports_dir)

    def _build_agent(self, config: AgentConfig):
        learning_path = self.learning_db.path if self.learning_db else None
        return build_provider(
            name=config.name,
            depth=config.depth,
            time_limit=config.time_limit,
            learning_data_path=learning_path,
            learning_db=self.learning_db,
            version_name=config.version,
        )

    @staticmethod
    def _match_move(candidate: Optional[Move], legal_moves: list[Move]) -> Optional[Move]:
        if candidate is None:
            return None
        for move in legal_moves:
            if move.same_core(candidate):
                return move
        return None

    @staticmethod
    def _match_uci(state: GameState, uci: str) -> Optional[Move]:
        for move in state.generate_legal_moves():
            if move.uci() == uci:
                return move
        return None

    @staticmethod
    def _fallback_info(
        side: Side,
        agent_name: str,
        fallback_move: Move,
        reason: str,
        elapsed: float,
    ) -> dict:
        return {
            "model": agent_name,
            "side": side,
            "depth_reached": 0,
            "nodes": 0,
            "score": 0,
            "time_sec": elapsed,
            "selected_move": fallback_move.uci(),
            "pv_line": [fallback_move.uci()],
            "depth_details": [],
            "root_candidates": [{"move": fallback_move.uci(), "score": 0, "effective_score": 0}],
            "search_stats": {"fallback_triggered": 1, "fallback_reason": reason},
            "confidence": 0.20,
        }

    def _safe_choose_move(
        self,
        agent: object,
        snapshot: GameState,
        legal_moves: list[Move],
        side: Side,
        config: AgentConfig,
    ) -> tuple[Move, dict, bool]:
        result: dict[str, object] = {"move": None, "info": {}, "error": None}

        def worker() -> None:
            try:
                move = agent.choose_move(snapshot)  # type: ignore[attr-defined]
                result["move"] = move
                result["info"] = dict(getattr(agent, "last_info", {}) or {})
            except Exception as exc:  # pragma: no cover - defensive
                result["error"] = str(exc)

        start = time.perf_counter()
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        hard_timeout = max(0.3, float(config.time_limit) + SEARCH_HARD_TIMEOUT_GRACE_SEC)
        thread.join(hard_timeout)
        elapsed = max(0.0, time.perf_counter() - start)

        if thread.is_alive():
            fallback = legal_moves[0]
            info = self._fallback_info(side, config.name, fallback, "hard-timeout", elapsed)
            return fallback, info, True

        error_message = result.get("error")
        if isinstance(error_message, str) and error_message:
            fallback = legal_moves[0]
            info = self._fallback_info(side, config.name, fallback, "engine-exception", elapsed)
            return fallback, info, True

        selected = result.get("move")
        info = dict(result.get("info") or {})
        matched = self._match_move(selected if isinstance(selected, Move) else None, legal_moves)
        if matched is None:
            matched = legal_moves[0]
            info = self._fallback_info(side, config.name, matched, "invalid-move", elapsed)
            return matched, info, True
        if not info:
            info = {
                "model": config.name,
                "side": side,
                "time_sec": elapsed,
                "selected_move": matched.uci(),
                "score": 0,
                "root_candidates": [],
                "depth_details": [],
            }
        return matched, info, False

    def _apply_opening_line(self, state: GameState, opening_line: list[str]) -> list[str]:
        applied: list[str] = []
        for uci in opening_line:
            move = self._match_uci(state, uci)
            if move is None:
                break
            state.make_move(move)
            applied.append(uci)
        return applied

    @staticmethod
    def _choose_diverse_opening(
        opening_pool: list[list[str]],
        usage: dict[tuple[str, ...], int],
    ) -> list[str]:
        if not opening_pool:
            return []
        weighted: list[tuple[float, list[str]]] = []
        for line in opening_pool:
            key = tuple(line)
            seen = usage.get(key, 0)
            weight = 1.0 / (1.0 + seen)
            weighted.append((weight, line))
        total = sum(weight for weight, _ in weighted)
        pick = random.random() * total
        cumulative = 0.0
        for weight, line in weighted:
            cumulative += weight
            if cumulative >= pick:
                return list(line)
        return list(weighted[-1][1])

    @staticmethod
    def _material_snapshot(state: GameState) -> tuple[int, int]:
        piece_count = 0
        non_pawn_material = 0
        for row in state.board:
            for piece in row:
                if piece == ".":
                    continue
                piece_count += 1
                piece_type = piece.upper()
                if piece_type == "Q":
                    non_pawn_material += 900
                elif piece_type == "R":
                    non_pawn_material += 500
                elif piece_type in {"B", "N"}:
                    non_pawn_material += 300
        return piece_count, non_pawn_material

    def play_ai_game(
        self,
        white_config: AgentConfig,
        black_config: AgentConfig,
        mode: Mode = "ai_vs_ai",
        max_plies: int = 300,
        save_report: bool = True,
        report_detail_mode: str = "advanced",
        opening_line: Optional[list[str]] = None,
    ) -> dict:
        state = GameState()
        white_ai = self._build_agent(white_config)
        black_ai = self._build_agent(black_config)

        moves: list[dict] = []
        training_rows: list[dict] = []
        game_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        status = "ongoing"
        game_started = time.perf_counter()
        applied_opening = self._apply_opening_line(state, opening_line or [])

        for ply in range(1, max_plies + 1):
            legal_moves = state.generate_legal_moves()
            status = state.get_game_status(legal_moves=legal_moves)
            if status != "ongoing":
                break

            side: Side = "white" if state.white_to_move else "black"
            agent = white_ai if side == "white" else black_ai
            config = white_config if side == "white" else black_config
            position_sig = state.position_signature()
            eval_before_cp = evaluate_white(state)

            snapshot = state.clone()
            actual_move, info, used_fallback = self._safe_choose_move(
                agent=agent,
                snapshot=snapshot,
                legal_moves=legal_moves,
                side=side,
                config=config,
            )
            if not legal_moves:
                status = state.get_game_status(legal_moves=legal_moves)
                break

            chosen_score = int(info.get("score", 0) or 0)
            root_candidates = list(info.get("root_candidates") or [])
            if root_candidates:
                best_candidate_score = int(max(int(c.get("score", 0) or 0) for c in root_candidates))
                played_candidates = [c for c in root_candidates if str(c.get("move")) == actual_move.uci()]
                played_score = int(played_candidates[0].get("score", chosen_score) if played_candidates else chosen_score)
                quality_loss = max(0, best_candidate_score - played_score)
                best_alt_move = str(root_candidates[0].get("move", "-"))
            else:
                played_score = chosen_score
                quality_loss = None
                best_alt_move = "-"

            state.make_move(actual_move)
            eval_white_cp = evaluate_white(state)
            eval_delta_cp = eval_white_cp - eval_before_cp
            piece_count, non_pawn_material = self._material_snapshot(state)
            quality_basis = quality_loss if quality_loss is not None else abs(eval_delta_cp)
            quality_label = classify_move_quality(quality_basis)
            pv_line = " ".join(info.get("pv_line") or []) if info.get("pv_line") else "-"
            search_time_sec = float(info.get("time_sec", 0.0) or 0.0)
            confidence = float(info.get("confidence", 0.5) or 0.5)
            subjective_reasoning = {
                "provider": info.get("model", config.name),
                "root_candidates": list(info.get("root_candidates") or []),
                "depth_details": list(info.get("depth_details") or []),
            }

            move_row = {
                "ply": ply,
                "side": side,
                "move": actual_move.uci(),
                "agent": config.name,
                "eval_before_cp": eval_before_cp,
                "eval_white_cp": eval_white_cp,
                "eval_delta_cp": eval_delta_cp,
                "search_score_cp": played_score,
                "quality_loss_cp": quality_loss,
                "quality_label": quality_label,
                "best_alt_move": best_alt_move,
                "pv_line": pv_line,
                "subjective_eval_cp": chosen_score,
                "subjective_confidence": confidence,
                "subjective_reasoning": subjective_reasoning,
                "subjective_planned_line": list(info.get("pv_line") or []),
                "search_time_sec": search_time_sec,
                "piece_count": piece_count,
                "non_pawn_material": non_pawn_material,
                "used_fallback": used_fallback,
                "ai_info": info,
            }
            moves.append(move_row)

            training_rows.append(
                {
                    "position": position_sig,
                    "move": actual_move.uci(),
                    "side": side,
                    "eval_cp": played_score,
                    "eval_before_cp": eval_before_cp,
                    "eval_after_cp": eval_white_cp,
                    "eval_delta_cp": eval_delta_cp,
                    "quality_label": quality_label,
                    "quality_loss_cp": quality_loss,
                    "best_move": best_alt_move,
                    "pv_line": pv_line,
                    "subjective_confidence": confidence,
                    "piece_count": piece_count,
                    "non_pawn_material": non_pawn_material,
                    "ply": ply,
                    "agent": config.name,
                    "agent_version": config.version,
                    "opponent_agent": black_config.name if side == "white" else white_config.name,
                    "opponent_version": black_config.version if side == "white" else white_config.version,
                    "scenario": mode,
                    "top_candidates": [
                        {
                            "move": c.get("move"),
                            "score": c.get("score"),
                            "effective_score": c.get("effective_score"),
                        }
                        for c in root_candidates[:5]
                    ],
                }
            )

            status = state.get_game_status()
            if status != "ongoing":
                break

        if status == "ongoing":
            status = "draw_max_plies"

        result = self._result_from_status(status)

        record = {
            "game_id": game_id,
            "mode": mode,
            "status": status,
            "result": result,
            "total_plies": len(moves),
            "total_duration_sec": max(0.0, time.perf_counter() - game_started),
            "final_eval_cp": evaluate_white(state),
            "moves": moves,
            "white": {
                "agent": white_config.name,
                "version": white_config.version,
                "depth": white_config.depth,
                "time_limit": white_config.time_limit,
                "learning": white_config.use_learning,
            },
            "black": {
                "agent": black_config.name,
                "version": black_config.version,
                "depth": black_config.depth,
                "time_limit": black_config.time_limit,
                "learning": black_config.use_learning,
            },
            "simulation_metadata": {
                "opening_seed_line": applied_opening,
            },
        }

        report_path = None
        opening_name = ""
        if save_report:
            report_path = generate_game_report(
                record,
                self.reports_dir,
                detail_mode=report_detail_mode,
            )
            json_report_path = Path(str(report_path).replace(".html", ".json"))
            if json_report_path.exists():
                try:
                    opening_name = str(
                        json.loads(json_report_path.read_text(encoding="utf-8")).get("opening_name", "")
                    )
                except Exception:
                    opening_name = ""
        record["report_path"] = str(report_path) if report_path else None

        training_saved = 0
        if self.learning_db and training_rows:
            for row in training_rows:
                row["report_path"] = record["report_path"]
                row["opening_name"] = opening_name
            training_saved = self.learning_db.append_game(training_rows, result)
        record["training_rows_saved"] = training_saved
        return record

    @staticmethod
    def _result_from_status(status: str) -> str:
        if status == "checkmate_white":
            return "white_win"
        if status == "checkmate_black":
            return "black_win"
        return "draw"

    def simulate(
        self,
        games: int,
        white_config: AgentConfig,
        black_config: AgentConfig,
        max_plies: int = 300,
        save_reports: bool = False,
        report_detail_mode: str = "advanced",
        opening_pool: Optional[list[list[str]]] = None,
        mode_name: str = "simulation",
        progress_callback: Optional[ProgressCallback] = None,
    ) -> dict:
        summary = {
            "games": games,
            "white_wins": 0,
            "black_wins": 0,
            "draws": 0,
            "avg_plies": 0.0,
            "records": [],
        }
        total_plies = 0
        opening_usage: dict[tuple[str, ...], int] = {}
        pool = opening_pool or OPENING_POOL_DEFAULT
        for index in range(1, games + 1):
            opening_line = self._choose_diverse_opening(pool, opening_usage)
            opening_usage[tuple(opening_line)] = opening_usage.get(tuple(opening_line), 0) + 1
            record = self.play_ai_game(
                white_config=white_config,
                black_config=black_config,
                mode=mode_name,
                max_plies=max_plies,
                save_report=save_reports,
                report_detail_mode=report_detail_mode,
                opening_line=opening_line,
            )
            summary["records"].append(record)
            total_plies += int(record["total_plies"])
            result = record["result"]
            if result == "white_win":
                summary["white_wins"] += 1
            elif result == "black_win":
                summary["black_wins"] += 1
            else:
                summary["draws"] += 1
            if progress_callback:
                progress_callback(index, games, record)

        summary["avg_plies"] = (total_plies / games) if games > 0 else 0.0
        return summary
