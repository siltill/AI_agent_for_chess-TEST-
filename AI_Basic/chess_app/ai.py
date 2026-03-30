from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from .constants import PIECE_VALUES, piece_square_bonus
from .engine import GameState
from .move import Move

MATE_SCORE = 100_000
DRAW_SCORE = 0
INF_SCORE = 1_000_000
MATE_THRESHOLD = MATE_SCORE - 1000
MAX_PLY = 64

LOGGER = logging.getLogger("FinalProject.ChessAI")
if not LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s [%(name)s] %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    LOGGER.addHandler(_handler)
LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False


@dataclass(slots=True)
class TTEntry:
    depth: int
    score: int
    flag: str
    best_move: Optional[Move]


class ChessAI:
    def __init__(
        self,
        max_depth: int = 4,
        time_limit: float = 2.5,
        enable_time_logs: bool = True,
    ) -> None:
        self.max_depth = max_depth
        self.time_limit = time_limit
        self.enable_time_logs = enable_time_logs
        self._start_time = 0.0
        self._stop_search = False
        self._nodes = 0
        self._tt: Dict[tuple, TTEntry] = {}
        self.last_info = self._new_last_info()

    @staticmethod
    def _new_last_info() -> dict[str, Any]:
        return {
            "side": "",
            "legal_moves": 0,
            "depth_reached": 0,
            "nodes": 0,
            "score": 0,
            "time_sec": 0.0,
            "selected_move": None,
            "stopped_by_time": False,
            "pv_line": [],
            "depth_details": [],
            "root_candidates": [],
        }

    def _log(self, message: str, *args: object) -> None:
        if self.enable_time_logs:
            LOGGER.info(message, *args)

    @staticmethod
    def _emit_progress(callback: Optional[Callable[[dict[str, Any]], None]], payload: dict[str, Any]) -> None:
        if callback is None:
            return
        try:
            callback(payload)
        except Exception:
            return

    @staticmethod
    def _is_mate_score(score: int) -> bool:
        return abs(score) >= MATE_THRESHOLD

    @staticmethod
    def _mate_distance(score: int) -> Optional[int]:
        if abs(score) < MATE_THRESHOLD:
            return None
        return max(1, (MATE_SCORE - abs(score) + 1) // 2)

    @staticmethod
    def _tt_encode_score(score: int, ply: int) -> int:
        if score >= MATE_THRESHOLD:
            return score + ply
        if score <= -MATE_THRESHOLD:
            return score - ply
        return score

    @staticmethod
    def _tt_decode_score(score: int, ply: int) -> int:
        if score >= MATE_THRESHOLD:
            return score - ply
        if score <= -MATE_THRESHOLD:
            return score + ply
        return score

    def choose_move(
        self,
        state: GameState,
        progress_callback: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> Optional[Move]:
        self._start_time = time.perf_counter()
        self._stop_search = False
        self._nodes = 0
        self.last_info = self._new_last_info()

        side = "white" if state.white_to_move else "black"
        legal_moves = state.generate_legal_moves()
        self.last_info["side"] = side
        self.last_info["legal_moves"] = len(legal_moves)
        self._emit_progress(
            progress_callback,
            {
                "progress_phase": "start",
                "side": side,
                "legal_moves": len(legal_moves),
            },
        )
        if not legal_moves:
            self._log("Search skipped: no legal moves available.")
            self._emit_progress(
                progress_callback,
                {
                    "progress_phase": "end",
                    "side": side,
                    "legal_moves": 0,
                    "depth_reached": 0,
                    "nodes": 0,
                    "score": 0,
                    "time_sec": 0.0,
                    "selected_move": None,
                    "pv_line": [],
                    "depth_details": [],
                    "root_candidates": [],
                },
            )
            return None

        if len(legal_moves) == 1:
            forced = legal_moves[0]
            self.last_info["depth_reached"] = 0
            self.last_info["score"] = 0
            self.last_info["nodes"] = 0
            self.last_info["time_sec"] = time.perf_counter() - self._start_time
            self.last_info["selected_move"] = forced.uci()
            self.last_info["pv_line"] = [forced.uci()]
            self.last_info["root_candidates"] = [{"move": forced.uci(), "score": 0, "rank": 1}]
            self._emit_progress(
                progress_callback,
                {
                    "progress_phase": "end",
                    "side": side,
                    "legal_moves": 1,
                    "depth_reached": 0,
                    "nodes": 0,
                    "score": 0,
                    "time_sec": self.last_info["time_sec"],
                    "selected_move": forced.uci(),
                    "pv_line": [forced.uci()],
                    "depth_details": [],
                    "root_candidates": list(self.last_info["root_candidates"]),
                },
            )
            return forced

        best_move = legal_moves[0]
        best_score = -INF_SCORE
        self._log(
            "Search start: side=%s max_depth=%d time_limit=%.2fs legal_moves=%d",
            side,
            self.max_depth,
            self.time_limit,
            len(legal_moves),
        )

        for depth in range(1, self.max_depth + 1):
            if self._time_exceeded():
                self.last_info["stopped_by_time"] = True
                break
            depth_start = time.perf_counter()
            nodes_before = self._nodes
            score, move, depth_candidates, interrupted = self._search_root(state, depth)
            depth_time = time.perf_counter() - depth_start
            depth_nodes = self._nodes - nodes_before
            nps = (depth_nodes / depth_time) if depth_time > 0 else 0.0
            self.last_info["depth_details"].append(
                {
                    "depth": depth,
                    "best_move": move.uci() if move else None,
                    "best_score": score if move else None,
                    "nodes": depth_nodes,
                    "time_sec": depth_time,
                    "nps": nps,
                    "interrupted": interrupted,
                    "candidates": depth_candidates,
                    "is_mate_score": self._is_mate_score(score) if move else False,
                    "mate_distance": self._mate_distance(score) if move else None,
                }
            )
            if self._stop_search:
                self.last_info["stopped_by_time"] = True
                self._log(
                    "Depth %d interrupted: depth_time=%.3fs total_time=%.3fs",
                    depth,
                    depth_time,
                    time.perf_counter() - self._start_time,
                )
                break
            if move is not None:
                keep_previous_mate = self._is_mate_score(best_score) and not self._is_mate_score(score)
                if keep_previous_mate:
                    if self.last_info["depth_details"]:
                        self.last_info["depth_details"][-1]["mate_guard_kept_previous"] = True
                    self._log(
                        (
                            "Mate stability guard: preserving previous mate score=%d at depth %d; "
                            "new depth %d produced non-mate score=%d"
                        ),
                        best_score,
                        max(0, depth - 1),
                        depth,
                        score,
                    )
                else:
                    best_move = move
                    best_score = score
                    self.last_info["depth_reached"] = depth
                    self.last_info["score"] = score
                    self.last_info["root_candidates"] = depth_candidates
                    self.last_info["selected_move"] = move.uci()
                self.last_info["nodes"] = self._nodes
                self.last_info["time_sec"] = time.perf_counter() - self._start_time
                stable_move_uci = best_move.uci() if best_move else move.uci()
                stable_score = best_score
                self._emit_progress(
                    progress_callback,
                    {
                        "progress_phase": "depth",
                        "side": side,
                        "legal_moves": len(legal_moves),
                        "depth_reached": depth,
                        "nodes": self._nodes,
                        "score": stable_score,
                        "time_sec": self.last_info["time_sec"],
                        "selected_move": stable_move_uci,
                        "pv_line": [stable_move_uci],
                        "depth_details": list(self.last_info["depth_details"]),
                        "root_candidates": list(self.last_info.get("root_candidates") or depth_candidates),
                    },
                )
                self._log(
                    "Depth %d done: best=%s score=%d depth_nodes=%d depth_time=%.3fs nps=%.0f",
                    depth,
                    stable_move_uci,
                    stable_score,
                    depth_nodes,
                    depth_time,
                    nps,
                )
                mate_distance = self._mate_distance(best_score)
                if mate_distance is not None and mate_distance <= 4:
                    self._log(
                        "Early stop: stable forced mate detected (mate in %d, score=%d).",
                        mate_distance,
                        best_score,
                    )
                    break

        self.last_info["nodes"] = self._nodes
        self.last_info["time_sec"] = time.perf_counter() - self._start_time
        self.last_info["selected_move"] = best_move.uci()
        self.last_info["pv_line"] = [best_move.uci()]
        self._log(
            "Search end: best=%s depth=%d score=%d total_nodes=%d total_time=%.3fs",
            best_move.uci(),
            self.last_info["depth_reached"],
            best_score,
            self._nodes,
            self.last_info["time_sec"],
        )
        self._emit_progress(
            progress_callback,
            {
                "progress_phase": "end",
                "side": side,
                "legal_moves": len(legal_moves),
                "depth_reached": int(self.last_info.get("depth_reached", 0) or 0),
                "nodes": int(self.last_info.get("nodes", 0) or 0),
                "score": int(self.last_info.get("score", 0) or 0),
                "time_sec": float(self.last_info.get("time_sec", 0.0) or 0.0),
                "selected_move": str(self.last_info.get("selected_move") or ""),
                "pv_line": list(self.last_info.get("pv_line") or []),
                "depth_details": list(self.last_info.get("depth_details") or []),
                "root_candidates": list(self.last_info.get("root_candidates") or []),
            },
        )
        return best_move

    def _search_root(
        self,
        state: GameState,
        depth: int,
    ) -> tuple[int, Optional[Move], list[dict[str, Any]], bool]:
        alpha = -INF_SCORE
        beta = INF_SCORE
        best_score = -INF_SCORE
        best_move: Optional[Move] = None
        interrupted = False

        key = state.hash_key()
        tt_move = self._tt[key].best_move if key in self._tt else None
        legal_moves = state.generate_legal_moves()
        ordered_moves = self._order_moves(state, legal_moves, tt_move)
        candidate_details: list[dict[str, Any]] = []

        for search_index, move in enumerate(ordered_moves, start=1):
            if self._time_exceeded():
                self._stop_search = True
                interrupted = True
                break

            order_score = self._move_order_score(state, move, tt_move)
            move_start = time.perf_counter()
            nodes_before_move = self._nodes
            state.make_move(move)
            score = -self._negamax(state, depth - 1, -beta, -alpha, 1)
            state.undo_move()
            move_time = time.perf_counter() - move_start
            move_nodes = self._nodes - nodes_before_move

            if self._stop_search:
                interrupted = True
                break

            candidate_details.append(
                {
                    "move": move.uci(),
                    "score": score,
                    "nodes": move_nodes,
                    "time_sec": move_time,
                    "order_score": order_score,
                    "search_index": search_index,
                }
            )
            if score > best_score:
                best_score = score
                best_move = move
            if score > alpha:
                alpha = score

        if best_move is None and legal_moves:
            best_move = legal_moves[0]

        ranked_candidates = sorted(candidate_details, key=lambda item: int(item["score"]), reverse=True)
        for rank, candidate in enumerate(ranked_candidates, start=1):
            candidate["rank"] = rank

        return best_score, best_move, ranked_candidates, interrupted

    def _negamax(self, state: GameState, depth: int, alpha: int, beta: int, ply: int) -> int:
        if self._stop_search:
            return 0
        self._nodes += 1
        if ply >= MAX_PLY - 1:
            return self._evaluate_for_side_to_move(state)
        if (self._nodes & 511) == 0 and self._time_exceeded():
            self._stop_search = True
            return 0

        original_alpha = alpha
        key = state.hash_key()
        tt_entry = self._tt.get(key)
        if tt_entry and tt_entry.depth >= depth:
            tt_score = self._tt_decode_score(tt_entry.score, ply)
            if tt_entry.flag == "EXACT":
                return tt_score
            if tt_entry.flag == "LOWER":
                alpha = max(alpha, tt_score)
            elif tt_entry.flag == "UPPER":
                beta = min(beta, tt_score)
            if alpha >= beta:
                return tt_score

        legal_moves = state.generate_legal_moves()
        if not legal_moves:
            if state.is_in_check(state.white_to_move):
                return -MATE_SCORE + ply
            return DRAW_SCORE

        if depth == 0:
            return self._quiescence(state, alpha, beta, 4)

        ordered_moves = self._order_moves(state, legal_moves, tt_entry.best_move if tt_entry else None)
        best_score = -INF_SCORE
        best_move: Optional[Move] = None

        for move in ordered_moves:
            state.make_move(move)
            score = -self._negamax(state, depth - 1, -beta, -alpha, ply + 1)
            state.undo_move()

            if self._stop_search:
                return 0
            if score > best_score:
                best_score = score
                best_move = move
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break

        flag = "EXACT"
        if best_score <= original_alpha:
            flag = "UPPER"
        elif best_score >= beta:
            flag = "LOWER"

        self._tt[key] = TTEntry(
            depth=depth,
            score=self._tt_encode_score(best_score, ply),
            flag=flag,
            best_move=best_move,
        )
        return best_score

    def _quiescence(self, state: GameState, alpha: int, beta: int, depth: int) -> int:
        if self._stop_search:
            return alpha
        self._nodes += 1
        if (self._nodes & 511) == 0 and self._time_exceeded():
            self._stop_search = True
            return alpha
        stand_pat = self._evaluate_for_side_to_move(state)
        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat
        if depth == 0:
            return alpha

        legal_moves = state.generate_legal_moves()
        tactical_moves = [
            m for m in legal_moves if m.captured_piece != "." or m.is_en_passant or m.promotion is not None
        ]
        ordered_moves = self._order_moves(state, tactical_moves, None)

        for move in ordered_moves:
            if self._time_exceeded():
                self._stop_search = True
                return alpha
            state.make_move(move)
            score = -self._quiescence(state, -beta, -alpha, depth - 1)
            state.undo_move()

            if score >= beta:
                return beta
            if score > alpha:
                alpha = score

        return alpha

    def _evaluate_for_side_to_move(self, state: GameState) -> int:
        white_score = self._evaluate_white(state)
        return white_score if state.white_to_move else -white_score

    def _evaluate_white(self, state: GameState) -> int:
        score = 0
        white_bishops = 0
        black_bishops = 0
        white_pawns_per_file = [0] * 8
        black_pawns_per_file = [0] * 8

        for row in range(8):
            for col in range(8):
                piece = state.board[row][col]
                if piece == ".":
                    continue
                value = PIECE_VALUES[piece.upper()] + piece_square_bonus(piece, row, col)
                if piece.isupper():
                    score += value
                    if piece == "B":
                        white_bishops += 1
                    elif piece == "P":
                        white_pawns_per_file[col] += 1
                else:
                    score -= value
                    if piece == "b":
                        black_bishops += 1
                    elif piece == "p":
                        black_pawns_per_file[col] += 1

        if white_bishops >= 2:
            score += 30
        if black_bishops >= 2:
            score -= 30

        score -= self._pawn_structure_penalty(white_pawns_per_file)
        score += self._pawn_structure_penalty(black_pawns_per_file)

        white_mobility = len(state.generate_pseudo_legal_moves(True))
        black_mobility = len(state.generate_pseudo_legal_moves(False))
        score += 3 * (white_mobility - black_mobility)

        if state.white_king_pos in ((7, 6), (7, 2)):
            score += 20
        if state.black_king_pos in ((0, 6), (0, 2)):
            score -= 20

        return score

    @staticmethod
    def _pawn_structure_penalty(pawns_per_file: list[int]) -> int:
        penalty = 0
        for file_index, count in enumerate(pawns_per_file):
            if count > 1:
                penalty += (count - 1) * 12
            if count > 0:
                left = pawns_per_file[file_index - 1] if file_index > 0 else 0
                right = pawns_per_file[file_index + 1] if file_index < 7 else 0
                if left == 0 and right == 0:
                    penalty += 8 * count
        return penalty

    def _order_moves(self, state: GameState, moves: list[Move], tt_move: Optional[Move]) -> list[Move]:
        return sorted(
            moves,
            key=lambda move: self._move_order_score(state, move, tt_move),
            reverse=True,
        )

    def _move_order_score(self, state: GameState, move: Move, tt_move: Optional[Move]) -> int:
        score = 0
        if tt_move and move.same_core(tt_move):
            score += 1_000_000

        moving_piece = state.board[move.start_row][move.start_col]
        if move.captured_piece != ".":
            victim = PIECE_VALUES[move.captured_piece.upper()]
            attacker = PIECE_VALUES[moving_piece.upper()]
            score += 10_000 + (victim * 10) - attacker
        if move.promotion:
            score += 8_000 + PIECE_VALUES[move.promotion]
        if move.is_castling:
            score += 500
        if move.end_row in (3, 4) and move.end_col in (3, 4):
            score += 25
        return score

    def _time_exceeded(self) -> bool:
        return (time.perf_counter() - self._start_time) >= self.time_limit
