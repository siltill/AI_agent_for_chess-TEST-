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
NULL_MOVE_REDUCTION = 2
QUIESCENCE_DEPTH = 4
ASPIRATION_BASE_WINDOW = 40

MODEL_NAME = (
    "Negamax+AlphaBeta+TT+Killer+History+LMR+Aspiration+NullMove+PV"
)

LOGGER = logging.getLogger("FinalProject.AdvancedChessAI")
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
        max_depth: int = 5,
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
        self._history: dict[tuple[int, str, int, int], int] = {}
        self._killer_moves: list[list[Optional[Move]]] = [
            [None, None] for _ in range(MAX_PLY)
        ]

        self._pv_table: list[list[Optional[Move]]] = [
            [None for _ in range(MAX_PLY)] for _ in range(MAX_PLY)
        ]
        self._pv_length: list[int] = [0 for _ in range(MAX_PLY)]

        self._stats = self._new_stats()
        self.last_info = self._new_last_info()

    @staticmethod
    def _new_stats() -> dict[str, int]:
        return {
            "tt_hits": 0,
            "tt_cutoffs": 0,
            "beta_cutoffs": 0,
            "null_prunes": 0,
            "lmr_reductions": 0,
            "killer_updates": 0,
            "history_updates": 0,
            "aspiration_researches": 0,
            "check_extensions": 0,
            "mate_instability_events": 0,
        }

    @staticmethod
    def _new_last_info() -> dict[str, Any]:
        return {
            "model": MODEL_NAME,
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
            "search_stats": {},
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
        self._reset_search_state()
        self.last_info = self._new_last_info()

        side = "white" if state.white_to_move else "black"
        legal_moves = state.generate_legal_moves()
        self.last_info["side"] = side
        self.last_info["legal_moves"] = len(legal_moves)
        self._emit_progress(
            progress_callback,
            {
                "progress_phase": "start",
                "model": MODEL_NAME,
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
                    "model": MODEL_NAME,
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
                    "search_stats": dict(self._stats),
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
            self.last_info["search_stats"] = dict(self._stats)
            self._emit_progress(
                progress_callback,
                {
                    "progress_phase": "end",
                    "model": MODEL_NAME,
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
                    "search_stats": dict(self._stats),
                },
            )
            return forced

        best_move = legal_moves[0]
        best_score = -INF_SCORE
        previous_iteration_score = 0

        self._log(
            "Search start: model=%s side=%s max_depth=%d time_limit=%.2fs legal_moves=%d",
            MODEL_NAME,
            side,
            self.max_depth,
            self.time_limit,
            len(legal_moves),
        )

        for depth in range(1, self.max_depth + 1):
            if self._time_exceeded():
                self.last_info["stopped_by_time"] = True
                break

            depth_start_time = time.perf_counter()
            depth_nodes_before = self._nodes
            depth_candidates: list[dict[str, Any]] = []
            interrupted = False
            move: Optional[Move] = None
            score = -INF_SCORE
            aspiration_researches = 0
            aspiration_fail_mode = "none"
            alpha_start = -INF_SCORE
            beta_start = INF_SCORE
            alpha_end = -INF_SCORE
            beta_end = INF_SCORE

            if depth == 1:
                alpha = -INF_SCORE
                beta = INF_SCORE
                alpha_start = alpha
                beta_start = beta
                score, move, depth_candidates, interrupted = self._search_root(
                    state,
                    depth,
                    alpha,
                    beta,
                    pv_move=None,
                )
                alpha_end = alpha
                beta_end = beta
            else:
                if self._is_mate_score(previous_iteration_score):
                    aspiration_fail_mode = "disabled-near-mate"
                    alpha = -INF_SCORE
                    beta = INF_SCORE
                    alpha_start = alpha
                    beta_start = beta
                    score, move, depth_candidates, interrupted = self._search_root(
                        state,
                        depth,
                        alpha,
                        beta,
                        pv_move=best_move,
                    )
                else:
                    window = ASPIRATION_BASE_WINDOW + (depth * 8)
                    alpha = max(-INF_SCORE, previous_iteration_score - window)
                    beta = min(INF_SCORE, previous_iteration_score + window)
                    alpha_start = alpha
                    beta_start = beta
                    max_aspiration_researches = 8

                    while True:
                        if self._time_exceeded():
                            self._stop_search = True
                            interrupted = True
                            break
                        score, move, depth_candidates, interrupted = self._search_root(
                            state,
                            depth,
                            alpha,
                            beta,
                            pv_move=best_move,
                        )

                        if interrupted:
                            break

                        if score <= alpha:
                            aspiration_fail_mode = "fail-low"
                            aspiration_researches += 1
                            self._stats["aspiration_researches"] += 1
                            if aspiration_researches >= max_aspiration_researches or window >= (INF_SCORE // 2):
                                aspiration_fail_mode = "fallback-full-window"
                                score, move, depth_candidates, interrupted = self._search_root(
                                    state,
                                    depth,
                                    -INF_SCORE,
                                    INF_SCORE,
                                    pv_move=best_move,
                                )
                                break
                            window *= 2
                            alpha = max(-INF_SCORE, score - window)
                            beta = min(INF_SCORE, score + window)
                            continue

                        if score >= beta:
                            aspiration_fail_mode = "fail-high"
                            aspiration_researches += 1
                            self._stats["aspiration_researches"] += 1
                            if aspiration_researches >= max_aspiration_researches or window >= (INF_SCORE // 2):
                                aspiration_fail_mode = "fallback-full-window"
                                score, move, depth_candidates, interrupted = self._search_root(
                                    state,
                                    depth,
                                    -INF_SCORE,
                                    INF_SCORE,
                                    pv_move=best_move,
                                )
                                break
                            window *= 2
                            alpha = max(-INF_SCORE, score - window)
                            beta = min(INF_SCORE, score + window)
                            continue

                        break
                alpha_end = alpha
                beta_end = beta

            depth_time = time.perf_counter() - depth_start_time
            depth_nodes = self._nodes - depth_nodes_before
            nps = (depth_nodes / depth_time) if depth_time > 0 else 0.0
            pv_line = self._pv_line_uci()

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
                    "aspiration_researches": aspiration_researches,
                    "aspiration_fail_mode": aspiration_fail_mode,
                    "alpha_start": alpha_start,
                    "beta_start": beta_start,
                    "alpha_end": alpha_end,
                    "beta_end": beta_end,
                    "pv_line": pv_line,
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
                keep_previous_mate = self._is_mate_score(previous_iteration_score) and not self._is_mate_score(score)
                if keep_previous_mate:
                    self._stats["mate_instability_events"] += 1
                    if self.last_info["depth_details"]:
                        self.last_info["depth_details"][-1]["mate_guard_kept_previous"] = True
                    self._log(
                        (
                            "Mate stability guard: preserving previous mate score=%d at depth %d; "
                            "new depth %d produced non-mate score=%d"
                        ),
                        previous_iteration_score,
                        max(0, depth - 1),
                        depth,
                        score,
                    )
                else:
                    best_move = move
                    best_score = score
                    previous_iteration_score = score
                    self.last_info["depth_reached"] = depth
                    self.last_info["score"] = score
                    self.last_info["pv_line"] = pv_line
                    self.last_info["root_candidates"] = depth_candidates
                    self.last_info["selected_move"] = move.uci()
                self.last_info["nodes"] = self._nodes
                self.last_info["time_sec"] = time.perf_counter() - self._start_time
                stable_move_uci = best_move.uci() if best_move else move.uci()
                stable_score = previous_iteration_score if keep_previous_mate else score
                stable_pv = list(self.last_info.get("pv_line") or pv_line)
                self._emit_progress(
                    progress_callback,
                    {
                        "progress_phase": "depth",
                        "model": MODEL_NAME,
                        "side": side,
                        "legal_moves": len(legal_moves),
                        "depth_reached": depth,
                        "nodes": self._nodes,
                        "score": stable_score,
                        "time_sec": self.last_info.get("time_sec", time.perf_counter() - self._start_time),
                        "selected_move": stable_move_uci,
                        "pv_line": stable_pv,
                        "depth_details": list(self.last_info["depth_details"]),
                        "root_candidates": list(self.last_info.get("root_candidates") or depth_candidates),
                        "search_stats": dict(self._stats),
                    },
                )
                self._log(
                    (
                        "Depth %d done: best=%s score=%d depth_nodes=%d "
                        "depth_time=%.3fs nps=%.0f re-searches=%d pv=%s"
                    ),
                    depth,
                    move.uci(),
                    score,
                    depth_nodes,
                    depth_time,
                    nps,
                    aspiration_researches,
                    " ".join(pv_line) if pv_line else "-",
                )
                mate_distance = self._mate_distance(previous_iteration_score)
                if mate_distance is not None and mate_distance <= 4:
                    self._log(
                        "Early stop: stable forced mate detected (mate in %d, score=%d).",
                        mate_distance,
                        previous_iteration_score,
                    )
                    break

        self.last_info["nodes"] = self._nodes
        self.last_info["time_sec"] = time.perf_counter() - self._start_time
        self.last_info["selected_move"] = best_move.uci()
        self.last_info["search_stats"] = dict(self._stats)

        self._log(
            (
                "Search end: best=%s depth=%d score=%d total_nodes=%d "
                "total_time=%.3fs pv=%s"
            ),
            best_move.uci(),
            self.last_info["depth_reached"],
            best_score,
            self._nodes,
            self.last_info["time_sec"],
            " ".join(self.last_info.get("pv_line", [])) or "-",
        )
        self._emit_progress(
            progress_callback,
            {
                "progress_phase": "end",
                "model": MODEL_NAME,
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
                "search_stats": dict(self.last_info.get("search_stats") or {}),
            },
        )
        return best_move

    def _reset_search_state(self) -> None:
        self._start_time = time.perf_counter()
        self._stop_search = False
        self._nodes = 0
        self._stats = self._new_stats()
        self._killer_moves = [[None, None] for _ in range(MAX_PLY)]
        self._pv_length = [0 for _ in range(MAX_PLY)]
        self._pv_table = [[None for _ in range(MAX_PLY)] for _ in range(MAX_PLY)]

    def _search_root(
        self,
        state: GameState,
        depth: int,
        alpha: int,
        beta: int,
        pv_move: Optional[Move],
    ) -> tuple[int, Optional[Move], list[dict[str, Any]], bool]:
        best_score = -INF_SCORE
        best_move: Optional[Move] = None
        interrupted = False
        local_alpha = alpha

        key = state.hash_key()
        tt_move = self._tt[key].best_move if key in self._tt else None
        legal_moves = state.generate_legal_moves()
        ordered_moves = self._order_moves(
            state,
            legal_moves,
            tt_move=tt_move,
            pv_move=pv_move,
            ply=0,
        )
        candidate_details: list[dict[str, Any]] = []

        self._pv_length[0] = 0

        for search_index, move in enumerate(ordered_moves, start=1):
            if self._time_exceeded():
                self._stop_search = True
                interrupted = True
                break

            order_score = self._move_order_score(
                state,
                move,
                tt_move=tt_move,
                pv_move=pv_move,
                ply=0,
            )
            move_start = time.perf_counter()
            nodes_before_move = self._nodes

            state.make_move(move)
            if search_index == 1:
                score = -self._negamax(
                    state,
                    depth - 1,
                    -beta,
                    -local_alpha,
                    ply=1,
                    allow_null=True,
                    is_pv=True,
                )
            else:
                score = -self._negamax(
                    state,
                    depth - 1,
                    -local_alpha - 1,
                    -local_alpha,
                    ply=1,
                    allow_null=True,
                    is_pv=False,
                )
                if score > local_alpha and score < beta:
                    score = -self._negamax(
                        state,
                        depth - 1,
                        -beta,
                        -local_alpha,
                        ply=1,
                        allow_null=True,
                        is_pv=True,
                    )
            state.undo_move()

            move_time = time.perf_counter() - move_start
            move_nodes = self._nodes - nodes_before_move
            score_bound = "exact"
            if score <= alpha:
                score_bound = "upper"
            elif score >= beta:
                score_bound = "lower"

            pv_for_candidate = self._candidate_pv_line(move)

            if self._stop_search:
                interrupted = True
                break

            candidate_details.append(
                {
                    "move": move.uci(),
                    "score": score,
                    "bound": score_bound,
                    "nodes": move_nodes,
                    "time_sec": move_time,
                    "order_score": order_score,
                    "search_index": search_index,
                    "pv_line": pv_for_candidate,
                }
            )

            if score > best_score:
                best_score = score
                best_move = move
                self._set_root_pv(move)

            if score > local_alpha:
                local_alpha = score

            if local_alpha >= beta:
                break

        if best_move is None and legal_moves:
            best_move = legal_moves[0]

        ranked_candidates = sorted(
            candidate_details,
            key=lambda item: int(item["score"]),
            reverse=True,
        )
        for rank, candidate in enumerate(ranked_candidates, start=1):
            candidate["rank"] = rank

        return best_score, best_move, ranked_candidates, interrupted

    def _negamax(
        self,
        state: GameState,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        allow_null: bool,
        is_pv: bool,
    ) -> int:
        if self._stop_search:
            return 0
        self._nodes += 1
        if ply >= MAX_PLY - 1:
            return self._evaluate_for_side_to_move(state)
        if (self._nodes & 511) == 0 and self._time_exceeded():
            self._stop_search = True
            return 0

        self._pv_length[ply] = ply

        original_alpha = alpha
        in_check = state.is_in_check(state.white_to_move)
        if in_check and ply <= 2 and depth > 0:
            depth += 1
            self._stats["check_extensions"] += 1

        key = state.hash_key()
        tt_entry = self._tt.get(key)
        tt_move: Optional[Move] = None
        if tt_entry:
            tt_move = tt_entry.best_move
            tt_score = self._tt_decode_score(tt_entry.score, ply)
            if tt_entry.depth >= depth:
                self._stats["tt_hits"] += 1
                if tt_entry.flag == "EXACT":
                    return tt_score
                if tt_entry.flag == "LOWER":
                    alpha = max(alpha, tt_score)
                elif tt_entry.flag == "UPPER":
                    beta = min(beta, tt_score)
                if alpha >= beta:
                    self._stats["tt_cutoffs"] += 1
                    return tt_score

        if depth <= 0:
            return self._quiescence(state, alpha, beta, QUIESCENCE_DEPTH)

        if (
            allow_null
            and depth >= 3
            and not in_check
            and not is_pv
            and self._has_non_pawn_material(state, state.white_to_move)
        ):
            score = self._null_move_search(state, depth, beta, ply)
            if self._stop_search:
                return 0
            if score >= beta:
                self._stats["null_prunes"] += 1
                return score

        legal_moves = state.generate_legal_moves()
        if not legal_moves:
            if in_check:
                return -MATE_SCORE + ply
            return DRAW_SCORE

        pv_hint = self._pv_table[0][ply] if self._pv_length[0] > ply else None
        ordered_moves = self._order_moves(
            state,
            legal_moves,
            tt_move=tt_move,
            pv_move=pv_hint,
            ply=ply,
        )

        best_score = -INF_SCORE
        best_move: Optional[Move] = None

        for move_index, move in enumerate(ordered_moves):
            new_depth = depth - 1
            is_tactical = self._is_tactical(move)
            reduction = 0

            if (
                depth >= 3
                and move_index >= 3
                and not is_tactical
                and not in_check
                and not is_pv
            ):
                reduction = self._lmr_reduction(depth, move_index)
                if reduction > 0:
                    self._stats["lmr_reductions"] += 1

            state.make_move(move)
            if move_index == 0:
                score = -self._negamax(
                    state,
                    new_depth,
                    -beta,
                    -alpha,
                    ply + 1,
                    allow_null=True,
                    is_pv=is_pv,
                )
            else:
                search_depth = max(0, new_depth - reduction)
                score = -self._negamax(
                    state,
                    search_depth,
                    -alpha - 1,
                    -alpha,
                    ply + 1,
                    allow_null=True,
                    is_pv=False,
                )

                if score > alpha:
                    score = -self._negamax(
                        state,
                        new_depth,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        allow_null=True,
                        is_pv=False,
                    )
                if score > alpha and score < beta:
                    score = -self._negamax(
                        state,
                        new_depth,
                        -beta,
                        -alpha,
                        ply + 1,
                        allow_null=True,
                        is_pv=True,
                    )
            state.undo_move()

            if self._stop_search:
                return 0

            if score > best_score:
                best_score = score
                best_move = move

            if score > alpha:
                alpha = score
                self._update_pv_line(ply, move)

            if alpha >= beta:
                self._stats["beta_cutoffs"] += 1
                if not is_tactical:
                    self._store_killer(move, ply)
                    self._update_history(state, move, depth)
                break

        if best_move is None and ordered_moves:
            best_move = ordered_moves[0]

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

    def _null_move_search(self, state: GameState, depth: int, beta: int, ply: int) -> int:
        old_turn = state.white_to_move
        old_en_passant = state.en_passant_target

        state.white_to_move = not state.white_to_move
        state.en_passant_target = None
        score = -self._negamax(
            state,
            depth - 1 - NULL_MOVE_REDUCTION,
            -beta,
            -beta + 1,
            ply + 1,
            allow_null=False,
            is_pv=False,
        )

        state.white_to_move = old_turn
        state.en_passant_target = old_en_passant
        return score

    def _quiescence(self, state: GameState, alpha: int, beta: int, depth: int) -> int:
        if self._stop_search:
            return alpha
        self._nodes += 1
        stand_pat = self._evaluate_for_side_to_move(state)
        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat
        if depth == 0:
            return alpha

        if (self._nodes & 511) == 0 and self._time_exceeded():
            self._stop_search = True
            return alpha

        legal_moves = state.generate_legal_moves()
        tactical_moves = [move for move in legal_moves if self._is_tactical(move)]
        ordered_moves = self._order_moves(
            state,
            tactical_moves,
            tt_move=None,
            pv_move=None,
            ply=min(MAX_PLY - 1, depth),
            tactical_only=True,
        )

        for move in ordered_moves:
            state.make_move(move)
            score = -self._quiescence(state, -beta, -alpha, depth - 1)
            state.undo_move()

            if self._stop_search:
                return alpha
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score

        return alpha

    def _order_moves(
        self,
        state: GameState,
        moves: list[Move],
        tt_move: Optional[Move],
        pv_move: Optional[Move],
        ply: int,
        tactical_only: bool = False,
    ) -> list[Move]:
        return sorted(
            moves,
            key=lambda move: self._move_order_score(
                state,
                move,
                tt_move=tt_move,
                pv_move=pv_move,
                ply=ply,
                tactical_only=tactical_only,
            ),
            reverse=True,
        )

    def _move_order_score(
        self,
        state: GameState,
        move: Move,
        tt_move: Optional[Move],
        pv_move: Optional[Move],
        ply: int,
        tactical_only: bool = False,
    ) -> int:
        score = 0
        if tt_move and move.same_core(tt_move):
            score += 2_000_000
        if pv_move and move.same_core(pv_move):
            score += 1_500_000

        moving_piece = state.board[move.start_row][move.start_col]

        if move.captured_piece != ".":
            victim = PIECE_VALUES[move.captured_piece.upper()]
            attacker = PIECE_VALUES[moving_piece.upper()]
            score += 50_000 + (victim * 16) - attacker
        if move.promotion:
            score += 35_000 + PIECE_VALUES[move.promotion]
        if move.is_castling:
            score += 2_500

        if not tactical_only and not self._is_tactical(move):
            killer_a, killer_b = self._killer_moves[min(ply, MAX_PLY - 1)]
            if killer_a and move.same_core(killer_a):
                score += 12_000
            elif killer_b and move.same_core(killer_b):
                score += 11_000

            history_score = self._history.get(self._history_key(state, move), 0)
            score += min(9_000, history_score)

        if move.end_row in (3, 4) and move.end_col in (3, 4):
            score += 30
        return score

    def _store_killer(self, move: Move, ply: int) -> None:
        if self._is_tactical(move):
            return
        ply_index = min(ply, MAX_PLY - 1)
        killer_a, killer_b = self._killer_moves[ply_index]
        if killer_a and move.same_core(killer_a):
            return
        self._killer_moves[ply_index][1] = killer_a
        self._killer_moves[ply_index][0] = move
        self._stats["killer_updates"] += 1

    def _update_history(self, state: GameState, move: Move, depth: int) -> None:
        key = self._history_key(state, move)
        bonus = depth * depth
        self._history[key] = min(200_000, self._history.get(key, 0) + bonus)
        self._stats["history_updates"] += 1

    @staticmethod
    def _history_key(state: GameState, move: Move) -> tuple[int, str, int, int]:
        side = 1 if state.white_to_move else 0
        piece = state.board[move.start_row][move.start_col]
        from_sq = (move.start_row * 8) + move.start_col
        to_sq = (move.end_row * 8) + move.end_col
        return (side, piece, from_sq, to_sq)

    @staticmethod
    def _is_tactical(move: Move) -> bool:
        return move.captured_piece != "." or move.promotion is not None or move.is_en_passant

    @staticmethod
    def _lmr_reduction(depth: int, move_index: int) -> int:
        reduction = 1
        if depth >= 6 and move_index >= 6:
            reduction += 1
        if depth >= 9 and move_index >= 12:
            reduction += 1
        return reduction

    def _set_root_pv(self, root_move: Move) -> None:
        self._pv_table[0][0] = root_move
        child_length = max(1, self._pv_length[1])
        for idx in range(1, child_length):
            self._pv_table[0][idx] = self._pv_table[1][idx]
        self._pv_length[0] = child_length

    def _update_pv_line(self, ply: int, move: Move) -> None:
        self._pv_table[ply][ply] = move
        child_length = max(ply + 1, self._pv_length[ply + 1])
        for idx in range(ply + 1, child_length):
            self._pv_table[ply][idx] = self._pv_table[ply + 1][idx]
        self._pv_length[ply] = child_length

    def _pv_line_uci(self) -> list[str]:
        line: list[str] = []
        limit = min(MAX_PLY, max(0, self._pv_length[0]))
        for idx in range(limit):
            move = self._pv_table[0][idx]
            if move is None:
                break
            line.append(move.uci())
        return line

    def _candidate_pv_line(self, root_move: Move) -> list[str]:
        pv_line = [root_move.uci()]
        child_limit = min(MAX_PLY, max(1, self._pv_length[1]))
        for idx in range(1, child_limit):
            child_move = self._pv_table[1][idx]
            if child_move is None:
                break
            pv_line.append(child_move.uci())
        return pv_line

    @staticmethod
    def _has_non_pawn_material(state: GameState, for_white: bool) -> bool:
        for row in state.board:
            for piece in row:
                if piece == "." or piece.isupper() != for_white:
                    continue
                if piece.upper() in {"N", "B", "R", "Q"}:
                    return True
        return False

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

    def _time_exceeded(self) -> bool:
        return (time.perf_counter() - self._start_time) >= self.time_limit
