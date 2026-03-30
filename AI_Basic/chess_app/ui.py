from __future__ import annotations

import threading
import tkinter as tk
from tkinter import ttk
from typing import Optional

from .ai import MATE_SCORE, ChessAI
from .constants import PIECE_SYMBOLS
from .engine import GameState
from .move import Move


class ChessApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("FinalProject - Chess With Improved AI")
        self.root.resizable(False, False)

        self.board_pixels = 640
        self.cell_size = self.board_pixels // 8

        self.state = GameState()
        self.human_plays_white = True
        self.selected_square: Optional[tuple[int, int]] = None
        self.legal_moves: list[Move] = []
        self.last_move: Optional[Move] = None
        self.last_ai_info: Optional[dict] = None
        self.game_over = False
        self.ai_thinking = False

        self.status_var = tk.StringVar(value="White to move.")
        self.depth_var = tk.IntVar(value=4)
        self.time_var = tk.DoubleVar(value=2.5)

        self._build_layout()
        self._refresh_legal_moves()
        self._refresh_move_log()
        self._refresh_ai_report(ai_info=None, chosen_move=None)
        self._draw_board()
        self.root.bind("<r>", lambda _event: self.restart_game())
        self.root.bind("<R>", lambda _event: self.restart_game())

    def _build_layout(self) -> None:
        wrapper = ttk.Frame(self.root, padding=10)
        wrapper.pack(fill="both", expand=True)
        wrapper.grid_columnconfigure(0, weight=0)
        wrapper.grid_columnconfigure(1, weight=0)
        wrapper.grid_columnconfigure(2, weight=0)

        self.canvas = tk.Canvas(
            wrapper,
            width=self.board_pixels,
            height=self.board_pixels,
            highlightthickness=0,
            bg="#111111",
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Button-1>", self._on_board_click)

        side = ttk.Frame(wrapper, padding=(12, 0, 0, 0))
        side.grid(row=0, column=1, sticky="ns")

        ttk.Label(side, text="Chess AI", font=("Segoe UI", 14, "bold")).pack(anchor="w")
        ttk.Label(
            side,
            textvariable=self.status_var,
            wraplength=260,
            justify="left",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(8, 12))

        depth_row = ttk.Frame(side)
        depth_row.pack(anchor="w", pady=(0, 6))
        ttk.Label(depth_row, text="AI depth:", width=10).pack(side="left")
        depth_spin = tk.Spinbox(depth_row, from_=2, to=5, textvariable=self.depth_var, width=4)
        depth_spin.pack(side="left")

        time_row = ttk.Frame(side)
        time_row.pack(anchor="w", pady=(0, 10))
        ttk.Label(time_row, text="AI time:", width=10).pack(side="left")
        time_spin = tk.Spinbox(
            time_row,
            from_=1.0,
            to=6.0,
            increment=0.5,
            textvariable=self.time_var,
            width=4,
        )
        time_spin.pack(side="left")
        ttk.Label(time_row, text="sec").pack(side="left", padx=(5, 0))

        ttk.Button(side, text="Restart (R)", command=self.restart_game).pack(fill="x", pady=(0, 6))
        ttk.Button(side, text="Switch Side", command=self.switch_side).pack(fill="x", pady=(0, 10))

        ttk.Label(side, text="Move log:", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.move_log = tk.Text(
            side,
            width=30,
            height=24,
            font=("Consolas", 10),
            state="disabled",
            bg="#f7f7f7",
            fg="#222222",
            relief="solid",
            borderwidth=1,
        )
        self.move_log.pack(anchor="w", pady=(6, 0))

        analytics = ttk.Frame(wrapper, padding=(12, 0, 0, 0))
        analytics.grid(row=0, column=2, sticky="ns")

        ttk.Label(analytics, text="AI Detailed Log", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        ttk.Label(
            analytics,
            text=(
                "Metric summary: score(cp) is evaluation for the side that searched; "
                "nodes is visited positions; t(ms) is time spent per candidate; "
                "ord is move-ordering priority; idx is actual root search order."
            ),
            wraplength=470,
            justify="left",
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(6, 8))

        ai_log_frame = ttk.Frame(analytics)
        ai_log_frame.pack(fill="both", expand=True)
        self.ai_log = tk.Text(
            ai_log_frame,
            width=62,
            height=36,
            font=("Consolas", 9),
            state="disabled",
            bg="#f7f7f7",
            fg="#222222",
            relief="solid",
            borderwidth=1,
            wrap="none",
        )
        ai_scroll = ttk.Scrollbar(ai_log_frame, orient="vertical", command=self.ai_log.yview)
        self.ai_log.configure(yscrollcommand=ai_scroll.set)
        self.ai_log.pack(side="left", fill="both", expand=True)
        ai_scroll.pack(side="left", fill="y")

    def restart_game(self) -> None:
        if self.ai_thinking:
            return
        self.state = GameState()
        self.selected_square = None
        self.last_move = None
        self.last_ai_info = None
        self.game_over = False
        self._refresh_legal_moves()
        self._refresh_move_log()
        self._refresh_ai_report(ai_info=None, chosen_move=None)
        self._set_turn_status()
        self._draw_board()
        if not self._is_human_turn():
            self._start_ai_turn()

    def switch_side(self) -> None:
        if self.ai_thinking:
            return
        self.human_plays_white = not self.human_plays_white
        self.restart_game()

    def _is_human_turn(self) -> bool:
        return self.state.white_to_move == self.human_plays_white

    def _refresh_legal_moves(self) -> None:
        self.legal_moves = self.state.generate_legal_moves()

    def _on_board_click(self, event: tk.Event) -> None:
        if self.game_over or self.ai_thinking or not self._is_human_turn():
            return

        col = event.x // self.cell_size
        row = event.y // self.cell_size
        if not (0 <= row < 8 and 0 <= col < 8):
            return

        clicked_piece = self.state.board[row][col]
        is_own_piece = clicked_piece != "." and clicked_piece.isupper() == self.state.white_to_move

        if self.selected_square is None:
            if is_own_piece:
                self.selected_square = (row, col)
                self._draw_board()
            return

        selected_row, selected_col = self.selected_square
        if (row, col) == self.selected_square:
            self.selected_square = None
            self._draw_board()
            return

        move_candidates = [
            move
            for move in self.legal_moves
            if move.start_row == selected_row
            and move.start_col == selected_col
            and move.end_row == row
            and move.end_col == col
        ]
        if move_candidates:
            chosen_move = self._choose_promotion_move(move_candidates)
            self._apply_move(chosen_move, by_ai=False, ai_info=None)
            return

        if is_own_piece:
            self.selected_square = (row, col)
        else:
            self.selected_square = None
        self._draw_board()

    @staticmethod
    def _choose_promotion_move(move_candidates: list[Move]) -> Move:
        if len(move_candidates) == 1:
            return move_candidates[0]
        for move in move_candidates:
            if move.promotion == "Q":
                return move
        return move_candidates[0]

    def _apply_move(self, move: Move, by_ai: bool, ai_info: Optional[dict]) -> None:
        self.state.make_move(move)
        self.last_move = move
        self.selected_square = None
        self._refresh_legal_moves()
        self._refresh_move_log()
        if by_ai and ai_info:
            self.last_ai_info = ai_info
            self._refresh_ai_report(ai_info=ai_info, chosen_move=move)
        self._draw_board()

        if self._detect_game_end():
            return

        self._set_turn_status(by_ai=by_ai, move=move, ai_info=ai_info)
        if not self._is_human_turn():
            self._start_ai_turn()

    def _start_ai_turn(self) -> None:
        if self.ai_thinking or self.game_over:
            return

        self.ai_thinking = True
        self.status_var.set("AI is thinking...")
        snapshot = self.state.clone()
        depth = int(self.depth_var.get())
        time_limit = float(self.time_var.get())
        self._show_ai_pending(snapshot.white_to_move, depth, time_limit)

        def worker() -> None:
            ai = ChessAI(max_depth=depth, time_limit=time_limit, enable_time_logs=False)
            best_move = ai.choose_move(snapshot)
            info = ai.last_info
            try:
                self.root.after(0, lambda: self._finish_ai_turn(best_move, info))
            except tk.TclError:
                return

        threading.Thread(target=worker, daemon=True).start()

    def _finish_ai_turn(self, move: Optional[Move], info: dict) -> None:
        self.ai_thinking = False
        if self.game_over:
            return

        self._refresh_legal_moves()
        if move is None or not self.legal_moves:
            self.last_ai_info = info
            self._refresh_ai_report(ai_info=info, chosen_move=None)
            self._detect_game_end()
            self._draw_board()
            return

        matched_move = self._match_move(move, self.legal_moves)
        if matched_move is None:
            matched_move = self.legal_moves[0]
        self._apply_move(matched_move, by_ai=True, ai_info=info)

    @staticmethod
    def _match_move(candidate: Move, moves: list[Move]) -> Optional[Move]:
        for move in moves:
            if move.same_core(candidate):
                return move
        return None

    def _detect_game_end(self) -> bool:
        if self.legal_moves:
            return False

        self.game_over = True
        if self.state.is_in_check(self.state.white_to_move):
            winner = "Black" if self.state.white_to_move else "White"
            self.status_var.set(f"Checkmate. {winner} wins. Press R to restart.")
        else:
            self.status_var.set("Stalemate. Press R to restart.")
        return True

    def _set_turn_status(
        self,
        by_ai: bool = False,
        move: Optional[Move] = None,
        ai_info: Optional[dict] = None,
    ) -> None:
        turn_text = "White to move." if self.state.white_to_move else "Black to move."
        if self.state.is_in_check(self.state.white_to_move):
            turn_text = turn_text.replace("to move.", "is in check.")

        if by_ai and move and ai_info:
            self.status_var.set(
                f"AI played {move.uci()} | depth {ai_info.get('depth_reached', 0)} | "
                f"nodes {ai_info.get('nodes', 0)} | {ai_info.get('time_sec', 0.0):.2f}s. {turn_text}"
            )
        else:
            self.status_var.set(turn_text)

    def _refresh_move_log(self) -> None:
        moves = [entry.move for entry in self.state.move_stack]
        lines: list[str] = []
        for index in range(0, len(moves), 2):
            white_move = moves[index].uci()
            black_move = moves[index + 1].uci() if index + 1 < len(moves) else ""
            lines.append(f"{index // 2 + 1:2d}. {white_move:<8} {black_move}")

        self.move_log.configure(state="normal")
        self.move_log.delete("1.0", tk.END)
        self.move_log.insert(tk.END, "\n".join(lines))
        self.move_log.configure(state="disabled")
        self.move_log.see(tk.END)

    @staticmethod
    def _format_eval(score: Optional[int]) -> str:
        if score is None:
            return "--"
        if abs(score) >= MATE_SCORE - 1000:
            mate_in = max(1, (MATE_SCORE - abs(score) + 1) // 2)
            sign = "+" if score > 0 else "-"
            return f"{sign}M{mate_in}"
        return f"{score / 100:+.2f}"

    def _set_ai_log_text(self, text: str) -> None:
        self.ai_log.configure(state="normal")
        self.ai_log.delete("1.0", tk.END)
        self.ai_log.insert(tk.END, text)
        self.ai_log.configure(state="disabled")
        self.ai_log.see("1.0")

    def _show_ai_pending(self, for_white: bool, depth: int, time_limit: float) -> None:
        side = "White" if for_white else "Black"
        text = (
            "=== AI is thinking ===\n"
            f"Side: {side}\n"
            f"Target depth: {depth}\n"
            f"Time limit: {time_limit:.2f}s\n\n"
            "When search finishes, this panel will show:\n"
            "- depth-by-depth summary,\n"
            "- root candidate table,\n"
            "- each candidate score/time and final choice.\n"
        )
        self._set_ai_log_text(text)

    def _refresh_ai_report(self, ai_info: Optional[dict], chosen_move: Optional[Move]) -> None:
        if not ai_info:
            self._set_ai_log_text(
                "=== AI Detailed Report ===\n"
                "Waiting for the first AI move.\n\n"
                "This panel shows:\n"
                "- Side: which side searched.\n"
                "- Selected: final move chosen by AI.\n"
                "- Final eval: final evaluation (pawns, cp/100).\n"
                "- Depth reached: deepest completed iteration.\n"
                "- Nodes / Time / NPS: search workload and speed.\n"
                "- Root candidates: potential moves with result and rank.\n"
            )
            return

        selected_move = chosen_move.uci() if chosen_move else ai_info.get("selected_move")
        lines: list[str] = []
        lines.append("=== AI Search Summary ===")
        lines.append(f"Side: {str(ai_info.get('side', '?')).capitalize()}")
        lines.append(f"Selected move: {selected_move or '-'}")
        lines.append(f"Final eval: {self._format_eval(ai_info.get('score'))}")
        lines.append(f"Depth reached: {ai_info.get('depth_reached', 0)}")
        lines.append(f"Legal moves at root: {ai_info.get('legal_moves', 0)}")
        lines.append(f"Total nodes: {ai_info.get('nodes', 0)}")
        lines.append(f"Total time: {ai_info.get('time_sec', 0.0):.3f}s")
        total_time = float(ai_info.get("time_sec", 0.0) or 0.0)
        total_nodes = int(ai_info.get("nodes", 0) or 0)
        total_nps = (total_nodes / total_time) if total_time > 0 else 0.0
        lines.append(f"Avg NPS: {total_nps:.0f}")
        lines.append(f"Stopped by time limit: {'yes' if ai_info.get('stopped_by_time') else 'no'}")

        lines.append("")
        lines.append("=== Depth Breakdown ===")
        depth_details = ai_info.get("depth_details") or []
        if not depth_details:
            lines.append("No depth details available.")
        else:
            for detail in depth_details:
                depth = detail.get("depth", 0)
                best = detail.get("best_move") or "-"
                best_score = self._format_eval(detail.get("best_score"))
                nodes = int(detail.get("nodes", 0) or 0)
                time_sec = float(detail.get("time_sec", 0.0) or 0.0)
                nps = float(detail.get("nps", 0.0) or 0.0)
                state = "timeout" if detail.get("interrupted") else "ok"
                lines.append(
                    f"d{depth}: best={best:<8} eval={best_score:>6} "
                    f"nodes={nodes:<7} t={time_sec:.3f}s nps={nps:.0f} [{state}]"
                )

        lines.append("")
        lines.append("=== Root Candidates (last completed depth) ===")
        candidates = ai_info.get("root_candidates") or []
        if not candidates:
            lines.append("No candidate table available (search interrupted too early).")
        else:
            lines.append(" rk  move      eval    nodes    t(ms)    ord    idx")
            max_rows = 24
            for candidate in candidates[:max_rows]:
                rank = int(candidate.get("rank", 0) or 0)
                move = str(candidate.get("move", "-"))
                eval_text = self._format_eval(candidate.get("score"))
                nodes = int(candidate.get("nodes", 0) or 0)
                time_ms = float(candidate.get("time_sec", 0.0) or 0.0) * 1000
                order_score = int(candidate.get("order_score", 0) or 0)
                search_index = int(candidate.get("search_index", 0) or 0)
                lines.append(
                    f"{rank:>3}  {move:<8} {eval_text:>7} {nodes:>8} {time_ms:>8.1f} {order_score:>6} {search_index:>6}"
                )
            if len(candidates) > max_rows:
                lines.append(f"... and {len(candidates) - max_rows} more candidates.")

        lines.append("")
        lines.append("Legend:")
        lines.append("- eval: score in pawns for the side that searched this move.")
        lines.append("- ord: move-ordering heuristic score (higher = searched earlier).")
        lines.append("- idx: actual search order at root.")
        lines.append("- nodes/t(ms): resources spent specifically on that candidate.")

        self._set_ai_log_text("\n".join(lines))

    def _draw_board(self) -> None:
        self.canvas.delete("all")
        light = "#f0d9b5"
        dark = "#b58863"
        selected_color = "#f6f669"
        move_hint = "#3f9f5f"
        last_move_color = "#cdd26a"
        check_color = "#e07a7a"

        check_square: Optional[tuple[int, int]] = None
        if self.state.is_in_check(self.state.white_to_move):
            check_square = self.state.white_king_pos if self.state.white_to_move else self.state.black_king_pos

        for row in range(8):
            for col in range(8):
                x0 = col * self.cell_size
                y0 = row * self.cell_size
                x1 = x0 + self.cell_size
                y1 = y0 + self.cell_size
                base_color = light if (row + col) % 2 == 0 else dark

                if self.last_move and (
                    (row, col) == (self.last_move.start_row, self.last_move.start_col)
                    or (row, col) == (self.last_move.end_row, self.last_move.end_col)
                ):
                    base_color = last_move_color
                if check_square == (row, col):
                    base_color = check_color
                if self.selected_square == (row, col):
                    base_color = selected_color

                self.canvas.create_rectangle(x0, y0, x1, y1, fill=base_color, outline=base_color)

        if self.selected_square:
            selected_row, selected_col = self.selected_square
            for move in self.legal_moves:
                if move.start_row == selected_row and move.start_col == selected_col:
                    center_x = (move.end_col * self.cell_size) + (self.cell_size // 2)
                    center_y = (move.end_row * self.cell_size) + (self.cell_size // 2)
                    radius = 9 if move.captured_piece == "." else 16
                    if move.captured_piece == ".":
                        self.canvas.create_oval(
                            center_x - radius,
                            center_y - radius,
                            center_x + radius,
                            center_y + radius,
                            fill=move_hint,
                            outline="",
                        )
                    else:
                        self.canvas.create_oval(
                            center_x - radius,
                            center_y - radius,
                            center_x + radius,
                            center_y + radius,
                            outline=move_hint,
                            width=3,
                        )

        for row in range(8):
            for col in range(8):
                piece = self.state.board[row][col]
                if piece == ".":
                    continue
                symbol = PIECE_SYMBOLS[piece]
                center_x = (col * self.cell_size) + (self.cell_size // 2)
                center_y = (row * self.cell_size) + (self.cell_size // 2)

                if piece.isupper():
                    main_color = "#f8f8f8"
                    shadow_color = "#3e3e3e"
                else:
                    main_color = "#111111"
                    shadow_color = "#d0d0d0"

                self.canvas.create_text(
                    center_x + 1,
                    center_y + 1,
                    text=symbol,
                    font=("Segoe UI Symbol", 46),
                    fill=shadow_color,
                )
                self.canvas.create_text(
                    center_x,
                    center_y,
                    text=symbol,
                    font=("Segoe UI Symbol", 46),
                    fill=main_color,
                )


def run_app() -> None:
    root = tk.Tk()
    ChessApp(root)
    root.mainloop()
