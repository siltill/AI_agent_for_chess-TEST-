from __future__ import annotations

import json
import threading
import tkinter as tk
import webbrowser
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from tkinter import simpledialog, ttk
from typing import Optional
import time

from .analysis import classify_move_quality, generate_game_report
from .constants import PIECE_SYMBOLS
from .engine import GameState
from .engine_providers import build_provider, list_improved_versions
from .evaluation import evaluate_white
from .learning import LearningDatabase
from .move import Move
from .runner import AgentConfig, MatchRunner

MATE_SCORE = 100_000

MODE_HUMAN_VS_AI = "Human vs AI"
MODE_AI_VS_AI = "AI vs AI"
MODE_SIMULATION = "Simulation"
EVAL_MODE_ABSOLUTE = "Absolute (White perspective)"
EVAL_MODE_RELATIVE = "Relative (side to move)"
SEARCH_WATCHDOG_INTERVAL_MS = 250
SEARCH_HARD_TIMEOUT_GRACE_SEC = 1.2

ABBREVIATION_LEGEND: list[tuple[str, str, str]] = [
    ("PV", "Principal Variation", "The engine's best predicted move sequence."),
    ("Eval", "Evaluation", "Position score shown in selected evaluation mode."),
    ("CP", "Centipawn", "1 pawn = 100 CP."),
    ("Confidence", "Model Confidence", "Subjective confidence for the selected move (0..1)."),
    ("Rel", "Relative Mode", "Score interpreted relative to side to move."),
    ("Abs", "Absolute Mode", "Score interpreted from White perspective."),
    ("Depth", "Search Depth", "How many half-moves were searched."),
    ("Nodes", "Visited Nodes", "How many positions were evaluated."),
    ("NPS", "Nodes Per Second", "Search speed: nodes / second."),
    ("TT", "Transposition Table", "Hash cache of already analyzed positions."),
    ("LMR", "Late Move Reductions", "Reduced depth for low-priority late moves."),
    ("Alpha/Beta", "Pruning Window", "Current lower/upper bounds for pruning."),
    ("Null", "Null-Move Pruning", "Skip-like move used to detect easy cutoffs."),
    ("Asp", "Aspiration Search", "Narrow window re-search around prior score."),
    ("Move quality", "Quality Label", "Best/Good/Inaccuracy/Mistake/Blunder by CP loss."),
    ("Quality labels", "Best/Good/Inaccuracy/Mistake/Blunder", "Move classification by centipawn loss."),
]

TOOLTIP_MAP: dict[str, str] = {abbr: f"{full}: {desc}" for abbr, full, desc in ABBREVIATION_LEGEND}


@dataclass(slots=True)
class StableSearchSnapshot:
    side_key: str
    side_white: bool
    selected_move: str
    score_cp: int
    confidence: float
    depth: int
    nodes: int
    nps: float
    time_sec: float
    pv_text: str
    tt_text: str
    lmr_text: str
    alpha_beta: str
    extra: str


class Tooltip:
    def __init__(self, widget: tk.Widget, text: str) -> None:
        self.widget = widget
        self.text = text
        self.tip_window: Optional[tk.Toplevel] = None
        self.widget.bind("<Enter>", self._on_enter, add="+")
        self.widget.bind("<Leave>", self._on_leave, add="+")

    def _on_enter(self, _event: tk.Event) -> None:
        if self.tip_window or not self.text:
            return
        x = self.widget.winfo_rootx() + 14
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 8
        self.tip_window = tk.Toplevel(self.widget)
        self.tip_window.wm_overrideredirect(True)
        self.tip_window.wm_geometry(f"+{x}+{y}")
        label = tk.Label(
            self.tip_window,
            text=self.text,
            justify="left",
            bg="#fff9d9",
            fg="#1f2521",
            relief="solid",
            borderwidth=1,
            padx=6,
            pady=4,
            wraplength=340,
            font=("Segoe UI", 9),
        )
        label.pack()

    def _on_leave(self, _event: tk.Event) -> None:
        if not self.tip_window:
            return
        self.tip_window.destroy()
        self.tip_window = None


class AICompareApp:
    def __init__(self, root: tk.Tk, initial_mode: str = MODE_AI_VS_AI) -> None:
        self.root = root
        self.root.title("FinalProject - AI Compare Framework")
        self.root.geometry("1500x920")
        self.root.minsize(1100, 760)
        self.root.resizable(True, True)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        project_root = Path(__file__).resolve().parent.parent
        self.dataset_path = project_root / "data" / "improved_selfplay.jsonl"
        self.reports_dir = project_root / "reports"
        self.learning_db = LearningDatabase(self.dataset_path)
        self.learning_db.ensure_loaded()
        self.runner = MatchRunner(self.learning_db, self.reports_dir)

        self.board_target_pixels = 720
        self.board_pixels = self.board_target_pixels
        self.cell_size = self.board_pixels // 8
        self.board_offset_x = 0
        self.board_offset_y = 0
        self.state = GameState()
        self.legal_moves = self.state.generate_legal_moves()
        self.last_move: Optional[Move] = None
        self.selected_square: Optional[tuple[int, int]] = None
        self.running = False
        self.ai_busy = False
        self.simulation_busy = False
        self.game_over = False

        self.current_game_rows: list[dict] = []
        self.current_training_rows: list[dict] = []
        self.game_counter = 0

        self.status_var = tk.StringVar(value="Ready.")
        self.mode_var = tk.StringVar(value=initial_mode)
        self.human_side_var = tk.StringVar(value="White")
        self.white_agent_var = tk.StringVar(value="Basic")
        self.black_agent_var = tk.StringVar(value="Improved")
        self.white_version_var = tk.StringVar(value="v1")
        self.black_version_var = tk.StringVar(value="v1")
        self.white_depth_var = tk.IntVar(value=4)
        self.black_depth_var = tk.IntVar(value=5)
        self.white_time_var = tk.DoubleVar(value=1.5)
        self.black_time_var = tk.DoubleVar(value=1.5)
        self.move_delay_var = tk.IntVar(value=220)
        self.max_plies_var = tk.IntVar(value=260)
        self.sim_games_var = tk.IntVar(value=20)
        self.sim_save_reports_var = tk.BooleanVar(value=False)
        self.report_mode_var = tk.StringVar(value="advanced")
        self.learning_stats_var = tk.StringVar(value="")
        self.eval_mode_var = tk.StringVar(value=EVAL_MODE_ABSOLUTE)
        self.last_report_path: Optional[Path] = None
        self.last_report_json_path: Optional[Path] = None
        self.sim_progress_var = tk.DoubleVar(value=0.0)
        self.sim_status_var = tk.StringVar(value="Simulation idle.")
        self.sim_current_game_var = tk.StringVar(value="0 / 0")
        self.sim_agents_var = tk.StringVar(value="-")
        self.sim_current_result_var = tk.StringVar(value="-")
        self.sim_current_plies_var = tk.StringVar(value="-")
        self.thinking_status_var = tk.StringVar(value="Idle")
        self.thinking_elapsed_var = tk.StringVar(value="0.00s")
        self.thinking_depth_var = tk.StringVar(value="-")
        self.thinking_nodes_var = tk.StringVar(value="-")
        self.thinking_best_var = tk.StringVar(value="-")
        self.tooltip_refs: list[Tooltip] = []
        self.improved_version_options: list[str] = ["v1"]
        self.live_metrics: dict[str, tk.StringVar] = {
            "eval_mode": tk.StringVar(value=self.eval_mode_var.get()),
            "side": tk.StringVar(value="-"),
            "selected": tk.StringVar(value="-"),
            "eval_cp": tk.StringVar(value="-"),
            "confidence": tk.StringVar(value="-"),
            "depth": tk.StringVar(value="-"),
            "nodes": tk.StringVar(value="-"),
            "nps": tk.StringVar(value="-"),
            "time": tk.StringVar(value="-"),
            "pv": tk.StringVar(value="-"),
            "tt": tk.StringVar(value="-"),
            "lmr": tk.StringVar(value="-"),
            "alpha_beta": tk.StringVar(value="-"),
            "judge_sync": tk.StringVar(value="Pending"),
            "quality": tk.StringVar(value="-"),
        }
        self.side_engine_vars: dict[str, dict[str, tk.StringVar]] = {
            "white": self._new_engine_side_vars(),
            "black": self._new_engine_side_vars(),
        }
        self.side_engine_state: dict[str, dict[str, str]] = {
            "white": self._default_engine_side_state(),
            "black": self._default_engine_side_state(),
        }
        self.side_engine_text_widgets: dict[str, dict[str, tk.Text]] = {}
        self.side_eval_cache: dict[str, dict[str, Optional[object]]] = {
            "white": {"score": None, "side_white": True},
            "black": {"score": None, "side_white": False},
        }
        self.live_eval_cache: dict[str, Optional[object]] = {"score": None, "side_white": None}
        self._active_search_token: dict[str, int] = {"white": 0, "black": 0}
        self._latest_completed_depth: dict[str, int] = {"white": 0, "black": 0}
        self._last_progress_ui_update: dict[str, float] = {"white": 0.0, "black": 0.0}
        self._stable_snapshot_by_side: dict[str, Optional[StableSearchSnapshot]] = {"white": None, "black": None}
        self._search_watchdog_job: Optional[str] = None
        self._search_started_at: float = 0.0
        self._search_hard_timeout_sec: float = 0.0
        self._search_context: dict[str, object] = {}
        self.details_panel_visible = False
        self.game_started_at: Optional[float] = None

        self._build_layout()
        self._update_side_engine_state("white", {})
        self._update_side_engine_state("black", {})
        self._refresh_learning_stats()
        self._refresh_version_options()
        self._on_agent_selection_change()
        self._refresh_move_log()
        self._set_log_intro()
        self._set_thinking_idle()
        self._draw_board()

    def _build_layout(self) -> None:
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=0)
        self.root.grid_columnconfigure(0, weight=1)

        wrapper = ttk.Frame(self.root, padding=10)
        wrapper.grid(row=0, column=0, sticky="nsew")
        wrapper.grid_columnconfigure(0, weight=5)
        wrapper.grid_columnconfigure(1, weight=3)
        wrapper.grid_rowconfigure(0, weight=1)

        game_panel = ttk.LabelFrame(wrapper, text="Board Area", padding=8)
        game_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        game_panel.grid_columnconfigure(0, weight=1)
        game_panel.grid_rowconfigure(2, weight=1)

        ttk.Label(game_panel, text="Chessboard", font=("Segoe UI", 11, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 4)
        )
        ttk.Label(
            game_panel,
            textvariable=self.status_var,
            wraplength=820,
            justify="left",
            font=("Segoe UI", 10),
        ).grid(row=1, column=0, sticky="ew", pady=(0, 8))

        board_wrap = ttk.Frame(game_panel)
        board_wrap.grid(row=2, column=0, sticky="nsew")
        board_wrap.grid_columnconfigure(0, weight=1)
        board_wrap.grid_rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(
            board_wrap,
            width=self.board_pixels,
            height=self.board_pixels,
            highlightthickness=1,
            highlightbackground="#2f3a2f",
            bg="#1f2521",
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Button-1>", self._on_board_click)
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        right_panel = ttk.Frame(wrapper)
        right_panel.grid(row=0, column=1, sticky="nsew")
        right_panel.grid_columnconfigure(0, weight=1)
        right_panel.grid_rowconfigure(4, weight=1)

        setup_section = ttk.LabelFrame(right_panel, text="Game Setup", padding=8)
        setup_section.grid(row=0, column=0, sticky="ew")
        ttk.Label(
            setup_section,
            textvariable=self.learning_stats_var,
            wraplength=460,
            justify="left",
            font=("Segoe UI", 9),
            foreground="#355a35",
        ).pack(anchor="w", pady=(0, 8))
        self._build_mode_controls(setup_section)
        self._build_agent_controls(setup_section)

        controls_section = ttk.LabelFrame(right_panel, text="Controls", padding=8)
        controls_section.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        self._build_game_controls(controls_section)
        self._build_action_controls(controls_section)

        simulation_section = ttk.LabelFrame(right_panel, text="Simulation", padding=8)
        simulation_section.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        self._build_simulation_settings(simulation_section)
        self._build_simulation_preview(simulation_section)

        reports_section = ttk.LabelFrame(right_panel, text="Reports", padding=8)
        reports_section.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        self._build_reports_controls(reports_section)

        notebook = ttk.Notebook(right_panel)
        notebook.grid(row=4, column=0, sticky="nsew", pady=(10, 0))
        self.notebook = notebook
        self.details_panel_visible = False

        engine_tab = ttk.Frame(notebook, padding=8)
        self.engine_tab = engine_tab
        self.engine_tab_visible = False
        engine_tab.grid_columnconfigure(0, weight=1)
        engine_tab.grid_rowconfigure(5, weight=1)
        engine_tab.grid_rowconfigure(8, weight=1)
        ttk.Label(engine_tab, text="Engine / AI Stats", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(
            engine_tab,
            text="Each side has an independent live stats panel and its own rolling log.",
            font=("Segoe UI", 9),
        ).grid(row=1, column=0, sticky="w", pady=(2, 6))

        mode_row = ttk.Frame(engine_tab)
        mode_row.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        mode_row.grid_columnconfigure(1, weight=1)
        mode_label = ttk.Label(mode_row, text="Evaluation mode:")
        mode_label.grid(row=0, column=0, sticky="w")
        self._register_tooltip(mode_label, "Eval")
        mode_combo = ttk.Combobox(
            mode_row,
            textvariable=self.eval_mode_var,
            values=(EVAL_MODE_ABSOLUTE, EVAL_MODE_RELATIVE),
            width=30,
            state="readonly",
        )
        mode_combo.grid(row=0, column=1, sticky="w", padx=(8, 8))
        mode_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_eval_mode_change())
        ttk.Label(mode_row, text="Legend tab explains Rel/Abs semantics.", font=("Segoe UI", 9)).grid(
            row=0, column=2, sticky="w"
        )

        white_stats = self._build_side_engine_stats_panel(engine_tab, side="white")
        white_stats.grid(row=3, column=0, sticky="nsew")
        ttk.Label(engine_tab, text="White engine log", font=("Segoe UI", 9, "bold")).grid(
            row=4, column=0, sticky="w", pady=(6, 0)
        )
        self.white_log = self._build_log_widget(engine_tab, width=70, height=7, wrap="word", row=5)

        black_stats = self._build_side_engine_stats_panel(engine_tab, side="black")
        black_stats.grid(row=6, column=0, sticky="nsew", pady=(8, 0))
        ttk.Label(engine_tab, text="Black engine log", font=("Segoe UI", 9, "bold")).grid(
            row=7, column=0, sticky="w", pady=(6, 0)
        )
        self.black_log = self._build_log_widget(engine_tab, width=70, height=7, wrap="word", row=8)

        moves_tab = ttk.Frame(notebook, padding=8)
        moves_tab.grid_columnconfigure(0, weight=1)
        moves_tab.grid_rowconfigure(1, weight=1)
        ttk.Label(moves_tab, text="Move History", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w")
        self.move_log = self._build_log_widget(moves_tab, width=72, height=28, wrap="none", row=1)

        analysis_tab = ttk.Frame(notebook, padding=8)
        analysis_tab.grid_columnconfigure(0, weight=1)
        analysis_tab.grid_rowconfigure(1, weight=1)
        ttk.Label(analysis_tab, text="Analysis / Summary", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w")
        self.summary_log = self._build_log_widget(analysis_tab, width=72, height=28, wrap="word", row=1)

        legend_tab = ttk.Frame(notebook, padding=8)
        self._build_legend_tab(legend_tab)

        notebook.add(engine_tab, text="Engine Stats")
        notebook.hide(engine_tab)
        notebook.add(moves_tab, text="Move History")
        notebook.add(analysis_tab, text="Analysis")
        notebook.add(legend_tab, text="Legend / Help")
        notebook.grid_remove()
        self._build_bottom_status_bar()

    def _build_log_widget(
        self,
        parent: ttk.Frame,
        width: int,
        height: int,
        wrap: str,
        row: int,
    ) -> tk.Text:
        frame = ttk.Frame(parent)
        frame.grid(row=row, column=0, sticky="nsew", pady=(4, 0))
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(0, weight=1)
        text_widget = tk.Text(
            frame,
            width=width,
            height=height,
            font=("Consolas", 9),
            state="disabled",
            bg="#f6f8f7",
            fg="#1f2521",
            relief="solid",
            borderwidth=1,
            wrap=wrap,
        )
        y_scroll = ttk.Scrollbar(frame, orient="vertical", command=text_widget.yview)
        text_widget.configure(yscrollcommand=y_scroll.set)
        text_widget.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")

        if wrap == "none":
            x_scroll = ttk.Scrollbar(frame, orient="horizontal", command=text_widget.xview)
            text_widget.configure(xscrollcommand=x_scroll.set)
            x_scroll.grid(row=1, column=0, sticky="ew")
        return text_widget

    @staticmethod
    def _new_engine_side_vars() -> dict[str, tk.StringVar]:
        return {
            "depth": tk.StringVar(value="-"),
            "eval": tk.StringVar(value="-"),
            "confidence": tk.StringVar(value="-"),
            "mode": tk.StringVar(value=EVAL_MODE_ABSOLUTE),
            "nodes": tk.StringVar(value="-"),
            "nps": tk.StringVar(value="-"),
            "pv": tk.StringVar(value="-"),
            "best_move": tk.StringVar(value="-"),
            "time": tk.StringVar(value="-"),
            "alpha_beta": tk.StringVar(value="-"),
            "tt": tk.StringVar(value="-"),
            "lmr": tk.StringVar(value="-"),
            "extra": tk.StringVar(value="-"),
        }

    @staticmethod
    def _default_engine_side_state() -> dict[str, str]:
        return {
            "depth": "-",
            "eval": "-",
            "confidence": "-",
            "mode": EVAL_MODE_ABSOLUTE,
            "nodes": "-",
            "nps": "-",
            "pv": "-",
            "best_move": "-",
            "time": "-",
            "alpha_beta": "-",
            "tt": "-",
            "lmr": "-",
            "extra": "-",
        }

    def _register_tooltip(self, widget: tk.Widget, key: str) -> None:
        text = TOOLTIP_MAP.get(key)
        if text:
            self.tooltip_refs.append(Tooltip(widget, text))

    def _build_thinking_status_panel(self, parent: ttk.Frame) -> None:
        panel = ttk.LabelFrame(parent, text="Engine Activity", padding=8)
        panel.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        panel.grid_columnconfigure(1, weight=1)

        rows = [
            ("Status", self.thinking_status_var),
            ("Elapsed", self.thinking_elapsed_var),
            ("Depth", self.thinking_depth_var),
            ("Nodes", self.thinking_nodes_var),
            ("Last stable move", self.thinking_best_var),
        ]
        for row, (label_text, var) in enumerate(rows):
            ttk.Label(panel, text=f"{label_text}:").grid(row=row, column=0, sticky="nw", padx=(0, 8), pady=1)
            ttk.Label(panel, textvariable=var, foreground="#274766", justify="left", wraplength=580).grid(
                row=row,
                column=1,
                sticky="ew",
                pady=1,
            )

    def _build_live_metrics_panel(self, parent: ttk.Frame) -> None:
        panel = ttk.LabelFrame(parent, text="Live Engine Snapshot (self-explanatory stats)", padding=8)
        panel.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        panel.grid_columnconfigure(1, weight=1)

        rows = [
            ("Eval mode", "eval_mode", "Eval"),
            ("Side to move", "side", ""),
            ("Selected move", "selected", ""),
            ("Evaluation", "eval_cp", "Eval"),
            ("Confidence", "confidence", "Confidence"),
            ("Depth", "depth", "Depth"),
            ("Nodes", "nodes", "Nodes"),
            ("NPS", "nps", "NPS"),
            ("Time (s)", "time", ""),
            ("PV", "pv", "PV"),
            ("TT", "tt", "TT"),
            ("LMR", "lmr", "LMR"),
            ("Alpha/Beta", "alpha_beta", "Alpha/Beta"),
            ("Judge sync", "judge_sync", ""),
            ("Move quality", "quality", "Move quality"),
        ]
        for row, (label_text, key, tooltip_key) in enumerate(rows):
            label = ttk.Label(panel, text=f"{label_text}:")
            label.grid(row=row, column=0, sticky="nw", padx=(0, 8), pady=2)
            value = ttk.Label(
                panel,
                textvariable=self.live_metrics[key],
                foreground="#1b3550",
                justify="left",
                wraplength=580 if key in {"eval_cp", "pv", "quality"} else 420,
            )
            value.grid(row=row, column=1, sticky="ew", pady=2)
            if tooltip_key:
                self._register_tooltip(label, tooltip_key)

    def _build_side_engine_stats_panel(self, parent: ttk.Frame, side: str) -> ttk.LabelFrame:
        title = "White Engine Stats" if side == "white" else "Black Engine Stats"
        panel = ttk.LabelFrame(parent, text=title, padding=8)
        panel.grid_columnconfigure(0, weight=1)
        vars_map = self.side_engine_vars[side]
        scalar_fields: list[tuple[str, str, str]] = [
            ("Depth", "depth", "Depth"),
            ("Evaluation", "eval", "Eval"),
            ("Confidence", "confidence", "Confidence"),
            ("Eval mode", "mode", "Eval"),
            ("Best move", "best_move", ""),
            ("Search time", "time", ""),
            ("Nodes", "nodes", "Nodes"),
            ("NPS", "nps", "NPS"),
            ("Alpha/Beta", "alpha_beta", "Alpha/Beta"),
            ("TT", "tt", "TT"),
            ("LMR", "lmr", "LMR"),
        ]
        metrics = ttk.Frame(panel)
        metrics.grid(row=0, column=0, sticky="ew")
        metrics.grid_columnconfigure(1, weight=1)
        for row, (label_text, key, tooltip_key) in enumerate(scalar_fields):
            label = ttk.Label(metrics, text=f"{label_text}:")
            label.grid(row=row, column=0, sticky="nw", padx=(0, 8), pady=2)
            value = ttk.Label(
                metrics,
                textvariable=vars_map[key],
                foreground="#1b3550",
                justify="left",
                wraplength=460 if key == "eval" else 300,
            )
            value.grid(row=row, column=1, sticky="ew", pady=2)
            if tooltip_key:
                self._register_tooltip(label, tooltip_key)

        pv_frame = ttk.LabelFrame(panel, text="Principal Variation (PV)", padding=4)
        pv_frame.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        pv_frame.grid_columnconfigure(0, weight=1)
        pv_frame.grid_rowconfigure(0, weight=1)
        pv_text = tk.Text(
            pv_frame,
            height=3,
            wrap="word",
            font=("Consolas", 9),
            state="disabled",
            bg="#f6f8f7",
            fg="#1f2521",
            relief="solid",
            borderwidth=1,
        )
        pv_scroll = ttk.Scrollbar(pv_frame, orient="vertical", command=pv_text.yview)
        pv_text.configure(yscrollcommand=pv_scroll.set)
        pv_text.grid(row=0, column=0, sticky="nsew")
        pv_scroll.grid(row=0, column=1, sticky="ns")

        extra_frame = ttk.LabelFrame(panel, text="Additional Engine Metrics", padding=4)
        extra_frame.grid(row=2, column=0, sticky="nsew", pady=(8, 0))
        extra_frame.grid_columnconfigure(0, weight=1)
        extra_frame.grid_rowconfigure(0, weight=1)
        extra_text = tk.Text(
            extra_frame,
            height=2,
            wrap="word",
            font=("Consolas", 9),
            state="disabled",
            bg="#f6f8f7",
            fg="#1f2521",
            relief="solid",
            borderwidth=1,
        )
        extra_scroll = ttk.Scrollbar(extra_frame, orient="vertical", command=extra_text.yview)
        extra_text.configure(yscrollcommand=extra_scroll.set)
        extra_text.grid(row=0, column=0, sticky="nsew")
        extra_scroll.grid(row=0, column=1, sticky="ns")

        self.side_engine_text_widgets[side] = {"pv": pv_text, "extra": extra_text}
        return panel

    def _update_side_engine_state(
        self,
        side: str,
        data: dict[str, str],
        eval_score_cp: Optional[int] = None,
        eval_side_white: Optional[bool] = None,
    ) -> None:
        state = self.side_engine_state[side]
        if eval_score_cp is not None:
            side_cache = self.side_eval_cache[side]
            side_cache["score"] = eval_score_cp
            if eval_side_white is not None:
                side_cache["side_white"] = eval_side_white
            data = dict(data)
            data["eval"] = self._format_eval(eval_score_cp, bool(side_cache.get("side_white")))
            data["mode"] = self.eval_mode_var.get()
        elif "mode" not in data:
            data = dict(data)
            data["mode"] = self.eval_mode_var.get()
        state.update(data)
        vars_map = self.side_engine_vars[side]
        for key, var in vars_map.items():
            if key in {"pv", "extra"}:
                continue
            var.set(state.get(key, "-"))
        text_widgets = self.side_engine_text_widgets.get(side)
        if text_widgets:
            self._set_text_widget(text_widgets["pv"], state.get("pv", "-"))
            self._set_text_widget(text_widgets["extra"], state.get("extra", "-"))

    @staticmethod
    def _set_text_widget(widget: tk.Text, value: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, value)
        widget.configure(state="disabled")

    def _build_legend_tab(self, parent: ttk.Frame) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(1, weight=1)
        ttk.Label(parent, text="Abbreviation and Metrics Reference", font=("Segoe UI", 10, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )
        columns = ("abbr", "full", "meaning")
        tree = ttk.Treeview(parent, columns=columns, show="headings", height=18)
        tree.heading("abbr", text="Abbrev")
        tree.heading("full", text="Full Name")
        tree.heading("meaning", text="What It Means")
        tree.column("abbr", width=90, anchor="w")
        tree.column("full", width=190, anchor="w")
        tree.column("meaning", width=520, anchor="w")
        tree.grid(row=1, column=0, sticky="nsew")
        y_scroll = ttk.Scrollbar(parent, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=y_scroll.set)
        y_scroll.grid(row=1, column=1, sticky="ns")

        for abbr, full_name, meaning in ABBREVIATION_LEGEND:
            tree.insert("", tk.END, values=(abbr, full_name, meaning))

        ttk.Label(
            parent,
            text="Tip: hover over metric labels in the live snapshot panel for quick tooltips.",
            font=("Segoe UI", 9),
        ).grid(row=2, column=0, sticky="w", pady=(8, 0))

    def _on_canvas_resize(self, _event: tk.Event) -> None:
        self._draw_board()

    def _recompute_board_geometry(self) -> None:
        canvas_width = max(1, int(self.canvas.winfo_width()))
        canvas_height = max(1, int(self.canvas.winfo_height()))
        margin = 12
        available = max(80, min(canvas_width, canvas_height) - (2 * margin))
        cell = max(8, available // 8)
        board_size = cell * 8

        self.cell_size = cell
        self.board_pixels = board_size
        self.board_offset_x = max(0, (canvas_width - board_size) // 2)
        self.board_offset_y = max(0, (canvas_height - board_size) // 2)

    def _build_mode_controls(self, parent: ttk.Frame) -> None:
        row = ttk.Frame(parent)
        row.pack(anchor="w", pady=(0, 6))
        ttk.Label(row, text="Mode", width=10).pack(side="left")
        mode_combo = ttk.Combobox(
            row,
            textvariable=self.mode_var,
            values=(MODE_HUMAN_VS_AI, MODE_AI_VS_AI, MODE_SIMULATION),
            width=16,
            state="readonly",
        )
        mode_combo.pack(side="left")
        mode_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_mode_change())

        row2 = ttk.Frame(parent)
        row2.pack(anchor="w", pady=(0, 10))
        ttk.Label(row2, text="Human side", width=10).pack(side="left")
        self.human_side_combo = ttk.Combobox(
            row2,
            textvariable=self.human_side_var,
            values=("White", "Black"),
            width=8,
            state="readonly",
        )
        self.human_side_combo.pack(side="left")

    def _build_agent_controls(self, parent: ttk.Frame) -> None:
        ttk.Label(parent, text="White agent").pack(anchor="w")
        row_w = ttk.Frame(parent)
        row_w.pack(anchor="w", pady=(2, 6))
        self.white_agent_combo = ttk.Combobox(
            row_w,
            textvariable=self.white_agent_var,
            values=("Basic", "Improved"),
            width=10,
            state="readonly",
        )
        self.white_agent_combo.pack(side="left")
        self.white_agent_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_agent_selection_change())
        ttk.Label(row_w, text="d").pack(side="left", padx=(8, 2))
        tk.Spinbox(row_w, from_=2, to=7, textvariable=self.white_depth_var, width=4).pack(side="left")
        ttk.Label(row_w, text="t").pack(side="left", padx=(8, 2))
        tk.Spinbox(row_w, from_=0.2, to=8.0, increment=0.1, textvariable=self.white_time_var, width=5).pack(
            side="left"
        )
        ttk.Label(row_w, text="ver").pack(side="left", padx=(8, 2))
        self.white_version_combo = ttk.Combobox(
            row_w,
            textvariable=self.white_version_var,
            values=self.improved_version_options,
            width=14,
            state="readonly",
        )
        self.white_version_combo.pack(side="left")

        ttk.Label(parent, text="Black agent").pack(anchor="w")
        row_b = ttk.Frame(parent)
        row_b.pack(anchor="w", pady=(2, 8))
        self.black_agent_combo = ttk.Combobox(
            row_b,
            textvariable=self.black_agent_var,
            values=("Basic", "Improved"),
            width=10,
            state="readonly",
        )
        self.black_agent_combo.pack(side="left")
        self.black_agent_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_agent_selection_change())
        ttk.Label(row_b, text="d").pack(side="left", padx=(8, 2))
        tk.Spinbox(row_b, from_=2, to=7, textvariable=self.black_depth_var, width=4).pack(side="left")
        ttk.Label(row_b, text="t").pack(side="left", padx=(8, 2))
        tk.Spinbox(row_b, from_=0.2, to=8.0, increment=0.1, textvariable=self.black_time_var, width=5).pack(
            side="left"
        )
        ttk.Label(row_b, text="ver").pack(side="left", padx=(8, 2))
        self.black_version_combo = ttk.Combobox(
            row_b,
            textvariable=self.black_version_var,
            values=self.improved_version_options,
            width=14,
            state="readonly",
        )
        self.black_version_combo.pack(side="left")

        versions_row = ttk.Frame(parent)
        versions_row.pack(anchor="w", pady=(0, 8))
        ttk.Button(versions_row, text="Refresh versions", command=self._refresh_version_options).pack(side="left")

    def _build_game_controls(self, parent: ttk.Frame) -> None:
        row = ttk.Frame(parent)
        row.pack(anchor="w", pady=(0, 6))
        ttk.Label(row, text="Delay ms", width=10).pack(side="left")
        tk.Spinbox(row, from_=0, to=2000, increment=20, textvariable=self.move_delay_var, width=6).pack(side="left")

        row2 = ttk.Frame(parent)
        row2.pack(anchor="w", pady=(0, 6))
        ttk.Label(row2, text="Max plies", width=10).pack(side="left")
        tk.Spinbox(row2, from_=60, to=1000, increment=10, textvariable=self.max_plies_var, width=6).pack(side="left")

    def _build_action_controls(self, parent: ttk.Frame) -> None:
        ttk.Button(parent, text="Start", command=self.start_match).pack(fill="x", pady=(0, 4))
        ttk.Button(parent, text="Pause", command=self.pause_match).pack(fill="x", pady=(0, 4))
        ttk.Button(parent, text="Resume", command=self.resume_match).pack(fill="x", pady=(0, 4))
        ttk.Button(parent, text="Reset Board", command=self.reset_board).pack(fill="x", pady=(0, 4))
        ttk.Button(parent, text="Swap Agents", command=self.swap_agents).pack(fill="x", pady=(0, 8))

    def _build_simulation_settings(self, parent: ttk.Frame) -> None:
        row = ttk.Frame(parent)
        row.pack(anchor="w", pady=(0, 6))
        ttk.Label(row, text="Sim games", width=10).pack(side="left")
        tk.Spinbox(row, from_=1, to=2000, increment=1, textvariable=self.sim_games_var, width=6).pack(side="left")
        ttk.Checkbutton(
            row,
            text="Save reports",
            variable=self.sim_save_reports_var,
        ).pack(side="left", padx=(10, 0))

        ttk.Button(parent, text="Run Simulation", command=self.run_simulation).pack(fill="x", pady=(0, 8))

    def _build_reports_controls(self, parent: ttk.Frame) -> None:
        row = ttk.Frame(parent)
        row.pack(anchor="w", pady=(0, 8))
        ttk.Label(row, text="Report mode", width=10).pack(side="left")
        ttk.Combobox(
            row,
            textvariable=self.report_mode_var,
            values=("advanced", "simple"),
            width=12,
            state="readonly",
        ).pack(side="left")

        ttk.Button(parent, text="Open Last Report", command=self.open_last_report).pack(fill="x", pady=(0, 4))
        self.details_toggle_btn = ttk.Button(parent, text="Show Details", command=self.toggle_details_panel)
        self.details_toggle_btn.pack(fill="x", pady=(0, 4))
        self.engine_toggle_btn = ttk.Button(parent, text="Show Engine Tab", command=self.toggle_engine_details)
        self.engine_toggle_btn.pack(fill="x")

    def _build_simulation_preview(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Simulation Preview", padding=6)
        frame.pack(fill="both", expand=True)
        frame.grid_columnconfigure(1, weight=1)
        frame.grid_columnconfigure(3, weight=1)
        frame.grid_rowconfigure(4, weight=1)

        ttk.Label(
            frame,
            text="Live batch monitor (lightweight, continuous updates)",
            font=("Segoe UI", 9),
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))

        ttk.Label(frame, text="Game:").grid(row=1, column=0, sticky="w", padx=(0, 8))
        ttk.Label(frame, textvariable=self.sim_current_game_var, foreground="#1b3550").grid(row=1, column=1, sticky="w")
        ttk.Label(frame, text="Agents:").grid(row=2, column=0, sticky="w", padx=(0, 8))
        ttk.Label(
            frame,
            textvariable=self.sim_agents_var,
            foreground="#1b3550",
            wraplength=300,
            justify="left",
        ).grid(row=2, column=1, columnspan=3, sticky="w")
        ttk.Label(frame, text="Result:").grid(row=3, column=0, sticky="w", padx=(0, 8))
        ttk.Label(frame, textvariable=self.sim_current_result_var, foreground="#1b3550").grid(row=3, column=1, sticky="w")
        ttk.Label(frame, text="Plies:").grid(row=3, column=2, sticky="w", padx=(12, 8))
        ttk.Label(frame, textvariable=self.sim_current_plies_var, foreground="#1b3550").grid(row=3, column=3, sticky="w")

        ttk.Progressbar(
            frame,
            variable=self.sim_progress_var,
            maximum=100.0,
            mode="determinate",
        ).grid(row=4, column=0, columnspan=2, sticky="ew", pady=(8, 6))

        ttk.Label(
            frame,
            textvariable=self.sim_status_var,
            wraplength=420,
            justify="left",
            font=("Segoe UI", 9),
        ).grid(row=5, column=0, columnspan=2, sticky="w")

        columns = ("game", "result", "plies", "status")
        tree = ttk.Treeview(frame, columns=columns, show="headings", height=8)
        tree.heading("game", text="#")
        tree.heading("result", text="Result")
        tree.heading("plies", text="Plies")
        tree.heading("status", text="Status")
        tree.column("game", width=44, anchor="center")
        tree.column("result", width=76, anchor="center")
        tree.column("plies", width=68, anchor="center")
        tree.column("status", width=250, anchor="w")
        tree.grid(row=6, column=0, columnspan=2, sticky="nsew", pady=(6, 0))
        y_scroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=y_scroll.set)
        y_scroll.grid(row=6, column=2, sticky="ns", pady=(6, 0))
        self.sim_preview_tree = tree

    def _build_bottom_status_bar(self) -> None:
        bar = ttk.LabelFrame(self.root, text="Live Engine Stats", padding=(10, 6))
        bar.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 10))
        metric_cells = [
            ("State", self.thinking_status_var, 16, 230),
            ("Elapsed", self.thinking_elapsed_var, 8, 120),
            ("Side", self.live_metrics["side"], 7, 120),
            ("Best", self.live_metrics["selected"], 10, 140),
            ("Eval", self.live_metrics["eval_cp"], 18, 220),
            ("Depth", self.live_metrics["depth"], 5, 95),
            ("Nodes", self.live_metrics["nodes"], 9, 130),
            ("NPS", self.live_metrics["nps"], 9, 120),
        ]

        for col_idx, (_, _, _, pixel_width) in enumerate(metric_cells):
            bar.grid_columnconfigure(col_idx, minsize=pixel_width, weight=0)
        bar.grid_columnconfigure(len(metric_cells), weight=1)

        for col_idx, (label_text, value_var, value_chars, pixel_width) in enumerate(metric_cells):
            cell = ttk.Frame(bar, width=1)
            cell.grid(row=0, column=col_idx, sticky="w", padx=(0, 8))
            cell.grid_columnconfigure(1, weight=1)
            cell.grid_propagate(False)
            cell.configure(width=pixel_width, height=24)

            ttk.Label(cell, text=f"{label_text}:", font=("Segoe UI", 9, "bold")).grid(
                row=0,
                column=0,
                sticky="w",
            )
            ttk.Label(
                cell,
                textvariable=value_var,
                width=value_chars,
                anchor="w",
                justify="left",
                font=("Consolas", 9),
                foreground="#1b3550",
            ).grid(row=0, column=1, sticky="w", padx=(4, 0))

        pv_label = ttk.Label(bar, text="PV:", font=("Segoe UI", 9, "bold"))
        pv_label.grid(row=1, column=0, sticky="w", pady=(4, 0))
        pv_value = ttk.Label(
            bar,
            textvariable=self.live_metrics["pv"],
            justify="left",
            wraplength=1150,
            foreground="#1b3550",
            font=("Consolas", 9),
        )
        pv_value.grid(
            row=1,
            column=1,
            columnspan=len(metric_cells),
            sticky="ew",
            padx=(4, 0),
            pady=(4, 0),
        )

    def toggle_details_panel(self) -> None:
        if not hasattr(self, "notebook"):
            return
        if self.details_panel_visible:
            self.notebook.grid_remove()
            self.details_panel_visible = False
            if hasattr(self, "details_toggle_btn"):
                self.details_toggle_btn.configure(text="Show Details")
            self.status_var.set("Details panel hidden. Main screen is in compact mode.")
            return
        self.notebook.grid()
        self.details_panel_visible = True
        if hasattr(self, "details_toggle_btn"):
            self.details_toggle_btn.configure(text="Hide Details")
        self.status_var.set("Details panel shown.")

    def _refresh_version_options(self) -> None:
        versions = ["v1"]
        for version in list_improved_versions():
            if version not in versions:
                versions.append(version)
        self.improved_version_options = versions
        if hasattr(self, "white_version_combo"):
            self.white_version_combo.configure(values=self.improved_version_options)
        if hasattr(self, "black_version_combo"):
            self.black_version_combo.configure(values=self.improved_version_options)

        if self.white_version_var.get() not in self.improved_version_options:
            self.white_version_var.set("v1")
        if self.black_version_var.get() not in self.improved_version_options:
            self.black_version_var.set("v1")
        self._on_agent_selection_change()

    def _on_agent_selection_change(self) -> None:
        white_improved = self.white_agent_var.get().lower() == "improved"
        black_improved = self.black_agent_var.get().lower() == "improved"
        if hasattr(self, "white_version_combo"):
            self.white_version_combo.configure(state="readonly" if white_improved else "disabled")
        if hasattr(self, "black_version_combo"):
            self.black_version_combo.configure(state="readonly" if black_improved else "disabled")
        if not white_improved:
            self.white_version_var.set("v1")
        if not black_improved:
            self.black_version_var.set("v1")

    def _version_for_side(self, side_white: bool) -> str:
        if side_white:
            return self.white_version_var.get() if self.white_agent_var.get().lower() == "improved" else "v1"
        return self.black_version_var.get() if self.black_agent_var.get().lower() == "improved" else "v1"

    def toggle_engine_details(self) -> None:
        if not hasattr(self, "notebook") or not hasattr(self, "engine_tab"):
            return
        if self.engine_tab_visible:
            self.notebook.hide(self.engine_tab)
            self.engine_tab_visible = False
            if hasattr(self, "engine_toggle_btn"):
                self.engine_toggle_btn.configure(text="Show Engine Tab")
            self.status_var.set("Detailed Engine Stats hidden. Live Engine Stats remain on main screen.")
            return
        if not self.details_panel_visible:
            self.notebook.grid()
            self.details_panel_visible = True
            if hasattr(self, "details_toggle_btn"):
                self.details_toggle_btn.configure(text="Hide Details")
        self.notebook.add(self.engine_tab, text="Engine Stats")
        self.notebook.select(self.engine_tab)
        self.engine_tab_visible = True
        if hasattr(self, "engine_toggle_btn"):
            self.engine_toggle_btn.configure(text="Hide Engine Tab")
        self.status_var.set("Detailed Engine Stats shown.")

    def open_last_report(self) -> None:
        path = self.last_report_path
        if path is None or not path.exists():
            self.status_var.set("No report available yet. Finish a game or enable simulation report saving.")
            return
        try:
            webbrowser.open(path.resolve().as_uri())
            self.status_var.set(f"Opened report: {path}")
        except Exception:
            self.status_var.set(f"Could not open report automatically. Path: {path}")

    def _on_mode_change(self) -> None:
        mode = self.mode_var.get()
        if self.ai_busy:
            side_key = "white" if self.state.white_to_move else "black"
            self._active_search_token[side_key] += 1
        self.running = False
        self.ai_busy = False
        self._stop_search_watchdog()
        self._set_thinking_idle()
        if mode == MODE_HUMAN_VS_AI:
            self.status_var.set("Human vs AI mode. Choose side and press Start.")
            self.human_side_combo.configure(state="readonly")
        elif mode == MODE_AI_VS_AI:
            self.status_var.set("AI vs AI mode. Press Start.")
            self.human_side_combo.configure(state="disabled")
        else:
            self.status_var.set("Simulation mode. Use Run Simulation.")
            self.human_side_combo.configure(state="disabled")

    def start_match(self) -> None:
        if self.simulation_busy:
            return
        mode = self.mode_var.get()
        if mode == MODE_SIMULATION:
            self.status_var.set("Use Run Simulation for this mode.")
            return
        if self.game_over:
            self.reset_board()
        if self.game_started_at is None:
            self.game_started_at = time.perf_counter()
        self.running = True
        self.live_metrics["judge_sync"].set("Pending")
        self.status_var.set("Game started.")
        self._request_ai_turn_if_needed()

    def pause_match(self) -> None:
        self.running = False
        if self.ai_busy:
            side_key = "white" if self.state.white_to_move else "black"
            self._active_search_token[side_key] += 1
            self.ai_busy = False
            self._stop_search_watchdog()
            self._set_thinking_idle()
            self.status_var.set("Paused. Active search cancelled safely.")
            return
        if not self.game_over:
            self.status_var.set("Paused.")

    def resume_match(self) -> None:
        if self.game_over or self.simulation_busy:
            return
        if self.running:
            return
        self.running = True
        self.status_var.set("Resumed.")
        self._request_ai_turn_if_needed()

    def reset_board(self) -> None:
        if self.ai_busy or self.simulation_busy:
            return
        self._stop_search_watchdog()
        self.state = GameState()
        self.legal_moves = self.state.generate_legal_moves()
        self.last_move = None
        self.selected_square = None
        self.running = False
        self.ai_busy = False
        self.game_over = False
        self.current_game_rows = []
        self.current_training_rows = []
        self.game_started_at = None
        self.live_eval_cache = {"score": None, "side_white": None}
        self.side_engine_state["white"] = self._default_engine_side_state()
        self.side_engine_state["black"] = self._default_engine_side_state()
        self.side_eval_cache = {
            "white": {"score": None, "side_white": True},
            "black": {"score": None, "side_white": False},
        }
        self._active_search_token["white"] += 1
        self._active_search_token["black"] += 1
        self._latest_completed_depth["white"] = 0
        self._latest_completed_depth["black"] = 0
        self._last_progress_ui_update["white"] = 0.0
        self._last_progress_ui_update["black"] = 0.0
        self._stable_snapshot_by_side = {"white": None, "black": None}
        self._update_side_engine_state("white", {})
        self._update_side_engine_state("black", {})
        self.live_metrics["eval_mode"].set(self.eval_mode_var.get())
        self.live_metrics["confidence"].set("-")
        self.sim_status_var.set("Simulation idle.")
        self.sim_progress_var.set(0.0)
        self.sim_current_game_var.set("0 / 0")
        self.sim_agents_var.set("-")
        self.sim_current_result_var.set("-")
        self.sim_current_plies_var.set("-")
        self.status_var.set("Board reset.")
        self.live_metrics["judge_sync"].set("Pending")
        self._set_thinking_idle()
        self._refresh_move_log()
        self._set_log_intro()
        self._draw_board()

    def swap_agents(self) -> None:
        if self.ai_busy or self.simulation_busy:
            return
        white = self.white_agent_var.get()
        black = self.black_agent_var.get()
        self.white_agent_var.set(black)
        self.black_agent_var.set(white)
        self.status_var.set("White/Black agents swapped.")

    def run_simulation(self) -> None:
        if self.simulation_busy or self.ai_busy:
            return
        self._stop_search_watchdog()
        self._set_thinking_idle()
        self.running = False
        self.simulation_busy = True
        self.status_var.set("Simulation started...")
        self.sim_status_var.set("Simulation running...")
        self.sim_progress_var.set(0.0)
        if hasattr(self, "sim_preview_tree"):
            for item_id in self.sim_preview_tree.get_children():
                self.sim_preview_tree.delete(item_id)

        games = max(1, int(self.sim_games_var.get()))
        max_plies = max(10, int(self.max_plies_var.get()))
        save_reports = bool(self.sim_save_reports_var.get())
        white_cfg = AgentConfig(
            name=self.white_agent_var.get().lower(),
            depth=int(self.white_depth_var.get()),
            time_limit=float(self.white_time_var.get()),
            use_learning=True,
            version=self._version_for_side(side_white=True),
        )
        black_cfg = AgentConfig(
            name=self.black_agent_var.get().lower(),
            depth=int(self.black_depth_var.get()),
            time_limit=float(self.black_time_var.get()),
            use_learning=True,
            version=self._version_for_side(side_white=False),
        )
        self.sim_current_game_var.set(f"0 / {games}")
        self.sim_agents_var.set(
            f"White: {white_cfg.name}({white_cfg.version}) vs Black: {black_cfg.name}({black_cfg.version})"
        )
        self.sim_current_result_var.set("-")
        self.sim_current_plies_var.set("-")

        self._append_text(
            self.summary_log,
            (
                f"\nSimulation start: {games} games | "
                f"white={white_cfg.name}({white_cfg.version}) black={black_cfg.name}({black_cfg.version}) "
                f"| save_reports={save_reports}\n"
            ),
            append=True,
        )

        def on_progress(done: int, total: int, record: dict) -> None:
            try:
                self.root.after(0, lambda: self._on_sim_progress(done, total, record))
            except tk.TclError:
                return

        def worker() -> None:
            summary = self.runner.simulate(
                games=games,
                white_config=white_cfg,
                black_config=black_cfg,
                max_plies=max_plies,
                save_reports=save_reports,
                report_detail_mode=str(self.report_mode_var.get() or "advanced"),
                progress_callback=on_progress,
            )
            try:
                self.root.after(0, lambda: self._on_sim_finished(summary))
            except tk.TclError:
                return

        threading.Thread(target=worker, daemon=True).start()

    def _on_sim_progress(self, done: int, total: int, record: dict) -> None:
        progress_pct = (100.0 * done / max(1, total))
        self.sim_progress_var.set(progress_pct)
        self.sim_current_game_var.set(f"{done} / {total}")
        self.sim_current_result_var.set(str(record.get("result", "-")))
        self.sim_current_plies_var.set(str(record.get("total_plies", "-")))
        self.sim_status_var.set(
            f"Simulation {done}/{total} | result={record.get('result')} | plies={record.get('total_plies')}"
        )
        self.status_var.set(
            f"Simulation: {done}/{total} | result={record.get('result')} | plies={record.get('total_plies')}"
        )
        if hasattr(self, "sim_preview_tree"):
            status = str(record.get("status", "-"))
            values = (str(done), str(record.get("result", "-")), str(record.get("total_plies", "-")), status)
            self.sim_preview_tree.insert("", tk.END, values=values)
            children = self.sim_preview_tree.get_children()
            if len(children) > 6:
                self.sim_preview_tree.delete(children[0])
        report_path = record.get("report_path")
        if report_path:
            path_obj = Path(str(report_path))
            if path_obj.exists():
                self.last_report_path = path_obj
                self.last_report_json_path = Path(str(path_obj).replace(".html", ".json"))

    def _on_sim_finished(self, summary: dict) -> None:
        self.simulation_busy = False
        self._refresh_learning_stats()
        self.sim_progress_var.set(100.0)
        self.sim_status_var.set("Simulation finished.")
        games = int(summary.get("games", 0) or 0)
        self.sim_current_game_var.set(f"{games} / {games}")
        self.sim_current_result_var.set(
            f"W:{summary.get('white_wins', 0)} B:{summary.get('black_wins', 0)} D:{summary.get('draws', 0)}"
        )
        self.sim_current_plies_var.set(f"{float(summary.get('avg_plies', 0.0) or 0.0):.1f} avg")
        records = list(summary.get("records") or [])
        if records:
            last_report = records[-1].get("report_path")
            if last_report:
                path_obj = Path(str(last_report))
                if path_obj.exists():
                    self.last_report_path = path_obj
                    self.last_report_json_path = Path(str(path_obj).replace(".html", ".json"))
        text = (
            f"Simulation done: games={summary['games']} "
            f"W={summary['white_wins']} B={summary['black_wins']} D={summary['draws']} "
            f"avg_plies={summary['avg_plies']:.1f}\n"
        )
        self._append_text(self.summary_log, text, append=True)
        self.status_var.set(text.strip())

    def _set_thinking_idle(self) -> None:
        self.thinking_status_var.set("Idle")
        self.thinking_elapsed_var.set("0.00s")
        self.thinking_depth_var.set("-")
        self.thinking_nodes_var.set("-")
        self.thinking_best_var.set("-")

    def _start_search_watchdog(
        self,
        side_white: bool,
        agent_name: str,
        search_token: int,
        time_limit: float,
        position_sig: str,
    ) -> None:
        self._stop_search_watchdog()
        self._search_started_at = time.perf_counter()
        self._search_hard_timeout_sec = max(0.4, float(time_limit) + SEARCH_HARD_TIMEOUT_GRACE_SEC)
        self._search_context = {
            "side_white": side_white,
            "agent_name": agent_name,
            "search_token": search_token,
            "position_sig": position_sig,
            "timeout_warned": False,
        }
        side_label = "White" if side_white else "Black"
        self.thinking_status_var.set(f"{side_label} ({agent_name}) thinking...")
        self.thinking_elapsed_var.set("0.00s")
        self.thinking_depth_var.set("0")
        self.thinking_nodes_var.set("0")
        self.thinking_best_var.set("-")
        self._search_watchdog_job = self.root.after(SEARCH_WATCHDOG_INTERVAL_MS, self._search_watchdog_tick)

    def _stop_search_watchdog(self) -> None:
        job = self._search_watchdog_job
        self._search_watchdog_job = None
        if job is not None:
            try:
                self.root.after_cancel(job)
            except tk.TclError:
                pass

    def _search_watchdog_tick(self) -> None:
        self._search_watchdog_job = None
        if not self.ai_busy:
            self._set_thinking_idle()
            return
        elapsed = max(0.0, time.perf_counter() - self._search_started_at)
        self.thinking_elapsed_var.set(f"{elapsed:.2f}s")
        warn_threshold = self._search_hard_timeout_sec * 0.8
        warned = bool(self._search_context.get("timeout_warned", False))
        if not warned and elapsed >= warn_threshold:
            self._search_context["timeout_warned"] = True
            self._append_text(
                self.summary_log,
                (
                    f"[SearchWarn] elapsed={elapsed:.2f}s "
                    f"approaching hard timeout={self._search_hard_timeout_sec:.2f}s\n"
                ),
                append=True,
            )
        if elapsed >= self._search_hard_timeout_sec:
            context = dict(self._search_context)
            self._handle_search_failure(
                side_white=bool(context.get("side_white", True)),
                agent_name=str(context.get("agent_name", "AI")),
                search_token=int(context.get("search_token", 0)),
                position_sig=str(context.get("position_sig", "")),
                reason=f"hard-timeout-{elapsed:.2f}s",
            )
            return
        self._search_watchdog_job = self.root.after(SEARCH_WATCHDOG_INTERVAL_MS, self._search_watchdog_tick)

    @staticmethod
    def _safe_int(value: object, default: int = 0) -> int:
        try:
            return int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return default

    def _build_stable_snapshot_from_progress(
        self,
        side_white: bool,
        agent_name: str,
        progress_info: dict,
    ) -> Optional[StableSearchSnapshot]:
        selected_move = str(progress_info.get("selected_move") or "-")
        depth = int(progress_info.get("depth_reached", 0) or 0)
        score_raw = progress_info.get("score")
        if depth <= 0 or selected_move in {"", "-"} or score_raw is None:
            return None

        nodes = int(progress_info.get("nodes", 0) or 0)
        time_sec = float(progress_info.get("time_sec", 0.0) or 0.0)
        nps = (nodes / time_sec) if time_sec > 0 else 0.0
        confidence = float(progress_info.get("confidence", 0.5) or 0.5)
        score = int(score_raw)
        pv_line = progress_info.get("pv_line") or []
        pv_text = " ".join(pv_line) if pv_line else "-"
        stats = progress_info.get("search_stats") or {}
        tt_text = f"{stats.get('tt_hits', 0)}/{stats.get('tt_cutoffs', 0)}" if stats else "-"
        lmr_text = str(stats.get("lmr_reductions", 0)) if stats else "-"
        alpha_beta = str(progress_info.get("alpha_beta") or "-")
        if alpha_beta == "-":
            depth_details = progress_info.get("depth_details") or []
            if depth_details:
                latest = depth_details[-1]
                alpha_start = latest.get("alpha_start")
                beta_start = latest.get("beta_start")
                alpha_end = latest.get("alpha_end")
                beta_end = latest.get("beta_end")
                if alpha_start is not None and beta_start is not None:
                    alpha_beta = f"[{alpha_start},{beta_start}]"
                    if alpha_end is not None and beta_end is not None:
                        alpha_beta = f"{alpha_beta} -> [{alpha_end},{beta_end}]"

        extra = (
            f"Model={progress_info.get('model', agent_name)}({progress_info.get('version', 'v1')}) | "
            f"Asp={stats.get('aspiration_researches', 0)} | "
            f"Null={stats.get('null_prunes', 0)} | "
            f"Learn={stats.get('learning_hits', 0)}"
            if stats
            else f"Model={progress_info.get('model', agent_name)}({progress_info.get('version', 'v1')})"
        )
        return StableSearchSnapshot(
            side_key="white" if side_white else "black",
            side_white=side_white,
            selected_move=selected_move,
            score_cp=score,
            confidence=confidence,
            depth=depth,
            nodes=nodes,
            nps=nps,
            time_sec=time_sec,
            pv_text=pv_text,
            tt_text=tt_text,
            lmr_text=lmr_text,
            alpha_beta=alpha_beta,
            extra=extra,
        )

    def _commit_stable_snapshot(self, snapshot: StableSearchSnapshot, quality_text: str) -> None:
        side_label = "White" if snapshot.side_white else "Black"
        self._stable_snapshot_by_side[snapshot.side_key] = snapshot
        self._update_side_engine_state(
            snapshot.side_key,
            {
                "depth": str(snapshot.depth),
                "confidence": f"{snapshot.confidence:.2f}",
                "nodes": str(snapshot.nodes),
                "nps": f"{snapshot.nps:.0f}",
                "pv": snapshot.pv_text,
                "best_move": snapshot.selected_move,
                "time": f"{snapshot.time_sec:.3f}s",
                "alpha_beta": snapshot.alpha_beta,
                "tt": snapshot.tt_text,
                "lmr": snapshot.lmr_text,
                "extra": snapshot.extra,
            },
            eval_score_cp=snapshot.score_cp,
            eval_side_white=snapshot.side_white,
        )
        self._update_live_metrics(
            side=side_label,
            selected=snapshot.selected_move,
            eval_cp="-",
            confidence_text=f"{snapshot.confidence:.2f}",
            depth=str(snapshot.depth),
            nodes=str(snapshot.nodes),
            nps=f"{snapshot.nps:.0f}",
            time_text=f"{snapshot.time_sec:.3f}",
            pv_text=snapshot.pv_text,
            tt_text=snapshot.tt_text,
            lmr_text=snapshot.lmr_text,
            alpha_beta_text=snapshot.alpha_beta,
            judge_sync_text="Pending (post-game judge)",
            quality_text=quality_text,
            eval_score_cp=snapshot.score_cp,
            eval_side_white=snapshot.side_white,
        )

    def _build_fallback_info(
        self,
        side_white: bool,
        agent_name: str,
        fallback_move: Move,
        reason: str,
    ) -> dict:
        side_key = "white" if side_white else "black"
        stable = self._stable_snapshot_by_side.get(side_key)
        side_state = self.side_engine_state.get(side_key, {})
        elapsed = max(0.0, time.perf_counter() - self._search_started_at) if self._search_started_at else 0.0
        score_cache = self.side_eval_cache.get(side_key, {}).get("score")
        score = stable.score_cp if stable is not None else (int(score_cache) if isinstance(score_cache, int) else 0)
        return {
            "model": agent_name,
            "version": self._version_for_side(side_white),
            "side": side_key,
            "depth_reached": stable.depth if stable is not None else self._latest_completed_depth.get(side_key, 0),
            "nodes": stable.nodes if stable is not None else self._safe_int(side_state.get("nodes"), 0),
            "score": score,
            "time_sec": elapsed,
            "selected_move": fallback_move.uci(),
            "pv_line": [fallback_move.uci()],
            "depth_details": [],
            "root_candidates": [{"move": fallback_move.uci(), "score": score, "effective_score": score}],
            "search_stats": {"fallback_triggered": 1, "fallback_reason": reason},
            "confidence": 0.20,
        }

    def _find_fallback_move(self, legal_moves: list[Move], side_white: bool) -> Move:
        side_key = "white" if side_white else "black"
        stable = self._stable_snapshot_by_side.get(side_key)
        best_uci = stable.selected_move if stable is not None else self.side_engine_state.get(side_key, {}).get("best_move", "")
        for move in legal_moves:
            if move.uci() == best_uci:
                return move
        return legal_moves[0]

    def _handle_search_failure(
        self,
        side_white: bool,
        agent_name: str,
        search_token: int,
        position_sig: str,
        reason: str,
    ) -> None:
        side_key = "white" if side_white else "black"
        if search_token != self._active_search_token[side_key]:
            return
        self._active_search_token[side_key] += 1
        self.ai_busy = False
        self._stop_search_watchdog()
        self.thinking_status_var.set(f"Recovered from {reason}")

        legal_moves = self.state.generate_legal_moves()
        if not legal_moves:
            status = self.state.get_game_status(legal_moves=legal_moves)
            self._finish_game(status)
            return
        fallback_move = self._find_fallback_move(legal_moves, side_white=side_white)
        fallback_info = self._build_fallback_info(side_white, agent_name, fallback_move, reason)
        side_label = "White" if side_white else "Black"
        msg = (
            f"{side_label} search interrupted ({reason}). "
            f"Fallback move applied: {fallback_move.uci()}."
        )
        self.status_var.set(msg)
        self._append_text(self.summary_log, f"\n[Recovery] {msg}\n", append=True)
        self._apply_move(
            move=fallback_move,
            side_white=side_white,
            actor=agent_name,
            ai_info=fallback_info,
            position_sig=position_sig,
            chosen_score=int(fallback_info.get("score", 0) or 0),
            quality_loss=None,
        )

    def _on_ai_error(
        self,
        side_white: bool,
        agent_name: str,
        search_token: int,
        position_sig: str,
        error_message: str,
    ) -> None:
        self._append_text(
            self.summary_log,
            f"\n[Error] {agent_name} search failed: {error_message}\n",
            append=True,
        )
        self._handle_search_failure(
            side_white=side_white,
            agent_name=agent_name,
            search_token=search_token,
            position_sig=position_sig,
            reason="engine-exception",
        )

    def _is_human_turn(self) -> bool:
        if self.mode_var.get() != MODE_HUMAN_VS_AI:
            return False
        human_is_white = self.human_side_var.get() == "White"
        return self.state.white_to_move == human_is_white

    def _request_ai_turn_if_needed(self) -> None:
        if not self.running or self.game_over or self.ai_busy:
            return
        if self.mode_var.get() == MODE_SIMULATION:
            return
        if self._is_human_turn():
            side = "White" if self.state.white_to_move else "Black"
            self.status_var.set(f"{side} (Human) to move.")
            return

        self.legal_moves = self.state.generate_legal_moves()
        status = self.state.get_game_status(self.legal_moves)
        if status != "ongoing":
            self._finish_game(status)
            return
        if len(self.state.move_stack) >= int(self.max_plies_var.get()):
            self._finish_game("draw_max_plies")
            return

        side_white = self.state.white_to_move
        side_key = "white" if side_white else "black"
        side_label = "White" if side_white else "Black"
        agent_name, depth, time_limit, version_name = self._agent_for_side(side_white)
        self._active_search_token[side_key] += 1
        search_token = self._active_search_token[side_key]
        self._latest_completed_depth[side_key] = 0
        self._last_progress_ui_update[side_key] = 0.0
        self.ai_busy = True
        self.status_var.set(f"{side_label} ({agent_name}) is thinking...")
        self._append_text(
            self.summary_log,
            (
                f"\n[SearchStart] side={side_label} agent={agent_name} "
                f"version={version_name} depth={depth} time_limit={time_limit:.2f}s token={search_token}\n"
            ),
            append=True,
        )

        snapshot = self.state.clone()
        position_sig = self.state.position_signature()
        self._start_search_watchdog(
            side_white=side_white,
            agent_name=agent_name,
            search_token=search_token,
            time_limit=time_limit,
            position_sig=position_sig,
        )

        def worker() -> None:
            try:
                ai = self._build_agent(agent_name, depth, time_limit, version_name)
            except Exception as exc:  # pragma: no cover - defensive UI path
                try:
                    self.root.after(
                        0,
                        lambda: self._on_ai_error(
                            side_white=side_white,
                            agent_name=agent_name,
                            search_token=search_token,
                            position_sig=position_sig,
                            error_message=str(exc),
                        ),
                    )
                except tk.TclError:
                    return
                return

            def on_progress(progress_info: dict) -> None:
                try:
                    self.root.after(
                        0,
                        lambda: self._on_ai_progress(
                            side_white=side_white,
                            agent_name=agent_name,
                            search_token=search_token,
                            progress_info=progress_info,
                        ),
                    )
                except tk.TclError:
                    return

            try:
                move = ai.choose_move(snapshot, progress_callback=on_progress)
                info = ai.last_info
            except Exception as exc:  # pragma: no cover - defensive UI path
                try:
                    self.root.after(
                        0,
                        lambda: self._on_ai_error(
                            side_white=side_white,
                            agent_name=agent_name,
                            search_token=search_token,
                            position_sig=position_sig,
                            error_message=str(exc),
                        ),
                    )
                except tk.TclError:
                    return
                return
            try:
                self.root.after(
                    0,
                    lambda: self._on_ai_result(
                        side_white=side_white,
                        agent_name=agent_name,
                        search_token=search_token,
                        move=move,
                        info=info,
                        position_sig=position_sig,
                    ),
                )
            except tk.TclError:
                return

        threading.Thread(target=worker, daemon=True).start()

    def _agent_for_side(self, side_white: bool) -> tuple[str, int, float, str]:
        if side_white:
            return (
                self.white_agent_var.get(),
                int(self.white_depth_var.get()),
                float(self.white_time_var.get()),
                self._version_for_side(side_white=True),
            )
        return (
            self.black_agent_var.get(),
            int(self.black_depth_var.get()),
            float(self.black_time_var.get()),
            self._version_for_side(side_white=False),
        )

    def _build_agent(self, agent_name: str, depth: int, time_limit: float, version_name: str):
        return build_provider(
            name=agent_name.lower(),
            depth=depth,
            time_limit=time_limit,
            learning_data_path=self.learning_db.path,
            learning_db=self.learning_db,
            version_name=version_name,
        )

    def _on_ai_result(
        self,
        side_white: bool,
        agent_name: str,
        search_token: int,
        move: Optional[Move],
        info: dict,
        position_sig: str,
    ) -> None:
        side_key = "white" if side_white else "black"
        if search_token != self._active_search_token[side_key]:
            return
        self._stop_search_watchdog()
        self.ai_busy = False
        self.thinking_status_var.set("Search finished")
        self._append_text(
            self.summary_log,
            f"[SearchEnd] side={'White' if side_white else 'Black'} agent={agent_name} token={search_token}\n",
            append=True,
        )
        if self.game_over:
            return

        self.legal_moves = self.state.generate_legal_moves()
        status = self.state.get_game_status(self.legal_moves)
        if status != "ongoing":
            self._append_agent_report(side_white, agent_name, None, info, None, None)
            self._finish_game(status)
            return

        matched = self._match_move(move, self.legal_moves) if move else None
        if matched is None:
            matched = self.legal_moves[0]

        chosen_score, quality_loss = self._quality_from_info(info, matched)
        self._apply_move(
            move=matched,
            side_white=side_white,
            actor=agent_name,
            ai_info=info,
            position_sig=position_sig,
            chosen_score=chosen_score,
            quality_loss=quality_loss,
        )

    def _on_ai_progress(
        self,
        side_white: bool,
        agent_name: str,
        search_token: int,
        progress_info: dict,
    ) -> None:
        side_key = "white" if side_white else "black"
        if search_token != self._active_search_token[side_key]:
            return
        phase = str(progress_info.get("progress_phase", "depth"))
        if phase not in {"start", "depth", "end"}:
            return

        if phase == "start":
            side_label = "White" if side_white else "Black"
            self.thinking_status_var.set(f"{side_label} ({agent_name}) thinking...")
            self.thinking_depth_var.set("0")
            self.thinking_nodes_var.set("0")
            self.thinking_best_var.set("-")
            return

        depth = int(progress_info.get("depth_reached", 0) or 0)
        if phase == "depth":
            if depth <= self._latest_completed_depth[side_key]:
                return
            self._latest_completed_depth[side_key] = depth
            now = time.perf_counter()
            if now - self._last_progress_ui_update[side_key] < 0.18:
                return
            self._last_progress_ui_update[side_key] = now
        elif phase == "end" and depth > self._latest_completed_depth[side_key]:
            self._latest_completed_depth[side_key] = depth

        snapshot = self._build_stable_snapshot_from_progress(side_white, agent_name, progress_info)
        if phase == "end" and snapshot is None and depth <= 0:
            self.thinking_status_var.set("Search ended without completed depth")
            self._update_side_engine_state(
                side_key,
                {
                    "extra": (
                        f"Model={progress_info.get('model', agent_name)}"
                        f"({progress_info.get('version', 'v1')}) | Search ended (no completed depth)"
                    )
                },
            )
            return

        if snapshot is None:
            return

        self._commit_stable_snapshot(snapshot, quality_text="searching")
        self.thinking_depth_var.set(str(snapshot.depth))
        self.thinking_nodes_var.set(str(snapshot.nodes))
        self.thinking_best_var.set(snapshot.selected_move)
        self.thinking_elapsed_var.set(f"{snapshot.time_sec:.2f}s")
        self.thinking_status_var.set("Engine thinking..." if phase == "depth" else "Search finished")
        if phase == "depth":
            self._append_text(
                self.summary_log,
                (
                    f"[Depth] side={'White' if side_white else 'Black'} "
                    f"d={snapshot.depth} nodes={snapshot.nodes} t={snapshot.time_sec:.3f}s "
                    f"best={snapshot.selected_move}\n"
                ),
                append=True,
            )

    @staticmethod
    def _quality_from_info(info: dict, move: Move) -> tuple[Optional[int], Optional[int]]:
        candidates = list(info.get("root_candidates") or [])
        if not candidates:
            score = info.get("score")
            return (int(score), None) if score is not None else (None, None)
        best = max(int(c.get("score", 0) or 0) for c in candidates)
        target = None
        for candidate in candidates:
            if str(candidate.get("move", "")) == move.uci():
                target = int(candidate.get("score", 0) or 0)
                break
        if target is None:
            score = info.get("score")
            target = int(score) if score is not None else best
        return target, max(0, best - target)

    def _apply_move(
        self,
        move: Move,
        side_white: bool,
        actor: str,
        ai_info: Optional[dict],
        position_sig: Optional[str],
        chosen_score: Optional[int],
        quality_loss: Optional[int],
    ) -> None:
        if self.game_started_at is None:
            self.game_started_at = time.perf_counter()
        eval_before_cp = evaluate_white(self.state)

        self.state.make_move(move)
        self.last_move = move
        self.selected_square = None
        self.legal_moves = self.state.generate_legal_moves()

        eval_white_cp = evaluate_white(self.state)
        eval_delta_cp = eval_white_cp - eval_before_cp
        piece_count, non_pawn_material = self._material_snapshot(self.state)
        ply = len(self.state.move_stack)
        quality_basis = quality_loss if quality_loss is not None else abs(eval_delta_cp)
        quality_label = classify_move_quality(quality_basis)
        best_alt_move = "-"
        pv_line = "-"
        search_time_sec = 0.0
        if ai_info:
            root_candidates = ai_info.get("root_candidates") or []
            if root_candidates:
                best_alt_move = str(root_candidates[0].get("move", "-"))
            pv_line_data = ai_info.get("pv_line") or []
            pv_line = " ".join(pv_line_data) if pv_line_data else "-"
            search_time_sec = float(ai_info.get("time_sec", 0.0) or 0.0)

        self.current_game_rows.append(
            {
                "ply": ply,
                "side": "white" if side_white else "black",
                "move": move.uci(),
                "agent": actor.lower(),
                "eval_before_cp": eval_before_cp,
                "eval_white_cp": eval_white_cp,
                "eval_delta_cp": eval_delta_cp,
                "search_score_cp": chosen_score,
                "quality_loss_cp": quality_loss,
                "quality_label": quality_label,
                "best_alt_move": best_alt_move,
                "pv_line": pv_line,
                "search_time_sec": search_time_sec,
                "piece_count": piece_count,
                "non_pawn_material": non_pawn_material,
                "used_fallback": bool((ai_info or {}).get("search_stats", {}).get("fallback_triggered", 0)),
                "ai_info": dict(ai_info or {}),
            }
        )

        if ai_info and position_sig and actor != "Human":
            top_candidates = [
                {
                    "move": c.get("move"),
                    "score": c.get("score"),
                    "effective_score": c.get("effective_score"),
                }
                for c in (ai_info.get("root_candidates") or [])[:5]
            ]
            self.current_training_rows.append(
                {
                    "position": position_sig,
                    "move": move.uci(),
                    "side": "white" if side_white else "black",
                    "eval_cp": chosen_score if chosen_score is not None else int(ai_info.get("score", 0) or 0),
                    "eval_before_cp": eval_before_cp,
                    "eval_after_cp": eval_white_cp,
                    "eval_delta_cp": eval_delta_cp,
                    "quality_label": quality_label,
                    "quality_loss_cp": quality_loss,
                    "best_move": best_alt_move,
                    "pv_line": pv_line,
                    "piece_count": piece_count,
                    "non_pawn_material": non_pawn_material,
                    "ply": ply,
                    "agent": actor.lower(),
                    "agent_version": self._side_agent_version(side_white),
                    "opponent_agent": self._side_agent_name(not side_white),
                    "opponent_version": self._side_agent_version(not side_white),
                    "scenario": self.mode_var.get().lower().replace(" ", "_"),
                    "top_candidates": top_candidates,
                }
            )

        self._refresh_move_log()
        if ai_info is not None:
            self._append_agent_report(side_white, actor, move, ai_info, chosen_score, quality_loss)
        else:
            self._update_live_metrics(
                side="White" if side_white else "Black",
                selected=move.uci(),
                eval_cp="-",
                confidence_text="-",
                depth="-",
                nodes="-",
                nps="-",
                time_text="-",
                pv_text="-",
                tt_text="-",
                lmr_text="-",
                alpha_beta_text="-",
                judge_sync_text="Pending",
                quality_text="Human move",
            )
        self._draw_board()

        if len(self.state.move_stack) >= int(self.max_plies_var.get()):
            self._finish_game("draw_max_plies")
            return

        status = self.state.get_game_status(self.legal_moves)
        if status != "ongoing":
            self._finish_game(status)
            return

        if self.running:
            delay = max(0, int(self.move_delay_var.get()))
            self.root.after(delay, self._request_ai_turn_if_needed)

    def _current_side_meta(self, side_white: bool) -> dict:
        mode = self.mode_var.get()
        side_label = "White" if side_white else "Black"
        if mode == MODE_HUMAN_VS_AI and self.human_side_var.get() == side_label:
            return {
                "agent": "human",
                "version": "human",
                "depth": 0,
                "time_limit": 0.0,
                "learning": False,
            }
        if side_white:
            return {
                "agent": self.white_agent_var.get().lower(),
                "version": self._version_for_side(side_white=True),
                "depth": int(self.white_depth_var.get()),
                "time_limit": float(self.white_time_var.get()),
                "learning": True,
            }
        return {
            "agent": self.black_agent_var.get().lower(),
            "version": self._version_for_side(side_white=False),
            "depth": int(self.black_depth_var.get()),
            "time_limit": float(self.black_time_var.get()),
            "learning": True,
        }

    def _side_agent_name(self, side_white: bool) -> str:
        mode = self.mode_var.get()
        side_label = "White" if side_white else "Black"
        if mode == MODE_HUMAN_VS_AI and self.human_side_var.get() == side_label:
            return "human"
        return self.white_agent_var.get().lower() if side_white else self.black_agent_var.get().lower()

    def _side_agent_version(self, side_white: bool) -> str:
        mode = self.mode_var.get()
        side_label = "White" if side_white else "Black"
        if mode == MODE_HUMAN_VS_AI and self.human_side_var.get() == side_label:
            return "human"
        return self._version_for_side(side_white)

    def _finish_game(self, status: str) -> None:
        if self.game_over:
            return
        self._stop_search_watchdog()
        self._set_thinking_idle()
        self.running = False
        self.game_over = True
        duration_sec = 0.0
        if self.game_started_at is not None:
            duration_sec = max(0.0, time.perf_counter() - self.game_started_at)

        result = self._result_from_status(status)

        self.game_counter += 1
        game_id = datetime_stamp(self.game_counter)
        record = {
            "game_id": game_id,
            "mode": self.mode_var.get().lower().replace(" ", "_"),
            "status": status,
            "result": result,
            "total_plies": len(self.current_game_rows),
            "total_duration_sec": duration_sec,
            "final_eval_cp": evaluate_white(self.state),
            "moves": self.current_game_rows,
            "white": self._current_side_meta(side_white=True),
            "black": self._current_side_meta(side_white=False),
        }
        report_path = generate_game_report(
            record,
            self.reports_dir,
            detail_mode=str(self.report_mode_var.get() or "advanced"),
        )
        report_path_str = str(report_path)
        self.last_report_path = report_path
        self.last_report_json_path = Path(str(report_path).replace(".html", ".json"))
        opening_name = ""
        if self.last_report_json_path.exists():
            try:
                opening_name = str(
                    json.loads(self.last_report_json_path.read_text(encoding="utf-8")).get("opening_name", "")
                )
            except Exception:
                opening_name = ""

        training_saved = 0
        if self.current_training_rows:
            for row in self.current_training_rows:
                row["report_path"] = report_path_str
                row["opening_name"] = opening_name
            training_saved = self.learning_db.append_game(self.current_training_rows, result)
            self._refresh_learning_stats()

        status_text = self._status_message(status)
        self.status_var.set(status_text)
        self._append_text(
            self.summary_log,
            (
                f"\nGame #{self.game_counter} finished: {status_text}\n"
                f"Result={result} | plies={len(self.current_game_rows)} | "
                f"duration={duration_sec:.2f}s | training_rows={training_saved}\n"
                f"Report (HTML): {report_path_str}\n"
                f"Report (JSON): {str(report_path).replace('.html', '.json')}\n"
            ),
            append=True,
        )
        self.live_metrics["judge_sync"].set("Completed")
        self._draw_board()

    def _result_from_status(self, status: str) -> str:
        if status == "checkmate_white":
            return "white_win"
        if status == "checkmate_black":
            return "black_win"
        return "draw"

    @staticmethod
    def _status_message(status: str) -> str:
        if status == "checkmate_white":
            return "Checkmate. White wins."
        if status == "checkmate_black":
            return "Checkmate. Black wins."
        if status == "stalemate":
            return "Draw by stalemate."
        if status == "draw_50_move":
            return "Draw by 50-move rule."
        if status == "draw_threefold":
            return "Draw by threefold repetition."
        if status == "draw_insufficient_material":
            return "Draw by insufficient material."
        if status == "draw_max_plies":
            return "Draw by max-plies safety limit."
        return status

    def _on_board_click(self, event: tk.Event) -> None:
        if self.game_over or self.ai_busy or not self.running:
            return
        if not self._is_human_turn():
            return
        self._recompute_board_geometry()

        board_x0 = self.board_offset_x
        board_y0 = self.board_offset_y
        board_x1 = board_x0 + self.board_pixels
        board_y1 = board_y0 + self.board_pixels
        if not (board_x0 <= event.x < board_x1 and board_y0 <= event.y < board_y1):
            return

        col = (event.x - board_x0) // self.cell_size
        row = (event.y - board_y0) // self.cell_size
        if not (0 <= row < 8 and 0 <= col < 8):
            return

        clicked_piece = self.state.board[row][col]
        is_own_piece = clicked_piece != "." and clicked_piece.isupper() == self.state.white_to_move

        if self.selected_square is None:
            if is_own_piece:
                self.selected_square = (row, col)
                self._draw_board()
            return

        start_row, start_col = self.selected_square
        if (row, col) == self.selected_square:
            self.selected_square = None
            self._draw_board()
            return

        candidates = [
            move
            for move in self.legal_moves
            if move.start_row == start_row
            and move.start_col == start_col
            and move.end_row == row
            and move.end_col == col
        ]
        if candidates:
            chosen = self._choose_promotion_move(candidates)
            side_white = self.state.white_to_move
            self._apply_move(
                move=chosen,
                side_white=side_white,
                actor="Human",
                ai_info=None,
                position_sig=None,
                chosen_score=None,
                quality_loss=None,
            )
            return

        if is_own_piece:
            self.selected_square = (row, col)
        else:
            self.selected_square = None
        self._draw_board()

    def _choose_promotion_move(self, candidates: list[Move]) -> Move:
        if len(candidates) == 1:
            return candidates[0]
        promotions = sorted({move.promotion for move in candidates if move.promotion})
        if not promotions:
            return candidates[0]

        answer = simpledialog.askstring(
            "Promotion",
            f"Choose promotion piece ({'/'.join(promotions)}):",
            initialvalue="Q",
            parent=self.root,
        )
        if answer:
            answer = answer.strip().upper()
            for move in candidates:
                if move.promotion == answer:
                    return move
        for move in candidates:
            if move.promotion == "Q":
                return move
        return candidates[0]

    @staticmethod
    def _match_move(candidate: Move, legal_moves: list[Move]) -> Optional[Move]:
        for move in legal_moves:
            if move.same_core(candidate):
                return move
        return None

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

    def _refresh_move_log(self) -> None:
        moves = [entry.move for entry in self.state.move_stack]
        lines: list[str] = []
        for index in range(0, len(moves), 2):
            white_move = moves[index].uci()
            black_move = moves[index + 1].uci() if index + 1 < len(moves) else ""
            lines.append(f"{index // 2 + 1:2d}. {white_move:<8} {black_move}")
        self._append_text(self.move_log, "\n".join(lines), append=False)
        self.move_log.see(tk.END)

    def _set_log_intro(self) -> None:
        white_intro = (
            "WHITE ENGINE LOG\n"
            "- Selected move: final move chosen by White engine\n"
            "- Evaluation: explicit advantage text or mate statement\n"
            "- Eval mode switch: Absolute (White perspective) or Relative (side to move)\n"
            "- Confidence: model confidence for selected move (subjective)\n"
            "- Depth / Nodes / NPS / Time: search effort and speed\n"
            "- PV: principal variation (best predicted line)\n"
            "- Top candidates: strongest alternatives considered by engine\n"
        )
        black_intro = (
            "BLACK ENGINE LOG\n"
            "- Same fields as White log, from Black engine perspective\n"
            "- Use Legend tab to decode all abbreviations\n"
        )
        summary_intro = (
            "ANALYSIS / SUMMARY\n"
            "- Final result and ending reason\n"
            "- Training rows saved to learning dataset\n"
            "- HTML report path\n"
            "- Use 'Open Last Report' to view the full report in browser\n"
            "- Simulation run summaries and live preview progress\n"
        )
        self._append_text(self.white_log, white_intro, append=False)
        self._append_text(self.black_log, black_intro, append=False)
        self._append_text(self.summary_log, summary_intro, append=False)

    def _append_agent_report(
        self,
        side_white: bool,
        agent_name: str,
        move: Optional[Move],
        info: dict,
        chosen_score: Optional[int],
        quality_loss: Optional[int],
    ) -> None:
        side_label = "White" if side_white else "Black"
        selected = move.uci() if move else str(info.get("selected_move") or "-")
        depth = int(info.get("depth_reached", 0) or 0)
        nodes = int(info.get("nodes", 0) or 0)
        time_sec = float(info.get("time_sec", 0.0) or 0.0)
        nps = (nodes / time_sec) if time_sec > 0 else 0.0
        score = int(info.get("score", 0) or 0)
        confidence = float(info.get("confidence", 0.5) or 0.5)
        version = str(info.get("version", "v1"))
        effective = chosen_score if chosen_score is not None else score
        pv_line = info.get("pv_line") or []
        pv_text = " ".join(pv_line) if pv_line else "-"
        quality_text = (
            f"{quality_loss} cp ({classify_move_quality(quality_loss)})"
            if quality_loss is not None
            else "-"
        )
        stats = info.get("search_stats") or {}
        tt_text = f"{stats.get('tt_hits', 0)}/{stats.get('tt_cutoffs', 0)}" if stats else "-"
        lmr_text = str(stats.get("lmr_reductions", 0)) if stats else "-"
        alpha_beta_text = "pruning window"
        if info.get("depth_details"):
            last_depth = info["depth_details"][-1]
            fail_mode = str(last_depth.get("aspiration_fail_mode", "none"))
            alpha_beta_text = f"window ({fail_mode})"

        lines = [
            f"\nTurn {len(self.state.move_stack)} | {side_label} ({agent_name} {version})",
            f"Selected move: {selected}",
            (
                f"Evaluation ({self.eval_mode_var.get()}): {self._format_eval(score, side_white)} | "
                f"Effective score: {self._format_eval(effective, side_white)}"
            ),
            f"Confidence: {confidence:.2f}",
            f"Depth: {depth} | Nodes: {nodes} | NPS: {nps:.0f} | Time: {time_sec:.3f}s",
            f"PV: {pv_text}",
            f"Move quality: {quality_text}",
        ]

        if stats:
            lines.append(
                "Search counters: "
                f"TT={tt_text} | NullPrunes={stats.get('null_prunes', 0)} | LMR={lmr_text} | "
                f"KillerMoves={stats.get('killer_updates', 0)} | HistoryUpdates={stats.get('history_updates', 0)} | "
                f"AspirationResearch={stats.get('aspiration_researches', 0)} | LearningHits={stats.get('learning_hits', 0)}"
            )

        learning_stats = info.get("learning_stats") or {}
        if learning_stats:
            lines.append(
                "Learning: "
                f"samples={learning_stats.get('samples', 0)} "
                f"positions={learning_stats.get('positions', 0)}"
            )

        candidates = info.get("root_candidates") or []
        if candidates:
            lines.append("Top candidates:")
            for candidate in candidates[:6]:
                move_text = str(candidate.get("move", "-"))
                raw_eval = self._format_eval(
                    int(candidate.get("score", 0) or 0),
                    side_white,
                    compact=True,
                )
                eff_eval = self._format_eval(
                    int(candidate.get("effective_score", candidate.get("score", 0)) or 0),
                    side_white,
                    compact=True,
                )
                bound = str(candidate.get("bound", "exact"))
                nodes_c = int(candidate.get("nodes", 0) or 0)
                time_ms = float(candidate.get("time_sec", 0.0) or 0.0) * 1000
                learn_bias = int(candidate.get("learning_bias_cp", 0) or 0)
                lines.append(
                    f"  move={move_text} | raw={raw_eval} | effective={eff_eval} | "
                    f"bound={bound} | nodes={nodes_c} | timeMs={time_ms:.1f} | learnBiasCp={learn_bias:+d}"
                )

        snapshot = StableSearchSnapshot(
            side_key="white" if side_white else "black",
            side_white=side_white,
            selected_move=selected,
            score_cp=score,
            confidence=confidence,
            depth=depth,
            nodes=nodes,
            nps=nps,
            time_sec=time_sec,
            pv_text=pv_text,
            tt_text=tt_text,
            lmr_text=lmr_text,
            alpha_beta=alpha_beta_text,
            extra=f"Agent={agent_name}({version}) | Quality={quality_text}",
        )
        self._commit_stable_snapshot(snapshot, quality_text=quality_text)

        widget = self.white_log if side_white else self.black_log
        self._append_text(widget, "\n".join(lines) + "\n", append=True)
        widget.see(tk.END)

    def _update_live_metrics(
        self,
        side: str,
        selected: str,
        eval_cp: str,
        confidence_text: str,
        depth: str,
        nodes: str,
        nps: str,
        time_text: str,
        pv_text: str,
        tt_text: str,
        lmr_text: str,
        alpha_beta_text: str,
        judge_sync_text: str,
        quality_text: str,
        eval_score_cp: Optional[int] = None,
        eval_side_white: Optional[bool] = None,
    ) -> None:
        if eval_score_cp is not None and eval_side_white is not None:
            self.live_eval_cache["score"] = eval_score_cp
            self.live_eval_cache["side_white"] = eval_side_white
            eval_cp = self._format_eval(eval_score_cp, eval_side_white)
        elif eval_cp.strip() == "-":
            self.live_eval_cache["score"] = None
            self.live_eval_cache["side_white"] = None
        self.live_metrics["side"].set(side)
        self.live_metrics["eval_mode"].set(self.eval_mode_var.get())
        self.live_metrics["selected"].set(selected)
        self.live_metrics["eval_cp"].set(eval_cp)
        self.live_metrics["confidence"].set(confidence_text)
        self.live_metrics["depth"].set(depth)
        self.live_metrics["nodes"].set(nodes)
        self.live_metrics["nps"].set(nps)
        self.live_metrics["time"].set(time_text)
        self.live_metrics["pv"].set(pv_text[:80] + ("..." if len(pv_text) > 80 else ""))
        self.live_metrics["tt"].set(tt_text)
        self.live_metrics["lmr"].set(lmr_text)
        self.live_metrics["alpha_beta"].set(alpha_beta_text)
        self.live_metrics["judge_sync"].set(judge_sync_text)
        self.live_metrics["quality"].set(quality_text)

    def _on_eval_mode_change(self) -> None:
        self.live_metrics["eval_mode"].set(self.eval_mode_var.get())
        for side in ("white", "black"):
            side_cache = self.side_eval_cache[side]
            score = side_cache.get("score")
            side_white = side_cache.get("side_white")
            if score is None or side_white is None:
                self._update_side_engine_state(side, {"mode": self.eval_mode_var.get()})
                continue
            self._update_side_engine_state(
                side,
                {"mode": self.eval_mode_var.get()},
                eval_score_cp=int(score),
                eval_side_white=bool(side_white),
            )

        live_score = self.live_eval_cache.get("score")
        live_side_white = self.live_eval_cache.get("side_white")
        if live_score is not None and live_side_white is not None:
            self.live_metrics["eval_cp"].set(self._format_eval(int(live_score), bool(live_side_white)))

    def _format_eval(self, score: int, side_to_move_white: bool, compact: bool = False) -> str:
        if abs(score) >= MATE_SCORE - 1000:
            mate_in = max(1, (MATE_SCORE - abs(score) + 1) // 2)
            winner_white = side_to_move_white if score > 0 else not side_to_move_white
            winner = "White" if winner_white else "Black"
            if compact:
                return f"Mate {winner} in {mate_in}"
            return f"Mate in {mate_in} for {winner}"

        if self.eval_mode_var.get() == EVAL_MODE_RELATIVE:
            side_to_move = "White" if side_to_move_white else "Black"
            opposite = "Black" if side_to_move_white else "White"
            if score == 0:
                return "Equal position (0.00)"
            favored = side_to_move if score > 0 else opposite
            points = abs(score) / 100.0
            if compact:
                return f"{favored} +{points:.2f} (rel)"
            return f"Advantage: {favored} +{points:.2f} (relative to side to move: {side_to_move})"

        white_score = score if side_to_move_white else -score
        if white_score == 0:
            return "Equal position (0.00)"
        favored = "White" if white_score > 0 else "Black"
        points = abs(white_score) / 100.0
        if compact:
            return f"{favored} +{points:.2f}"
        return f"Advantage: {favored} +{points:.2f}"

    @staticmethod
    def _append_text(widget: tk.Text, text: str, append: bool) -> None:
        widget.configure(state="normal")
        if not append:
            widget.delete("1.0", tk.END)
        widget.insert(tk.END, text)
        widget.configure(state="disabled")

    def _refresh_learning_stats(self) -> None:
        self.learning_stats_var.set(
            f"Learning DB: {self.dataset_path}\n"
            f"positions={self.learning_db.total_positions()} samples={self.learning_db.total_samples()}"
        )

    def _draw_board(self) -> None:
        self._recompute_board_geometry()
        self.canvas.delete("all")

        light = "#efe5cf"
        dark = "#7f9c78"
        board_border = "#2c3c2c"
        canvas_bg = "#1f2521"
        selected_color = "#f6d36f"
        hint_fill = "#2f7a43"
        last_move_color = "#d2c56b"
        check_color = "#d77f7f"

        canvas_w = max(1, int(self.canvas.winfo_width()))
        canvas_h = max(1, int(self.canvas.winfo_height()))
        self.canvas.create_rectangle(0, 0, canvas_w, canvas_h, fill=canvas_bg, outline=canvas_bg)

        board_x0 = self.board_offset_x
        board_y0 = self.board_offset_y
        board_x1 = board_x0 + self.board_pixels
        board_y1 = board_y0 + self.board_pixels
        border_pad = 3
        self.canvas.create_rectangle(
            board_x0 - border_pad,
            board_y0 - border_pad,
            board_x1 + border_pad,
            board_y1 + border_pad,
            fill=board_border,
            outline=board_border,
        )

        pad = max(1, self.cell_size // 32)
        check_square: Optional[tuple[int, int]] = None
        if self.state.is_in_check(self.state.white_to_move):
            check_square = self.state.white_king_pos if self.state.white_to_move else self.state.black_king_pos

        for row in range(8):
            for col in range(8):
                x0 = board_x0 + (col * self.cell_size) + pad
                y0 = board_y0 + (row * self.cell_size) + pad
                x1 = board_x0 + ((col + 1) * self.cell_size) - pad
                y1 = board_y0 + ((row + 1) * self.cell_size) - pad

                color = light if (row + col) % 2 == 0 else dark
                if self.last_move and (
                    (row, col) == (self.last_move.start_row, self.last_move.start_col)
                    or (row, col) == (self.last_move.end_row, self.last_move.end_col)
                ):
                    color = last_move_color
                if check_square == (row, col):
                    color = check_color
                if self.selected_square == (row, col):
                    color = selected_color
                self.canvas.create_rectangle(x0, y0, x1, y1, fill=color, outline=color)

        if self.selected_square:
            sel_row, sel_col = self.selected_square
            for move in self.legal_moves:
                if move.start_row == sel_row and move.start_col == sel_col:
                    cx = board_x0 + (move.end_col * self.cell_size) + (self.cell_size // 2)
                    cy = board_y0 + (move.end_row * self.cell_size) + (self.cell_size // 2)
                    if move.captured_piece == ".":
                        radius = max(4, self.cell_size // 8)
                        self.canvas.create_oval(cx - radius, cy - radius, cx + radius, cy + radius, fill=hint_fill, outline="")
                    else:
                        radius = max(9, self.cell_size // 4)
                        self.canvas.create_oval(
                            cx - radius,
                            cy - radius,
                            cx + radius,
                            cy + radius,
                            outline=hint_fill,
                            width=max(2, self.cell_size // 24),
                        )

        piece_font_size = max(18, min(56, int(self.cell_size * 0.72)))
        for row in range(8):
            for col in range(8):
                piece = self.state.board[row][col]
                if piece == ".":
                    continue
                symbol = PIECE_SYMBOLS[piece]
                cx = board_x0 + (col * self.cell_size) + (self.cell_size // 2)
                cy = board_y0 + (row * self.cell_size) + (self.cell_size // 2)
                if piece.isupper():
                    main = "#f9f9f9"
                    shadow = "#3f3f3f"
                else:
                    main = "#111111"
                    shadow = "#d6d6d6"
                self.canvas.create_text(
                    cx + max(1, self.cell_size // 30),
                    cy + max(1, self.cell_size // 30),
                    text=symbol,
                    font=("Segoe UI Symbol", piece_font_size),
                    fill=shadow,
                )
                self.canvas.create_text(
                    cx,
                    cy,
                    text=symbol,
                    font=("Segoe UI Symbol", piece_font_size),
                    fill=main,
                )

        coord_font_size = max(8, min(14, int(self.cell_size * 0.18)))
        for idx, file_name in enumerate("abcdefgh"):
            x = board_x0 + (idx * self.cell_size) + max(5, self.cell_size // 14)
            y = board_y1 - max(10, coord_font_size + 2)
            self.canvas.create_text(
                x,
                y,
                text=file_name,
                fill="#233323",
                anchor="w",
                font=("Segoe UI", coord_font_size, "bold"),
            )
        for idx, rank in enumerate("87654321"):
            x = board_x0 + max(5, self.cell_size // 14)
            y = board_y0 + (idx * self.cell_size) + max(8, coord_font_size)
            self.canvas.create_text(
                x,
                y,
                text=rank,
                fill="#233323",
                anchor="w",
                font=("Segoe UI", coord_font_size, "bold"),
            )

    def _on_close(self) -> None:
        self.running = False
        self.ai_busy = False
        self.simulation_busy = False
        self._stop_search_watchdog()
        try:
            self.root.destroy()
        except tk.TclError:
            return


def datetime_stamp(counter: int) -> str:
    return f"game_{counter:04d}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def run_app(initial_mode: str = MODE_AI_VS_AI) -> None:
    root = tk.Tk()
    AICompareApp(root, initial_mode=initial_mode)
    root.mainloop()
