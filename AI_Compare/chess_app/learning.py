from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional


@dataclass(slots=True)
class MoveStats:
    visits: int = 0
    eval_sum: float = 0.0
    mover_result_sum: float = 0.0

    def register(self, eval_cp: int, mover_result: float, weight: float = 1.0) -> None:
        self.visits += 1
        self.eval_sum += float(eval_cp) * float(weight)
        self.mover_result_sum += float(mover_result) * float(weight)

    @property
    def avg_eval(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.eval_sum / self.visits

    @property
    def avg_result(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.mover_result_sum / self.visits


class LearningDatabase:
    def __init__(
        self,
        dataset_path: str | Path,
        min_visits_for_bias: int = 2,
        max_positions: int = 200_000,
    ) -> None:
        self.path = Path(dataset_path)
        self.min_visits_for_bias = min_visits_for_bias
        self.max_positions = max_positions
        self._stats: Dict[str, Dict[str, MoveStats]] = {}
        self._opening_counts: Dict[str, int] = {}
        self._loaded = False

    def load(self) -> None:
        self._stats = {}
        self._opening_counts = {}
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.touch()
            self._loaded = True
            return

        with self.path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._apply_entry(row)
        self._loaded = True

    def _apply_entry(self, row: dict) -> None:
        position = str(row.get("position") or "")
        move = str(row.get("move") or "")
        if not position or not move:
            return
        eval_cp = int(row.get("eval_cp", 0) or 0)
        mover_result = float(row.get("mover_result", 0.0) or 0.0)
        weight = float(row.get("diversity_weight", 1.0) or 1.0)

        position_bucket = self._stats.setdefault(position, {})
        move_stats = position_bucket.setdefault(move, MoveStats())
        move_stats.register(eval_cp=eval_cp, mover_result=mover_result, weight=weight)
        opening_name = str(row.get("opening_name") or "")
        if opening_name:
            self._opening_counts[opening_name] = self._opening_counts.get(opening_name, 0) + 1

        if len(self._stats) > self.max_positions:
            self._drop_low_value_positions(target_size=int(self.max_positions * 0.95))

    def _drop_low_value_positions(self, target_size: int) -> None:
        if len(self._stats) <= target_size:
            return
        ranked_positions = sorted(
            self._stats.items(),
            key=lambda item: sum(move_stats.visits for move_stats in item[1].values()),
            reverse=True,
        )
        self._stats = dict(ranked_positions[:target_size])

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def get_move_bias(self, position: str, move: str) -> int:
        self.ensure_loaded()
        position_stats = self._stats.get(position)
        if not position_stats:
            return 0
        move_stats = position_stats.get(move)
        if not move_stats or move_stats.visits < self.min_visits_for_bias:
            return 0

        confidence = min(1.0, math.log1p(move_stats.visits) / 4.0)
        eval_term = move_stats.avg_eval * 0.08
        result_term = move_stats.avg_result * 55.0
        count_term = math.log1p(move_stats.visits) * 8.0
        bias = int((eval_term + result_term + count_term) * confidence)
        return max(-120, min(120, bias))

    def describe_move(self, position: str, move: str) -> Optional[dict]:
        self.ensure_loaded()
        move_stats = self._stats.get(position, {}).get(move)
        if not move_stats:
            return None
        return {
            "visits": move_stats.visits,
            "avg_eval_cp": round(move_stats.avg_eval, 1),
            "avg_mover_result": round(move_stats.avg_result, 3),
            "bias_cp": self.get_move_bias(position, move),
        }

    def append_game(self, entries: list[dict], game_outcome: str) -> int:
        self.ensure_loaded()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        appended = 0
        timestamp = datetime.now(timezone.utc).isoformat()
        batch_repetition: dict[str, int] = {}

        with self.path.open("a", encoding="utf-8") as handle:
            for entry in entries:
                position = str(entry.get("position") or "")
                move = str(entry.get("move") or "")
                side = str(entry.get("side") or "")
                if not position or not move or side not in {"white", "black"}:
                    continue
                scenario = str(entry.get("scenario") or "selfplay")
                opponent_agent = str(entry.get("opponent_agent") or "unknown")
                opening_name = str(entry.get("opening_name") or "")
                repetition_key = f"{position}|{move}|{scenario}|{opponent_agent}"
                repeats = batch_repetition.get(repetition_key, 0)
                if repeats >= 2:
                    continue
                batch_repetition[repetition_key] = repeats + 1

                eval_cp = int(entry.get("eval_cp", 0) or 0)

                if game_outcome == "draw":
                    mover_result = 0.0
                elif game_outcome == "white_win":
                    mover_result = 1.0 if side == "white" else -1.0
                elif game_outcome == "black_win":
                    mover_result = 1.0 if side == "black" else -1.0
                else:
                    mover_result = 0.0

                is_novel_position = position not in self._stats
                opening_repeats = self._opening_counts.get(opening_name, 0) if opening_name else 0
                opening_penalty = 1.0 / (1.0 + (opening_repeats * 0.04))
                diversity_weight = (1.0 if is_novel_position else 0.55) * opening_penalty
                diversity_weight = max(0.20, min(1.0, diversity_weight))

                row = {
                    "timestamp_utc": timestamp,
                    "position": position,
                    "move": move,
                    "side": side,
                    "eval_cp": eval_cp,
                    "mover_result": mover_result,
                    "outcome": game_outcome,
                    "agent": entry.get("agent", "improved"),
                    "agent_version": entry.get("agent_version", "v1"),
                    "ply": int(entry.get("ply", 0) or 0),
                    "top_candidates": entry.get("top_candidates") or [],
                    "quality_label": entry.get("quality_label"),
                    "quality_loss_cp": entry.get("quality_loss_cp"),
                    "eval_before_cp": entry.get("eval_before_cp"),
                    "eval_after_cp": entry.get("eval_after_cp"),
                    "eval_delta_cp": entry.get("eval_delta_cp"),
                    "best_move": entry.get("best_move"),
                    "pv_line": entry.get("pv_line"),
                    "report_path": entry.get("report_path"),
                    "scenario": scenario,
                    "opponent_agent": opponent_agent,
                    "opponent_version": entry.get("opponent_version", "v1"),
                    "opening_name": opening_name,
                    "diversity_weight": diversity_weight,
                }
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
                self._apply_entry(row)
                appended += 1
        return appended

    def total_positions(self) -> int:
        self.ensure_loaded()
        return len(self._stats)

    def total_samples(self) -> int:
        self.ensure_loaded()
        return sum(
            move_stats.visits
            for moves in self._stats.values()
            for move_stats in moves.values()
        )
