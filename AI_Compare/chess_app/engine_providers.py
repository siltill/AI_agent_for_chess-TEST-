from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

from .engine import GameState
from .learning import LearningDatabase
from .move import Move


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from AI_Basic.chess_app.ai import ChessAI as BasicCoreAI  # type: ignore[import-not-found]
from AI_Basic.chess_app.engine import CastlingRights as BasicCastlingRights  # type: ignore[import-not-found]
from AI_Basic.chess_app.engine import GameState as BasicGameState  # type: ignore[import-not-found]
from AI_Improved.chess_app.ai import ChessAI as ImprovedCoreAI  # type: ignore[import-not-found]
from AI_Improved.chess_app.engine import CastlingRights as ImprovedCastlingRights  # type: ignore[import-not-found]
from AI_Improved.chess_app.engine import GameState as ImprovedGameState  # type: ignore[import-not-found]


ProgressCallback = Callable[[dict[str, Any]], None]
_LEARNING_DB_CACHE: dict[str, LearningDatabase] = {}


class EngineProvider(Protocol):
    provider_name: str
    last_info: dict[str, Any]

    def choose_move(
        self,
        state: GameState,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> Optional[Move]: ...

    def analyze_position(self, state: GameState) -> dict[str, Any]: ...

    def get_live_stats(self) -> dict[str, Any]: ...

    def export_internal_reasoning(self) -> dict[str, Any]: ...

    def export_confidence(self) -> float: ...

    def reset_session(self) -> None: ...

    def load_learning_data(self, version_name: Optional[str] = None) -> Optional[Path]: ...

    def save_learning_data(
        self,
        version_name: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Optional[Path]: ...


def _copy_state_for_engine(
    source: GameState,
    target_state_cls: type,
    target_castling_cls: type,
):
    target = target_state_cls()
    target.board = [row[:] for row in source.board]
    target.white_to_move = source.white_to_move
    target.castling_rights = target_castling_cls(
        wk=source.castling_rights.wk,
        wq=source.castling_rights.wq,
        bk=source.castling_rights.bk,
        bq=source.castling_rights.bq,
    )
    target.en_passant_target = source.en_passant_target
    target.halfmove_clock = source.halfmove_clock
    target.fullmove_number = source.fullmove_number
    target.white_king_pos = source.white_king_pos
    target.black_king_pos = source.black_king_pos
    target.move_stack = []
    return target


def _estimate_confidence(last_info: dict[str, Any]) -> float:
    candidates = list(last_info.get("root_candidates") or [])
    if not candidates:
        return 0.5
    top = int(candidates[0].get("score", last_info.get("score", 0)) or 0)
    if len(candidates) == 1:
        return 0.78
    second = int(candidates[1].get("score", top) or top)
    gap = abs(top - second)
    return max(0.05, min(0.99, 0.5 + (gap / 450.0)))


def _extract_alpha_beta(depth_details: object) -> str:
    if not isinstance(depth_details, list) or not depth_details:
        return "-"
    latest = depth_details[-1]
    if not isinstance(latest, dict):
        return "-"
    alpha_start = latest.get("alpha_start")
    beta_start = latest.get("beta_start")
    alpha_end = latest.get("alpha_end")
    beta_end = latest.get("beta_end")
    if alpha_start is None or beta_start is None:
        return "-"
    text = f"[{alpha_start},{beta_start}]"
    if alpha_end is not None and beta_end is not None:
        text = f"{text} -> [{alpha_end},{beta_end}]"
    return text


def _compact_progress_payload(mapped: dict[str, Any], phase: str) -> dict[str, Any]:
    payload = {
        "progress_phase": phase,
        "model": mapped.get("model"),
        "version": mapped.get("version"),
        "side": mapped.get("side"),
        "depth_reached": int(mapped.get("depth_reached", 0) or 0),
        "nodes": int(mapped.get("nodes", 0) or 0),
        "score": int(mapped.get("score", 0) or 0),
        "time_sec": float(mapped.get("time_sec", 0.0) or 0.0),
        "selected_move": mapped.get("selected_move"),
        "pv_line": list(mapped.get("pv_line") or [])[:12],
        "search_stats": dict(mapped.get("search_stats") or {}),
        "confidence": float(mapped.get("confidence", 0.5) or 0.5),
        "alpha_beta": _extract_alpha_beta(mapped.get("depth_details")),
    }
    if phase == "end":
        payload["root_candidates"] = list(mapped.get("root_candidates") or [])[:8]
    return payload


def _match_uci_move(state: GameState, uci: str) -> Optional[Move]:
    for move in state.generate_legal_moves():
        if move.uci() == uci:
            return move
    return None


@dataclass(slots=True)
class ProviderConfig:
    depth: int
    time_limit: float
    enable_time_logs: bool = False


class BaseProvider:
    provider_name = "base"
    provider_version = "v1"

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self.last_info: dict[str, Any] = {}

    def analyze_position(self, state: GameState) -> dict[str, Any]:
        snapshot = state.clone()
        self.choose_move(snapshot, progress_callback=None)
        return self.get_live_stats()

    def get_live_stats(self) -> dict[str, Any]:
        info = dict(self.last_info)
        info["provider"] = self.provider_name
        info["version"] = self.provider_version
        info["confidence"] = self.export_confidence()
        return info

    def export_internal_reasoning(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "version": self.provider_version,
            "pv_line": list(self.last_info.get("pv_line") or []),
            "root_candidates": list(self.last_info.get("root_candidates") or []),
            "depth_details": list(self.last_info.get("depth_details") or []),
        }

    def export_confidence(self) -> float:
        return _estimate_confidence(self.last_info)

    def reset_session(self) -> None:
        self.last_info = {}

    def load_learning_data(self, version_name: Optional[str] = None) -> Optional[Path]:
        return None

    def save_learning_data(
        self,
        version_name: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Optional[Path]:
        return None


class BasicProvider(BaseProvider):
    provider_name = "AI_Basic"
    provider_version = "v1"

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self._engine = BasicCoreAI(
            max_depth=config.depth,
            time_limit=config.time_limit,
            enable_time_logs=config.enable_time_logs,
        )

    def choose_move(
        self,
        state: GameState,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> Optional[Move]:
        engine_state = _copy_state_for_engine(state, BasicGameState, BasicCastlingRights)
        start = time.perf_counter()
        last_selected_uci: Optional[str] = None
        emitted_end = False

        def emit(core_info: dict[str, Any]) -> None:
            nonlocal last_selected_uci, emitted_end
            phase = str(core_info.get("progress_phase", "depth"))
            if phase == "end":
                emitted_end = True
            selected_uci = str(core_info.get("selected_move") or "")
            if selected_uci:
                last_selected_uci = selected_uci
            mapped = {
                "model": self.provider_name,
                "version": self.provider_version,
                "side": core_info.get("side", "white" if state.white_to_move else "black"),
                "depth_reached": int(core_info.get("depth_reached", 0) or 0),
                "nodes": int(core_info.get("nodes", 0) or 0),
                "score": int(core_info.get("score", 0) or 0),
                "time_sec": float(core_info.get("time_sec", 0.0) or 0.0),
                "selected_move": selected_uci or None,
                "pv_line": list(core_info.get("pv_line") or []),
                "depth_details": list(core_info.get("depth_details") or []),
                "root_candidates": list(core_info.get("root_candidates") or []),
                "search_stats": dict(core_info.get("search_stats") or {}),
            }
            mapped["confidence"] = _estimate_confidence(mapped)
            self.last_info = mapped
            if progress_callback:
                progress_callback(_compact_progress_payload(mapped, phase))

        selected = self._engine.choose_move(engine_state, progress_callback=emit)
        elapsed = max(0.0, time.perf_counter() - start)

        core_info = dict(self._engine.last_info)
        selected_uci = selected.uci() if selected else (last_selected_uci or None)
        self.last_info = {
            "model": self.provider_name,
            "version": self.provider_version,
            "side": core_info.get("side", "white" if state.white_to_move else "black"),
            "depth_reached": int(core_info.get("depth_reached", 0) or 0),
            "nodes": int(core_info.get("nodes", 0) or 0),
            "score": int(core_info.get("score", 0) or 0),
            "time_sec": float(core_info.get("time_sec", elapsed) or elapsed),
            "selected_move": selected_uci,
            "pv_line": list(core_info.get("pv_line") or []),
            "depth_details": list(core_info.get("depth_details") or []),
            "root_candidates": list(core_info.get("root_candidates") or []),
            "search_stats": dict(core_info.get("search_stats") or {}),
            "confidence": _estimate_confidence(core_info),
        }

        mapped = _match_uci_move(state, selected_uci) if selected_uci else None
        if progress_callback and not emitted_end:
            progress_callback(_compact_progress_payload(self.last_info, "end"))
        return mapped


class ImprovedProvider(BaseProvider):
    provider_name = "AI_Improved"

    def __init__(
        self,
        config: ProviderConfig,
        learning_data_path: Optional[Path] = None,
        learning_db: Optional[LearningDatabase] = None,
        versions_dir: Optional[Path] = None,
        provider_version: str = "v1",
    ) -> None:
        super().__init__(config)
        self.provider_version = "v1"
        self.learning_data_path = learning_data_path or (PROJECT_ROOT / "AI_Compare" / "data" / "improved_selfplay.jsonl")
        self.versions_dir = versions_dir or (PROJECT_ROOT / "AI_Compare" / "data" / "improved_versions")
        self.version_dataset_path = self.learning_data_path
        if provider_version and provider_version != "v1":
            version_path = self.versions_dir / f"{provider_version}.jsonl"
            if version_path.exists():
                self.provider_version = provider_version
                self.version_dataset_path = version_path
        self._learning_db = self._select_learning_db(learning_db)
        self._engine = ImprovedCoreAI(
            max_depth=config.depth,
            time_limit=config.time_limit,
            enable_time_logs=config.enable_time_logs,
        )
        if provider_version == "v1":
            self.provider_version = "v1"

    def _select_learning_db(self, external_db: Optional[LearningDatabase]) -> Optional[LearningDatabase]:
        if self.provider_version == "v1":
            if external_db is not None:
                return external_db
            cache_key = str(self.learning_data_path.resolve())
            cached = _LEARNING_DB_CACHE.get(cache_key)
            if cached is not None:
                return cached
            if not self.learning_data_path.exists():
                return None
            local_db = LearningDatabase(self.learning_data_path)
            local_db.ensure_loaded()
            _LEARNING_DB_CACHE[cache_key] = local_db
            return local_db

        cache_key = str(self.version_dataset_path.resolve())
        cached = _LEARNING_DB_CACHE.get(cache_key)
        if cached is not None:
            return cached
        if not self.version_dataset_path.exists():
            return None
        snapshot_db = LearningDatabase(self.version_dataset_path)
        snapshot_db.ensure_loaded()
        _LEARNING_DB_CACHE[cache_key] = snapshot_db
        return snapshot_db

    def _decorate_with_learning(
        self,
        position_sig: str,
        core_info: dict[str, Any],
    ) -> tuple[str, int, list[dict[str, Any]], int]:
        selected_uci = str(core_info.get("selected_move") or "")
        base_score = int(core_info.get("score", 0) or 0)
        candidates = [dict(candidate) for candidate in (core_info.get("root_candidates") or [])]
        if not candidates:
            return selected_uci, base_score, [], 0
        if self._learning_db is None or not position_sig:
            for candidate in candidates:
                candidate["learning_bias_cp"] = int(candidate.get("learning_bias_cp", 0) or 0)
                candidate["effective_score"] = int(candidate.get("score", 0) or 0)
            return selected_uci, base_score, candidates, 0

        learning_hits = 0
        for candidate in candidates:
            move_uci = str(candidate.get("move") or "")
            score = int(candidate.get("score", 0) or 0)
            bias = self._learning_db.get_move_bias(position_sig, move_uci) if move_uci else 0
            if bias != 0:
                learning_hits += 1
            candidate["learning_bias_cp"] = bias
            candidate["effective_score"] = score + bias

        candidates.sort(key=lambda item: int(item.get("effective_score", item.get("score", 0)) or 0), reverse=True)
        best_candidate = candidates[0]
        best_uci = str(best_candidate.get("move") or selected_uci)
        best_score = int(best_candidate.get("effective_score", best_candidate.get("score", base_score)) or base_score)
        return best_uci, best_score, candidates, learning_hits

    def choose_move(
        self,
        state: GameState,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> Optional[Move]:
        position_sig = state.position_signature() if hasattr(state, "position_signature") else ""
        engine_state = _copy_state_for_engine(state, ImprovedGameState, ImprovedCastlingRights)
        start = time.perf_counter()
        last_selected_uci: Optional[str] = None
        emitted_end = False

        def emit(core_info: dict[str, Any]) -> None:
            nonlocal last_selected_uci, emitted_end
            phase = str(core_info.get("progress_phase", "depth"))
            if phase == "end":
                emitted_end = True
            selected_uci, adjusted_score, adjusted_candidates, learning_hits = self._decorate_with_learning(
                position_sig,
                core_info,
            )
            if selected_uci:
                last_selected_uci = selected_uci
            search_stats = dict(core_info.get("search_stats") or {})
            search_stats["learning_hits"] = learning_hits
            mapped = {
                "model": self.provider_name,
                "version": self.provider_version,
                "side": core_info.get("side", "white" if state.white_to_move else "black"),
                "depth_reached": int(core_info.get("depth_reached", 0) or 0),
                "nodes": int(core_info.get("nodes", 0) or 0),
                "score": adjusted_score,
                "time_sec": float(core_info.get("time_sec", 0.0) or 0.0),
                "selected_move": selected_uci or None,
                "pv_line": list(core_info.get("pv_line") or []),
                "depth_details": list(core_info.get("depth_details") or []),
                "root_candidates": adjusted_candidates,
                "search_stats": search_stats,
            }
            mapped["confidence"] = _estimate_confidence(mapped)
            self.last_info = mapped
            if progress_callback:
                progress_callback(_compact_progress_payload(mapped, phase))

        selected = self._engine.choose_move(engine_state, progress_callback=emit)
        elapsed = max(0.0, time.perf_counter() - start)

        core_info = dict(self._engine.last_info)
        selected_uci, adjusted_score, adjusted_candidates, learning_hits = self._decorate_with_learning(
            position_sig,
            core_info,
        )
        selected_uci = selected_uci or (selected.uci() if selected else (last_selected_uci or None))
        search_stats = dict(core_info.get("search_stats") or {})
        search_stats["learning_hits"] = learning_hits
        self.last_info = {
            "model": self.provider_name,
            "version": self.provider_version,
            "side": core_info.get("side", "white" if state.white_to_move else "black"),
            "depth_reached": int(core_info.get("depth_reached", 0) or 0),
            "nodes": int(core_info.get("nodes", 0) or 0),
            "score": adjusted_score,
            "time_sec": float(core_info.get("time_sec", elapsed) or elapsed),
            "selected_move": selected_uci,
            "pv_line": list(core_info.get("pv_line") or []),
            "depth_details": list(core_info.get("depth_details") or []),
            "root_candidates": adjusted_candidates,
            "search_stats": search_stats,
            "confidence": _estimate_confidence(
                {
                    "score": adjusted_score,
                    "root_candidates": adjusted_candidates,
                }
            ),
        }

        mapped = _match_uci_move(state, selected_uci) if selected_uci else None
        if progress_callback and not emitted_end:
            progress_callback(_compact_progress_payload(self.last_info, "end"))
        return mapped

    def load_learning_data(self, version_name: Optional[str] = None) -> Optional[Path]:
        if version_name is None:
            return self.learning_data_path if self.learning_data_path.exists() else None
        version_path = self.versions_dir / f"{version_name}.jsonl"
        if not version_path.exists():
            return None
        self.learning_data_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(version_path, self.learning_data_path)
        cache_key = str(self.learning_data_path.resolve())
        _LEARNING_DB_CACHE.pop(cache_key, None)
        return self.learning_data_path

    def save_learning_data(
        self,
        version_name: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Optional[Path]:
        if not self.learning_data_path.exists():
            return None
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        version = version_name or f"AI_Improved_{timestamp}"
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        version_path = self.versions_dir / f"{version}.jsonl"
        shutil.copyfile(self.learning_data_path, version_path)
        meta = {
            "version": version,
            "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source_dataset": str(self.learning_data_path),
            "provider": self.provider_name,
            "provider_version": self.provider_version,
            "dataset_metrics": self._dataset_metrics(self.learning_data_path),
        }
        if metadata:
            meta.update(metadata)
        (self.versions_dir / f"{version}.meta.json").write_text(
            json.dumps(meta, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
        self.provider_version = version
        return version_path

    @staticmethod
    def _dataset_metrics(path: Path) -> dict[str, int]:
        samples = 0
        unique_positions: set[str] = set()
        if not path.exists():
            return {"samples": 0, "positions": 0}
        with path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                line = raw.strip()
                if not line:
                    continue
                samples += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                position = row.get("position")
                if isinstance(position, str) and position:
                    unique_positions.add(position)
        return {"samples": samples, "positions": len(unique_positions)}


def list_improved_versions(versions_dir: Optional[Path] = None) -> list[str]:
    folder = versions_dir or (PROJECT_ROOT / "AI_Compare" / "data" / "improved_versions")
    if not folder.exists():
        return []
    return sorted(path.stem for path in folder.glob("*.jsonl"))


def build_provider(
    name: str,
    depth: int,
    time_limit: float,
    learning_data_path: Optional[Path] = None,
    learning_db: Optional[LearningDatabase] = None,
    version_name: str = "v1",
) -> EngineProvider:
    config = ProviderConfig(depth=depth, time_limit=time_limit, enable_time_logs=False)
    lower = name.lower()
    if lower in {"improved", "ai_improved"}:
        return ImprovedProvider(
            config=config,
            learning_data_path=learning_data_path,
            learning_db=learning_db,
            provider_version=version_name,
        )
    return BasicProvider(config=config)
