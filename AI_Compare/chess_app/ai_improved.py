from __future__ import annotations

from typing import Any, Callable, Optional

from .engine import GameState
from .engine_providers import build_provider
from .move import Move

MATE_SCORE = 100_000
DRAW_SCORE = 0
INF_SCORE = 1_000_000
MODEL_NAME = "AI_Compare.ImprovedProviderAdapter"


class ChessAI:
    """
    Backward-compatible adapter.

    The unified platform now sources improved engine logic from `AI_Improved`.
    This wrapper preserves old imports while avoiding duplicated AI code.
    """

    def __init__(
        self,
        max_depth: int = 5,
        time_limit: float = 2.0,
        enable_time_logs: bool = True,
        version_name: str = "v1",
    ) -> None:
        del enable_time_logs
        self._provider = build_provider(
            name="improved",
            depth=max_depth,
            time_limit=time_limit,
            version_name=version_name,
        )
        self.last_info: dict[str, Any] = {}

    def choose_move(
        self,
        state: GameState,
        progress_callback: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> Optional[Move]:
        move = self._provider.choose_move(state, progress_callback=progress_callback)
        self.last_info = dict(self._provider.last_info)
        return move
