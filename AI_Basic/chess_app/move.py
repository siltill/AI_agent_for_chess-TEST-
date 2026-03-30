from __future__ import annotations

from dataclasses import dataclass

from .constants import square_name


@dataclass(frozen=True, slots=True)
class Move:
    start_row: int
    start_col: int
    end_row: int
    end_col: int
    promotion: str | None = None
    is_en_passant: bool = False
    is_castling: bool = False
    captured_piece: str = "."

    def uci(self) -> str:
        promotion = self.promotion.lower() if self.promotion else ""
        return (
            f"{square_name(self.start_row, self.start_col)}"
            f"{square_name(self.end_row, self.end_col)}"
            f"{promotion}"
        )

    def same_core(self, other: "Move") -> bool:
        return (
            self.start_row == other.start_row
            and self.start_col == other.start_col
            and self.end_row == other.end_row
            and self.end_col == other.end_col
            and self.promotion == other.promotion
            and self.is_en_passant == other.is_en_passant
            and self.is_castling == other.is_castling
        )

    def __str__(self) -> str:
        return self.uci()
