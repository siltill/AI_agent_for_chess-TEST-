from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .constants import BOARD_SIZE
from .move import Move


@dataclass(slots=True)
class CastlingRights:
    wk: bool = True
    wq: bool = True
    bk: bool = True
    bq: bool = True

    def copy(self) -> "CastlingRights":
        return CastlingRights(self.wk, self.wq, self.bk, self.bq)


@dataclass(slots=True)
class UndoInfo:
    move: Move
    captured_piece: str
    en_passant_target: Optional[Tuple[int, int]]
    castling_rights: CastlingRights
    halfmove_clock: int
    fullmove_number: int
    white_king_pos: Tuple[int, int]
    black_king_pos: Tuple[int, int]


class GameState:
    def __init__(self) -> None:
        self.board: List[List[str]] = [
            list("rnbqkbnr"),
            list("pppppppp"),
            list("........"),
            list("........"),
            list("........"),
            list("........"),
            list("PPPPPPPP"),
            list("RNBQKBNR"),
        ]
        self.white_to_move: bool = True
        self.castling_rights = CastlingRights()
        self.en_passant_target: Optional[Tuple[int, int]] = None
        self.halfmove_clock: int = 0
        self.fullmove_number: int = 1
        self.white_king_pos: Tuple[int, int] = (7, 4)
        self.black_king_pos: Tuple[int, int] = (0, 4)
        self.move_stack: List[UndoInfo] = []

    def clone(self) -> "GameState":
        clone = GameState.__new__(GameState)
        clone.board = [row[:] for row in self.board]
        clone.white_to_move = self.white_to_move
        clone.castling_rights = self.castling_rights.copy()
        clone.en_passant_target = self.en_passant_target
        clone.halfmove_clock = self.halfmove_clock
        clone.fullmove_number = self.fullmove_number
        clone.white_king_pos = self.white_king_pos
        clone.black_king_pos = self.black_king_pos
        clone.move_stack = []
        return clone

    def hash_key(self) -> tuple:
        return (
            tuple("".join(row) for row in self.board),
            self.white_to_move,
            self.castling_rights.wk,
            self.castling_rights.wq,
            self.castling_rights.bk,
            self.castling_rights.bq,
            self.en_passant_target,
        )

    @staticmethod
    def _in_bounds(row: int, col: int) -> bool:
        return 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE

    def generate_legal_moves(self) -> List[Move]:
        candidate_moves = self.generate_pseudo_legal_moves(self.white_to_move)
        legal_moves: List[Move] = []
        side_to_move = self.white_to_move
        for move in candidate_moves:
            self.make_move(move)
            if not self.is_in_check(side_to_move):
                legal_moves.append(move)
            self.undo_move()
        return legal_moves

    def generate_pseudo_legal_moves(self, for_white: bool) -> List[Move]:
        moves: List[Move] = []
        for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):
                piece = self.board[row][col]
                if piece == "." or piece.isupper() != for_white:
                    continue
                piece_type = piece.upper()
                if piece_type == "P":
                    self._generate_pawn_moves(row, col, for_white, moves)
                elif piece_type == "N":
                    self._generate_knight_moves(row, col, for_white, moves)
                elif piece_type == "B":
                    self._generate_slider_moves(
                        row, col, for_white, moves, [(-1, -1), (-1, 1), (1, -1), (1, 1)]
                    )
                elif piece_type == "R":
                    self._generate_slider_moves(
                        row, col, for_white, moves, [(-1, 0), (1, 0), (0, -1), (0, 1)]
                    )
                elif piece_type == "Q":
                    self._generate_slider_moves(
                        row,
                        col,
                        for_white,
                        moves,
                        [(-1, -1), (-1, 1), (1, -1), (1, 1), (-1, 0), (1, 0), (0, -1), (0, 1)],
                    )
                elif piece_type == "K":
                    self._generate_king_moves(row, col, for_white, moves)
        return moves

    def _generate_pawn_moves(self, row: int, col: int, for_white: bool, moves: List[Move]) -> None:
        direction = -1 if for_white else 1
        start_row = 6 if for_white else 1
        promotion_row = 0 if for_white else 7

        one_step = row + direction
        if self._in_bounds(one_step, col) and self.board[one_step][col] == ".":
            if one_step == promotion_row:
                for promo in ("Q", "R", "B", "N"):
                    moves.append(Move(row, col, one_step, col, promotion=promo))
            else:
                moves.append(Move(row, col, one_step, col))
                two_step = row + (2 * direction)
                if row == start_row and self.board[two_step][col] == ".":
                    moves.append(Move(row, col, two_step, col))

        for delta_col in (-1, 1):
            target_row = row + direction
            target_col = col + delta_col
            if not self._in_bounds(target_row, target_col):
                continue

            target_piece = self.board[target_row][target_col]
            if target_piece != "." and target_piece.isupper() != for_white:
                if target_row == promotion_row:
                    for promo in ("Q", "R", "B", "N"):
                        moves.append(
                            Move(
                                row,
                                col,
                                target_row,
                                target_col,
                                promotion=promo,
                                captured_piece=target_piece,
                            )
                        )
                else:
                    moves.append(
                        Move(
                            row,
                            col,
                            target_row,
                            target_col,
                            captured_piece=target_piece,
                        )
                    )
            elif self.en_passant_target == (target_row, target_col):
                captured_row = target_row + 1 if for_white else target_row - 1
                captured_piece = self.board[captured_row][target_col]
                moves.append(
                    Move(
                        row,
                        col,
                        target_row,
                        target_col,
                        is_en_passant=True,
                        captured_piece=captured_piece,
                    )
                )

    def _generate_knight_moves(self, row: int, col: int, for_white: bool, moves: List[Move]) -> None:
        for delta_row, delta_col in [
            (-2, -1),
            (-2, 1),
            (-1, -2),
            (-1, 2),
            (1, -2),
            (1, 2),
            (2, -1),
            (2, 1),
        ]:
            target_row = row + delta_row
            target_col = col + delta_col
            if not self._in_bounds(target_row, target_col):
                continue
            target_piece = self.board[target_row][target_col]
            if target_piece == ".":
                moves.append(Move(row, col, target_row, target_col))
            elif target_piece.isupper() != for_white:
                moves.append(
                    Move(
                        row,
                        col,
                        target_row,
                        target_col,
                        captured_piece=target_piece,
                    )
                )

    def _generate_slider_moves(
        self,
        row: int,
        col: int,
        for_white: bool,
        moves: List[Move],
        directions: List[Tuple[int, int]],
    ) -> None:
        for delta_row, delta_col in directions:
            target_row = row + delta_row
            target_col = col + delta_col
            while self._in_bounds(target_row, target_col):
                target_piece = self.board[target_row][target_col]
                if target_piece == ".":
                    moves.append(Move(row, col, target_row, target_col))
                else:
                    if target_piece.isupper() != for_white:
                        moves.append(
                            Move(
                                row,
                                col,
                                target_row,
                                target_col,
                                captured_piece=target_piece,
                            )
                        )
                    break
                target_row += delta_row
                target_col += delta_col

    def _generate_king_moves(self, row: int, col: int, for_white: bool, moves: List[Move]) -> None:
        for delta_row in (-1, 0, 1):
            for delta_col in (-1, 0, 1):
                if delta_row == 0 and delta_col == 0:
                    continue
                target_row = row + delta_row
                target_col = col + delta_col
                if not self._in_bounds(target_row, target_col):
                    continue
                target_piece = self.board[target_row][target_col]
                if target_piece == ".":
                    moves.append(Move(row, col, target_row, target_col))
                elif target_piece.isupper() != for_white:
                    moves.append(
                        Move(
                            row,
                            col,
                            target_row,
                            target_col,
                            captured_piece=target_piece,
                        )
                    )
        self._generate_castling_moves(for_white, moves)

    def _generate_castling_moves(self, for_white: bool, moves: List[Move]) -> None:
        row = 7 if for_white else 0
        king_piece = "K" if for_white else "k"
        if self.board[row][4] != king_piece:
            return
        if self.is_in_check(for_white):
            return

        if for_white:
            if (
                self.castling_rights.wk
                and self.board[row][5] == "."
                and self.board[row][6] == "."
                and self.board[row][7] == "R"
                and not self.is_square_attacked(row, 5, by_white=False)
                and not self.is_square_attacked(row, 6, by_white=False)
            ):
                moves.append(Move(row, 4, row, 6, is_castling=True))
            if (
                self.castling_rights.wq
                and self.board[row][1] == "."
                and self.board[row][2] == "."
                and self.board[row][3] == "."
                and self.board[row][0] == "R"
                and not self.is_square_attacked(row, 3, by_white=False)
                and not self.is_square_attacked(row, 2, by_white=False)
            ):
                moves.append(Move(row, 4, row, 2, is_castling=True))
        else:
            if (
                self.castling_rights.bk
                and self.board[row][5] == "."
                and self.board[row][6] == "."
                and self.board[row][7] == "r"
                and not self.is_square_attacked(row, 5, by_white=True)
                and not self.is_square_attacked(row, 6, by_white=True)
            ):
                moves.append(Move(row, 4, row, 6, is_castling=True))
            if (
                self.castling_rights.bq
                and self.board[row][1] == "."
                and self.board[row][2] == "."
                and self.board[row][3] == "."
                and self.board[row][0] == "r"
                and not self.is_square_attacked(row, 3, by_white=True)
                and not self.is_square_attacked(row, 2, by_white=True)
            ):
                moves.append(Move(row, 4, row, 2, is_castling=True))

    def is_square_attacked(self, row: int, col: int, by_white: bool) -> bool:
        pawn_row = row + 1 if by_white else row - 1
        pawn_piece = "P" if by_white else "p"
        for delta_col in (-1, 1):
            pawn_col = col + delta_col
            if self._in_bounds(pawn_row, pawn_col) and self.board[pawn_row][pawn_col] == pawn_piece:
                return True

        knight_piece = "N" if by_white else "n"
        for delta_row, delta_col in [
            (-2, -1),
            (-2, 1),
            (-1, -2),
            (-1, 2),
            (1, -2),
            (1, 2),
            (2, -1),
            (2, 1),
        ]:
            target_row = row + delta_row
            target_col = col + delta_col
            if self._in_bounds(target_row, target_col) and self.board[target_row][target_col] == knight_piece:
                return True

        bishop_piece = "B" if by_white else "b"
        rook_piece = "R" if by_white else "r"
        queen_piece = "Q" if by_white else "q"
        king_piece = "K" if by_white else "k"

        for delta_row, delta_col in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
            target_row = row + delta_row
            target_col = col + delta_col
            while self._in_bounds(target_row, target_col):
                piece = self.board[target_row][target_col]
                if piece != ".":
                    if piece in (bishop_piece, queen_piece):
                        return True
                    break
                target_row += delta_row
                target_col += delta_col

        for delta_row, delta_col in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            target_row = row + delta_row
            target_col = col + delta_col
            while self._in_bounds(target_row, target_col):
                piece = self.board[target_row][target_col]
                if piece != ".":
                    if piece in (rook_piece, queen_piece):
                        return True
                    break
                target_row += delta_row
                target_col += delta_col

        for delta_row in (-1, 0, 1):
            for delta_col in (-1, 0, 1):
                if delta_row == 0 and delta_col == 0:
                    continue
                target_row = row + delta_row
                target_col = col + delta_col
                if self._in_bounds(target_row, target_col) and self.board[target_row][target_col] == king_piece:
                    return True

        return False

    def is_in_check(self, for_white: bool) -> bool:
        king_row, king_col = self.white_king_pos if for_white else self.black_king_pos
        return self.is_square_attacked(king_row, king_col, by_white=not for_white)

    def make_move(self, move: Move) -> None:
        piece = self.board[move.start_row][move.start_col]
        captured_piece = move.captured_piece
        if captured_piece == ".":
            if move.is_en_passant:
                captured_row = move.end_row + (1 if piece.isupper() else -1)
                captured_piece = self.board[captured_row][move.end_col]
            else:
                captured_piece = self.board[move.end_row][move.end_col]

        self.move_stack.append(
            UndoInfo(
                move=move,
                captured_piece=captured_piece,
                en_passant_target=self.en_passant_target,
                castling_rights=self.castling_rights.copy(),
                halfmove_clock=self.halfmove_clock,
                fullmove_number=self.fullmove_number,
                white_king_pos=self.white_king_pos,
                black_king_pos=self.black_king_pos,
            )
        )

        self.board[move.start_row][move.start_col] = "."
        if move.is_en_passant:
            captured_row = move.end_row + (1 if piece.isupper() else -1)
            self.board[captured_row][move.end_col] = "."
        if move.is_castling:
            if move.end_col == 6:
                rook_piece = "R" if piece.isupper() else "r"
                self.board[move.end_row][5] = rook_piece
                self.board[move.end_row][7] = "."
            elif move.end_col == 2:
                rook_piece = "R" if piece.isupper() else "r"
                self.board[move.end_row][3] = rook_piece
                self.board[move.end_row][0] = "."

        if move.promotion:
            promoted_piece = move.promotion if piece.isupper() else move.promotion.lower()
            self.board[move.end_row][move.end_col] = promoted_piece
        else:
            self.board[move.end_row][move.end_col] = piece

        if piece == "K":
            self.white_king_pos = (move.end_row, move.end_col)
        elif piece == "k":
            self.black_king_pos = (move.end_row, move.end_col)

        self._update_castling_rights(piece, move, captured_piece)

        if piece.upper() == "P" and abs(move.end_row - move.start_row) == 2:
            self.en_passant_target = ((move.start_row + move.end_row) // 2, move.start_col)
        else:
            self.en_passant_target = None

        if piece.upper() == "P" or captured_piece != ".":
            self.halfmove_clock = 0
        else:
            self.halfmove_clock += 1

        if piece.islower():
            self.fullmove_number += 1

        self.white_to_move = not self.white_to_move

    def undo_move(self) -> None:
        if not self.move_stack:
            return

        undo = self.move_stack.pop()
        move = undo.move
        self.white_to_move = not self.white_to_move

        self.castling_rights = undo.castling_rights
        self.en_passant_target = undo.en_passant_target
        self.halfmove_clock = undo.halfmove_clock
        self.fullmove_number = undo.fullmove_number
        self.white_king_pos = undo.white_king_pos
        self.black_king_pos = undo.black_king_pos

        moved_piece = self.board[move.end_row][move.end_col]
        if move.promotion:
            moved_piece = "P" if self.white_to_move else "p"

        self.board[move.start_row][move.start_col] = moved_piece

        if move.is_en_passant:
            self.board[move.end_row][move.end_col] = "."
            captured_row = move.end_row + (1 if moved_piece.isupper() else -1)
            self.board[captured_row][move.end_col] = undo.captured_piece
        else:
            self.board[move.end_row][move.end_col] = undo.captured_piece

        if move.is_castling:
            rook_piece = "R" if moved_piece.isupper() else "r"
            if move.end_col == 6:
                self.board[move.end_row][7] = rook_piece
                self.board[move.end_row][5] = "."
            elif move.end_col == 2:
                self.board[move.end_row][0] = rook_piece
                self.board[move.end_row][3] = "."

    def _update_castling_rights(self, piece: str, move: Move, captured_piece: str) -> None:
        if piece == "K":
            self.castling_rights.wk = False
            self.castling_rights.wq = False
        elif piece == "k":
            self.castling_rights.bk = False
            self.castling_rights.bq = False
        elif piece == "R":
            if (move.start_row, move.start_col) == (7, 0):
                self.castling_rights.wq = False
            elif (move.start_row, move.start_col) == (7, 7):
                self.castling_rights.wk = False
        elif piece == "r":
            if (move.start_row, move.start_col) == (0, 0):
                self.castling_rights.bq = False
            elif (move.start_row, move.start_col) == (0, 7):
                self.castling_rights.bk = False

        if captured_piece == "R":
            if (move.end_row, move.end_col) == (7, 0):
                self.castling_rights.wq = False
            elif (move.end_row, move.end_col) == (7, 7):
                self.castling_rights.wk = False
        elif captured_piece == "r":
            if (move.end_row, move.end_col) == (0, 0):
                self.castling_rights.bq = False
            elif (move.end_row, move.end_col) == (0, 7):
                self.castling_rights.bk = False
