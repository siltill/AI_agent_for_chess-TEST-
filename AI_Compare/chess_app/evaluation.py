from __future__ import annotations

from .constants import PIECE_VALUES, piece_square_bonus
from .engine import GameState


def evaluate_white(state: GameState) -> int:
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

    score -= pawn_structure_penalty(white_pawns_per_file)
    score += pawn_structure_penalty(black_pawns_per_file)

    white_mobility = len(state.generate_pseudo_legal_moves(True))
    black_mobility = len(state.generate_pseudo_legal_moves(False))
    score += 3 * (white_mobility - black_mobility)

    if state.white_king_pos in ((7, 6), (7, 2)):
        score += 20
    if state.black_king_pos in ((0, 6), (0, 2)):
        score -= 20

    return score


def evaluate_for_side_to_move(state: GameState) -> int:
    white_score = evaluate_white(state)
    return white_score if state.white_to_move else -white_score


def pawn_structure_penalty(pawns_per_file: list[int]) -> int:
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
