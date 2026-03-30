# FinalProject Chess Game (Improved AI)

This project is a fully playable chess game with a stronger AI opponent.

## Features
- Full legal chess rules:
- normal moves
- captures
- castling
- en passant
- promotion (auto-queen priority in UI)
- check, checkmate, stalemate detection
- Improved AI:
- iterative deepening search
- minimax (negamax) + alpha-beta pruning
- move ordering (captures, promotions, transposition move)
- quiescence search to reduce horizon effects
- transposition table caching
- positional evaluation (piece-square tables, mobility, pawn structure, bishop pair, king safety)
- Desktop UI built with Tkinter:
- click-to-move board
- legal move hints
- move log
- restart and side switch

## Run
From the `FinalProject` folder:

```powershell
python main.py
```

## Controls
- Click a piece, then click target square to move.
- `R` key or `Restart` button to start a new game.
- `Switch Side` button to play as White or Black.
- AI depth and think-time can be adjusted from the side panel.
