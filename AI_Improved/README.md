# FinalProject AI (Advanced Negamax Engine)

This folder contains a recreated version of the chess application with a different AI model.

## AI Model
- Base algorithm: `Negamax` with `Alpha-Beta` pruning.
- Search framework: iterative deepening + quiescence search + transposition table.

## Added Optimizations
- Killer Moves
- History Heuristic
- Late Move Reductions (LMR)
- Aspiration Windows
- Null Move Pruning
- Principal Variation (PV) tracking
- Improved move ordering (TT move, PV move, captures, promotions, killer/history, center bonus)

## Gameplay Features
- Full legal chess rules:
- normal moves
- captures
- castling
- en passant
- promotion (auto-queen priority in UI)
- check, checkmate, stalemate detection

## UI Features
- Click-to-move board
- Move log
- Detailed AI panel with:
- search summary
- optimization counters
- depth breakdown
- root candidate table with evaluations, bounds, timing, and chosen move

## Run
From `FinalProject/AI`:

```powershell
python main.py
```

## Controls
- Click a piece, then click a target square.
- `R` or `Restart` to start a new game.
- `Switch Side` to play White or Black.
- Adjust AI depth/time in the right panel.
