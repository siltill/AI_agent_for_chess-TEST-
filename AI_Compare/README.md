# Unified Chess Analysis Platform

`AI_Compare` is the unified application layer over existing model folders:
- `FinalProject/AI_Basic`
- `FinalProject/AI_Improved`

The platform reuses those engines directly via adapters and adds:
- unified gameplay orchestration (Human vs AI, AI vs AI, Simulation, Arena)
- independent Judge analysis
- strict JSON report schema validation
- HTML report viewer (simple + advanced) rendered from JSON
- model reasoning pages
- versioned `AI_Improved` snapshots

## Architecture

- `main.py` - single entry point for all modes
- `chess_app/engine.py` - legal move engine and game state
- `chess_app/engine_providers.py` - standardized provider API + adapters for `AI_Basic`/`AI_Improved`
- `chess_app/judge.py` - objective post-game judge
- `chess_app/report_schema.py` - strict report schema validation
- `chess_app/analysis.py` - pipeline: game record -> judge -> JSON -> HTML
- `chess_app/runner.py` - batch simulation/training runner with opening diversity
- `chess_app/compare_ui.py` - compact GUI with live stats and report launch
- `chess_app/learning.py` - training dataset persistence + dedup/diversity weighting

Data outputs:
- `data/improved_selfplay.jsonl`
- `data/improved_versions/*.jsonl` and `*.meta.json`
- `reports/<game>.json`
- `reports/<game>.html` (advanced)
- `reports/<game>_simple.html` (simple)
- `reports/<game>_reasoning_basic.html`
- `reports/<game>_reasoning_improved.html`

## Run

From `FinalProject/AI_Compare`:

```powershell
python main.py --mode gui
```

Other modes:

```powershell
python main.py --mode human_vs_ai
python main.py --mode ai_vs_ai
python main.py --mode simulate --games 100 --white-agent improved --black-agent basic --report-mode advanced
python main.py --mode arena --games 20 --save-reports
```

Versioning:

```powershell
python main.py --mode snapshot --snapshot-name AI_Improved_v2
python main.py --mode list_versions
python main.py --mode arena --white-version AI_Improved_v2
```

## Processing Pipeline

1. Game execution
2. Subjective move logging (model view)
3. Judge objective post-analysis
4. JSON schema validation
5. HTML rendering from JSON

## Notes

- Main screen stays compact: board, controls, live stats, simulation progress, `Open Last Report`.
- Optional details panel (move history / analysis / legend) can be shown/hidden via `Toggle Details Panel`.
- Detailed engine panels can be shown/hidden inside details via `Toggle Engine Details`.
- White/Black can use independent `AI_Improved` versions (`v1` or saved snapshots) directly from GUI.
- Engine stats are updated from completed iterative-deepening depths (stable, throttled live updates).
- Search execution is protected by hard-timeout watchdog + fallback move recovery to avoid permanent UI hangs.
- Simulation uses opening diversity sampling to reduce repetitive trajectories.
