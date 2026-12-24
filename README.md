# data2010-group7-chess-zeitnot

This project investigates when and why human decision-making breaks down under time pressure in chess. Using timestamped move logs and Stockfish evaluations, we model the shift from slow, deliberate calculation (System 2) to fast, error-prone pattern intuition (System 1). Rather than predicting match winners, our goal is to identify and forecast the exact moments players crack under pressure and commit catastrophic blunders.

```
data2010-group7-chess-zeitnot/
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── run_repro.py
├── config/
│   └── config.yaml
├── data/
│   ├── interim/
│   │   ├── chess_zeitnot.db
│   │   ├── moves_clean.parquet
│   │   ├── players_profiles.json
│   │   └── raw_moves.parquet
│   ├── processed/
│   │   ├── moves_nulls_handled.parquet
│   │   ├── paired_blunder_times.parquet
│   │   ├── player_archetypes.parquet
│   │   └── survival_first_blunder.parquet
│   └── raw/
│       ├── lichess_game.ndjson
│       └── stratified_players.csv
├── docs/
│   └── DATA2010_Group7 (1).pdf
├── reports/
│   ├── figures/
│   │   ├── fig_archetype_pacing_curves.png
│   │   ├── fig_archetype_resilience.png
│   │   ├── fig_blunder_timing_shift.png
│   │   ├── fig_cox_forest_hr.png
│   │   ├── fig_defensive_asymmetry_zeitnot.png
│   │   ├── fig_km_tilt_survival.png
│   │   └── fig_mixed_effects_qq.png
│   ├── tables/
│   │   ├── archetype_resilience_profile.csv
│   │   ├── cleaning_audit.csv
│   │   ├── clustering_model_selection.csv
│   │   ├── cox_ph_diagnostics.csv
│   │   ├── cox_results.csv
│   │   ├── mixed_effects_diagnostics.csv
│   │   ├── mixed_effects_results.csv
│   │   ├── null_handling_audit.csv
│   │   ├── reproducibility_manifest.csv
│   │   ├── track3_descriptive_stats.csv
│   │   └── wilcoxon_blunder_timing.csv
│   ├── task15_mixed_effects_report.md
│   └── task22_24_track5_report.md
└── src/
    ├── phase1_ingestion_py/
    │   ├── __init__.py
    │   ├── build_sessions.py
    │   ├── fetch_lichess.py
    │   ├── load_db.py
    │   ├── parse_moves.py
    │   └── seed_players.py
    ├── phase2_cleaning_py/
    │   ├── __init__.py
    │   ├── 01_audit_clean.py
    │   └── 02_handle_nulls.py
    ├── phase3_inference_py/
    │   ├── __init__.py
    │   ├── 00_prep_inference_panels.py
    │   ├── 01_mixed_effects.py
    │   ├── 02_cox_survival.py
    │   └── 03_paired_wilcoxon.py
    └── phase5_clustering_py/
        ├── __init__.py
        ├── 01_pacing_archetypes.py
        └── 02_archetype_resilience.py
```

## Regenerate the Track 3 inference panels

From the repository root, run the following with the dependencies in `requirements.txt` installed.

```bash
python -m src.phase3_inference_py.00_prep_inference_panels
```

The script reads `data/processed/moves_nulls_handled.parquet` and writes three tables.

| Output | What it contains |
| --- | --- |
| `reports/tables/track3_descriptive_stats.csv` | Overall and stratified move, game, and player counts, win-probability loss, and blunder rates. |
| `data/processed/survival_first_blunder.parquet` | Start–stop intervals for Cox analysis. Each game ends at its first blunder or its last observed focal-player move. |
| `data/processed/paired_blunder_times.parquet` | Same-player turns immediately before, during, and after eligible blunders for paired timing analysis. Player-level medians repeat across that player's rows. |

To reproduce the tables in a separate output folder, pass both the output root and the input path.

```bash
python -m src.phase3_inference_py.00_prep_inference_panels --root task16-check --input data/processed/moves_nulls_handled.parquet
```
