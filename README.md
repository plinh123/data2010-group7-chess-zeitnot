# data2010-group7-chess-zeitnot

This project investigates when and why human decision-making breaks down under time pressure in chess. Using timestamped move logs and Stockfish evaluations, we model the shift from slow, deliberate calculation (System 2) to fast, error-prone pattern intuition (System 1). Rather than predicting match winners, our goal is to identify and forecast the exact moments players crack under pressure and commit catastrophic blunders.

```
data2010-group7-chess-zeitnot/
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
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
│   │   └── survival_first_blunder.parquet
│   └── raw/
│       ├── lichess_game.ndjson
│       └── stratified_players.csv
├── docs/
│   └── DATA2010_Group7 (1).pdf
├── reports/
│   ├── figures/
│   │   ├── fig_defensive_asymmetry_zeitnot.png
│   │   └── fig_mixed_effects_qq.png
│   ├── tables/
│   │   ├── cleaning_audit.csv
│   │   ├── mixed_effects_diagnostics.csv
│   │   ├── mixed_effects_results.csv
│   │   ├── null_handling_audit.csv
│   │   └── track3_descriptive_stats.csv
│   └── task15_mixed_effects_report.md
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
    └── phase3_inference_py/
        ├── __init__.py
        ├── 00_prep_inference_panels.py
        └── 01_mixed_effects.py
```
