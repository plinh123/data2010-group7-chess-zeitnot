# data2010-group7-chess-zeitnot-

This project investigates when and why human decision-making breaks down under time pressure in chess. Using timestamped move logs and Stockfish evaluations, we model the shift from slow, deliberate calculation (System 2) to fast, error-prone pattern intuition (System 1). Rather than predicting match winners, our goal is to identify and forecast the exact moments players crack under pressure and commit catastrophic blunders.

```
data2010-group7-chess-zeitnot/
├── .env
├── .env.example
├── .gitignore
├── README.md
├── config/
│   └── config.yaml
├── data/
│   ├── interim/
│   │   ├── chess_zeitnot.db
│   │   ├── players_profiles.json
│   │   └── raw_moves.parquet
│   └── raw/
│       ├── lichess_game.ndjson
│       └── stratified_players.csv
├── docs/
│   └── DATA2010_Group7 (1).pdf
├── outputs/
│   ├── figures
│   ├── models
│   └── tables
├── sql/
│   ├── 01_schema_ddl.sql
│   ├── 02_indexes_constraints.sql
│   └── 03_analytical_views.sql
└── src/
    └── phase1_ingestion_py/
        ├── __init__.py
        ├── build_sessions.py
        ├── fetch_lichess.py
        ├── load_db.py
        ├── parse_moves.py
        └── seed_players.py
```
