# data2010-group7-chess-zeitnot-

This project investigates when and why human decision-making breaks down under time pressure in
chess. Using timestamped move logs and Stockfish evaluations, we model the shift from slow, deliberate
calculation (System 2 ) to fast, error-prone pattern intuition (System 1 ). Rather than predicting match
winners, our goal is to identify and forecast the exact moments players crack under pressure and commit
catastrophic blunders.

```
data2010-group7-chess-zeitnot/
├── .gitignore                      # Excludes raw data, SQLite/DB dumps, .env, R/Python caches
├── .env.example                    # Template for DB credentials and Lichess API token
├── README.md                       # Project overview, setup instructions, and pipeline execution order
├── Makefile                        # One-command automation for Phases 1 -> 4
├── requirements.txt                # Python dependencies
├── renv.lock                       # R reproducible environment lockfile
│
├── config/
│   └── config.yaml                 # Shared constants
│
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── sql/
│   ├── 01_schema_ddl.sql
│
├── src/
|   ├── phase1_ingestion_py
|       └── __init__.py
│
├── notebooks/
├── outputs/
│   ├── figures/
│   ├── models/
│   └── tables/
│
└── docs/
    ├── proposal/
    │   └── DATA2010_Group7.pdf
    └── report/
        ├── main.tex
        └── references.bib
```
