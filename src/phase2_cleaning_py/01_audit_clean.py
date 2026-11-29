#!/usr/bin/env python3
"""
Phase 2 - Cleaning (Python): audit + clean raw move-level data.

Tracker rows covered:
  1. Load db and report raw data      -> reports/tables/cleaning_audit.csv
  2. Filter invalid/noisy observations
  3. Parse raw Stockfish strings (eval_before, eval_after)
  4. Compute per-move thinking time (time_spent_sec)

Run from repo root:
    python src/phase2_cleaning_py/01_audit_clean.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW_PATH = Path("data/interim/raw_moves.parquet")
AUDIT_PATH = Path("reports/tables/cleaning_audit.csv")
CLEAN_PATH = Path("data/interim/moves_clean.parquet")

MIN_TOTAL_PLIES = 10
MATE_CP = 10_000
CLIP_CP = 1_000


# ---------------------------------------------------------------------------
# Task 1 - Load db and report raw data
# ---------------------------------------------------------------------------
def load_and_audit(path: Path, audit_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)

    rows = [
        {"metric": "total_games", "column": "", "value": df["game_id"].nunique()},
        {"metric": "total_plies", "column": "", "value": len(df)},
    ]
    for col, rate in df.isna().mean().items():
        rows.append({"metric": "missing_rate", "column": col, "value": round(rate, 6)})

    # rating_tier is set on focal-player rows only
    tiers = (df[df["is_focal_player"] == 1]
             .groupby("rating_tier")["game_id"].nunique())
    for tier, n in tiers.items():
        rows.append({"metric": "games_per_tier", "column": tier, "value": n})

    audit_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(audit_path, index=False)
    print(f"Audit written -> {audit_path}")
    return df


# ---------------------------------------------------------------------------
# Task 2 - Filter invalid/noisy observations
# ---------------------------------------------------------------------------
def filter_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["game_id", "ply"]).reset_index(drop=True)

    # Preserve context with shifts BEFORE filtering (opponent rows and
    # ply 1-2 are removed below).
    df["clock_prev_sec"] = (df.groupby(["game_id", "player_color"])
                            ["clock_remaining_sec"].shift(1))            # own clock_{i-2}
    df["opponent_clock_sec"] = df.groupby("game_id")["clock_remaining_sec"].shift(1)
    df["opponent_rating"] = np.where(df["player_color"] == "white",
                                     df["black_rating"], df["white_rating"])

    n0 = len(df)
    # drop games whose move log doesn't start at ply 1
    df = df[df.groupby("game_id")["ply"].transform("min") == 1]
    n_start = len(df)
    df = df[df["total_plies"] >= MIN_TOTAL_PLIES]
    n1 = len(df)
    df = df[df["ply"] > 2]
    n2 = len(df)
    df = df[df["is_focal_player"] == 1]
    n3 = len(df)

    print(f"Filter: {n0:,} rows -> starts at ply 1: {n_start:,} -> total_plies>={MIN_TOTAL_PLIES}: {n1:,} "
          f"-> ply>2: {n2:,} -> focal only: {n3:,}")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Task 3 - Parse raw Stockfish strings
# ---------------------------------------------------------------------------
def parse_evals(df: pd.DataFrame) -> pd.DataFrame:
    # Lichess evals are centipawns from White's perspective; mate as '#n' / '#-n'.
    pov = np.where(df["player_color"] == "white", 1, -1)

    for col in ["eval_before", "eval_after"]:
        s = df[col].astype("string").str.strip()
        mate = s.str.extract(r"^#(-?)(\d+)$").fillna("")
        is_mate = mate[1] != ""

        cp_white = pd.to_numeric(s.where(~is_mate), errors="coerce").astype("float64")
        mate_sign = np.where(mate[0] == "-", -1, 1)
        # '#0' = side to move is already mated, i.e. the mover just delivered mate
        mate_sign = np.where(mate[1] == "0", pov, mate_sign)
        cp_white = cp_white.mask(is_mate, mate_sign * MATE_CP)

        df[f"{col}_cp"] = (cp_white * pov).clip(-CLIP_CP, CLIP_CP)
    return df


# ---------------------------------------------------------------------------
# Task 4 - Compute per-move thinking time
# ---------------------------------------------------------------------------
def compute_time_spent(df: pd.DataFrame) -> pd.DataFrame:
    # dt_i = clock_{i-2} - clock_i + increment_sec
    dt = df["clock_prev_sec"] - df["clock_remaining_sec"] + df["increment_sec"]
    df["time_anomaly_flag"] = dt < 0          # lag compensation / Berserk edge cases
    df["time_spent_sec"] = dt.clip(lower=0)
    print(f"Negative thinking times flagged and capped to 0: {int(df['time_anomaly_flag'].sum()):,}")
    return df


def main() -> None:
    df = load_and_audit(RAW_PATH, AUDIT_PATH)
    df = filter_rows(df)
    df = parse_evals(df)
    df = compute_time_spent(df)

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CLEAN_PATH, index=False)
    print(f"Clean data: {len(df):,} rows, {df['game_id'].nunique():,} games -> {CLEAN_PATH}")


if __name__ == "__main__":
    main()
