#!/usr/bin/env python3
"""
Phase 2 - Null Handling (Python): resolve remaining missing values in moves_clean.parquet.

Rules follow the `moves_clean` tab of the team's Data Explore sheet:
  1. eval_after / eval_after_cp_self / eval_after_cp (645 nulls):
     Occur exclusively on terminal checkmating moves delivered by the focal
     player (move_san ending in '#'), where Lichess omits the post-move
     [%eval] tag instead of recording '#0'.
     -> Set is_mate_after = True, eval_after = '#0',
        eval_after_cp_self = 10000.0, eval_after_cp = 1000.0,
        and flag_terminal_mate_imputed = True.
  2. burn_rate (280 nulls):
     Occur when clock_prev_sec == 0 (sub-second zeitnot producing 0 / 0).
     -> Apply a sub-second floor np.maximum(clock_prev_sec, 0.5) to reflect
        sub-second zeitnot pressure rather than 0.0, and add
        flag_zero_prev_clock = (clock_prev_sec == 0).
  3. winner (25,577 nulls):
     No winner for draw / stalemate / insufficient-material games.
     -> Fill with 'draw'.
  4. opp_prev_time_spent_sec (5,933 nulls):
     Structural missingness when player_color == 'white' at ply == 3
     (right after Black's opening move at ply 2 before clocks tick).
     -> Add flag_opp_prev_time_missing = True and fill with 0.0.

Run from repo root:
    python src/phase2_cleaning_py/02_handle_nulls.py
  or:
    python -m src.phase2_cleaning_py.02_handle_nulls
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IN = PROJECT_ROOT / "data" / "interim" / "moves_clean.parquet"
DEFAULT_OUT = PROJECT_ROOT / "data" / "processed" / "moves_nulls_handled.parquet"
DEFAULT_AUDIT = PROJECT_ROOT / "reports" / "tables" / "null_handling_audit.csv"

MATE_CP = 10_000.0
CLIP_CP = 1_000.0
SUBSECOND_FLOOR_SEC = 0.5

REQUIRED_COLS = [
    "game_id",
    "ply",
    "player_color",
    "move_san",
    "clock_prev_sec",
    "time_spent_sec",
    "burn_rate",
    "opp_prev_time_spent_sec",
    "winner",
    "eval_after",
    "is_mate_after",
    "eval_after_cp_self",
    "eval_after_cp",
]


def handle_nulls(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply verified deterministic null-handling rules and return (clean_df, audit_df)."""
    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing required columns: {missing_cols}")

    df = df.copy()
    audit_rows: list[dict] = []

    def record(column: str, n_before: int, n_after: int, rule: str) -> None:
        audit_rows.append(
            {
                "column": column,
                "nulls_before": int(n_before),
                "nulls_after": int(n_after),
                "rows_handled": int(n_before - n_after),
                "rule": rule,
            }
        )

    # 1. eval_after / eval_after_cp_self / eval_after_cp -> terminal checkmates ('#')
    eval_null_before = int(df["eval_after"].isna().sum())
    cp_self_null_before = int(df["eval_after_cp_self"].isna().sum())
    cp_null_before = int(df["eval_after_cp"].isna().sum())

    missing_eval_after = (
        df["eval_after"].isna()
        | df["eval_after_cp_self"].isna()
        | df["eval_after_cp"].isna()
    )
    terminal_mate = missing_eval_after & df["move_san"].str.endswith("#", na=False)
    non_mate_missing = int((missing_eval_after & ~terminal_mate).sum())
    if non_mate_missing > 0:
        raise ValueError(
            f"Unexpected {non_mate_missing} non-checkmate rows with missing eval_after"
        )

    df["flag_terminal_mate_imputed"] = terminal_mate
    df.loc[terminal_mate, "is_mate_after"] = True
    df.loc[terminal_mate, "eval_after"] = "#0"
    df.loc[terminal_mate, "eval_after_cp_self"] = MATE_CP
    df.loc[terminal_mate, "eval_after_cp"] = CLIP_CP

    mate_rule = (
        "Terminal checkmate (move_san ending in '#'): "
        "is_mate_after=True, eval_after='#0', eval_after_cp_self=10000.0, eval_after_cp=1000.0"
    )
    record("eval_after", eval_null_before, int(df["eval_after"].isna().sum()), mate_rule)
    record(
        "eval_after_cp_self",
        cp_self_null_before,
        int(df["eval_after_cp_self"].isna().sum()),
        mate_rule,
    )
    record("eval_after_cp", cp_null_before, int(df["eval_after_cp"].isna().sum()), mate_rule)

    # 2. burn_rate -> sub-second floor np.maximum(clock_prev_sec, 0.5)
    burn_null_before = int(df["burn_rate"].isna().sum())
    non_zero_clock_null = int((df["burn_rate"].isna() & df["clock_prev_sec"].ne(0)).sum())
    if non_zero_clock_null > 0:
        raise ValueError(
            f"Unexpected {non_zero_clock_null} missing burn_rate rows with clock_prev_sec != 0"
        )

    df["flag_zero_prev_clock"] = df["clock_prev_sec"].eq(0)
    df["burn_rate"] = df["time_spent_sec"] / np.maximum(
        df["clock_prev_sec"], SUBSECOND_FLOOR_SEC
    )
    record(
        "burn_rate",
        burn_null_before,
        int(df["burn_rate"].isna().sum()),
        f"Sub-second zeitnot floor: time_spent_sec / np.maximum(clock_prev_sec, {SUBSECOND_FLOOR_SEC})",
    )

    # 3. winner -> drawn / stalemate games have no winner
    winner_null_before = int(df["winner"].isna().sum())
    df["winner"] = df["winner"].fillna("draw")
    record(
        "winner",
        winner_null_before,
        int(df["winner"].isna().sum()),
        "No winner on draw/stalemate games: filled with 'draw'",
    )

    # 4. opp_prev_time_spent_sec -> White's first kept move (ply == 3, after Black's ply 2)
    opp_null_before = int(df["opp_prev_time_spent_sec"].isna().sum())
    opp_missing = df["opp_prev_time_spent_sec"].isna()
    unexpected_opp = int(
        (opp_missing & ~(df["player_color"].eq("white") & df["ply"].eq(3))).sum()
    )
    if unexpected_opp > 0:
        raise ValueError(
            f"Unexpected {unexpected_opp} missing opp_prev_time_spent_sec rows outside (white, ply==3)"
        )

    df["flag_opp_prev_time_missing"] = opp_missing
    df["opp_prev_time_spent_sec"] = df["opp_prev_time_spent_sec"].fillna(0.0)
    record(
        "opp_prev_time_spent_sec",
        opp_null_before,
        int(df["opp_prev_time_spent_sec"].isna().sum()),
        "White's first kept turn (ply==3 after Black's move 1 before clocks start): "
        "filled with 0.0 + flag_opp_prev_time_missing=True",
    )

    # Final zero-null verification across the entire table
    remaining = df.isna().sum()
    remaining = remaining[remaining > 0]
    if not remaining.empty:
        raise ValueError(f"Unhandled nulls remain after cleaning: {remaining.to_dict()}")

    return df, pd.DataFrame(audit_rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Handle remaining null values in data/interim/moves_clean.parquet."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_IN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    args = parser.parse_args()

    raw_clean = pd.read_parquet(args.input, engine="pyarrow")
    n_before = len(raw_clean)
    nulls_before = int(raw_clean.isna().sum().sum())

    handled, audit_df = handle_nulls(raw_clean)
    assert len(handled) == n_before, f"Row count mismatch: {len(handled)} != {n_before}"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    handled.to_parquet(args.output, engine="pyarrow", index=False)
    audit_df.to_csv(args.audit, index=False)

    print(
        f"Input:  {n_before:,} rows x {raw_clean.shape[1]} cols "
        f"| total nulls = {nulls_before:,} -> {args.input}"
    )
    print(
        f"Output: {len(handled):,} rows x {handled.shape[1]} cols "
        f"| total nulls = {int(handled.isna().sum().sum()):,} -> {args.output}"
    )
    print(f"Audit:  {args.audit}")
    for _, row in audit_df.iterrows():
        print(
            f"  - {row['column']}: {row['nulls_before']:,} -> {row['nulls_after']:,} "
            f"({row['rule']})"
        )


if __name__ == "__main__":
    main()
