#!/usr/bin/env python3
"""
Phase 2 - Cleaning (Python): audit + clean raw move-level data.

Tracker rows covered:
  1. Load db and report raw data      -> reports/tables/cleaning_audit.csv
  2. Filter invalid/noisy observations
  3. Parse raw Stockfish strings (eval_before, eval_after)
  4. Compute per-move thinking time (time_spent_sec)

Order of operations (important):
  Lags (own previous clock, opponent clock) are computed on the FULL data
  BEFORE filtering. Ply 1-2 rows supply the clock baseline for ply 3-4, and
  opponent rows disappear once we keep only focal-player moves.

Data issues found in raw_moves.parquet (Nov 2026 pull) and handled here:
  * is_focal_player = 1 on BOTH colours in ~96 games -> rebuilt from
    player_id == focal_player_id (agrees with focal_color everywhere).
  * ~200 games start at ply 2 (White's first move missing, odd opening
    clocks) -> dropped as incomplete (DROP_INCOMPLETE_GAMES).
  * No berserk column -> berserk inferred when a player's first clock is
    <= 55% of initial_time_sec; berserk players get no increment.
  * rating_tier is the focal player's tier -> broadcast per game from the
    focal player's rows only (opponents who are also sampled carry their own).
  * '#0' (position already mate, final ply) has no sign -> set from context:
    after the move the mover has mated (+10000 for the mover).

Run from repo root:
    python src/phase2_cleaning_py/01_audit_clean.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
DEFAULT_IN = Path("data/interim/raw_moves.parquet")
DEFAULT_OUT = Path("data/interim/moves_clean.parquet")
AUDIT_OUT = Path("reports/tables/cleaning_audit.csv")

MATE_CP = 10_000
CLIP_CP = 1_000
MIN_TOTAL_PLIES = 10
BERSERK_RATIO = 0.55            # first clock / initial time at or below this -> berserk
DROP_INCOMPLETE_GAMES = True    # ply sequence must be exactly 1..total_plies
TIER_ORDER = ["1300-1599", "1600-1899", "1900-2199", "2200+"]

REQUIRED = ["game_id", "ply", "player_id", "player_color", "focal_player_id",
            "clock_remaining_sec", "eval_before", "eval_after", "white_rating",
            "black_rating", "initial_time_sec", "increment_sec", "total_plies",
            "rating_tier"]

audit: list[dict] = []


def log(stage: str, metric: str, value, column: str = "", group: str = "") -> None:
    audit.append({"stage": stage, "metric": metric, "column": column,
                  "group": group, "value": value})


# --------------------------------------------------------------------------
# Step 1 - diagnostics
# --------------------------------------------------------------------------
def snapshot(df: pd.DataFrame, stage: str, skip: tuple[str, ...] = ()) -> None:
    log(stage, "n_rows", len(df))
    log(stage, "n_games", df["game_id"].nunique())
    log(stage, "n_focal_rows", int(df["is_focal_player"].sum()))
    for col in df.columns:
        if col not in skip:
            log(stage, "missing_rate", round(float(df[col].isna().mean()), 6), column=col)
    tiers = df.groupby("game_id")["rating_tier"].agg(
        lambda s: s.dropna().iloc[0] if s.notna().any() else pd.NA)
    counts = tiers.value_counts(dropna=False)
    for tier in TIER_ORDER + [t for t in counts.index if t not in TIER_ORDER]:
        if tier in counts.index:
            log(stage, "n_games_by_tier", int(counts[tier]),
                group="missing" if pd.isna(tier) else str(tier))


# --------------------------------------------------------------------------
# Fixes to raw fields
# --------------------------------------------------------------------------
def fix_raw(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["game_id", "ply"], kind="mergesort").reset_index(drop=True)

    focal = (df["player_id"] == df["focal_player_id"]).astype("int64")
    wrong = df["is_focal_player"] != focal
    log("fix", "is_focal_player_rows_corrected", int(wrong.sum()))
    log("fix", "is_focal_player_games_corrected", int(df.loc[wrong, "game_id"].nunique()))
    df["is_focal_player"] = focal

    focal_tier = (df.loc[focal.eq(1) & df["rating_tier"].notna()]
                  .groupby("game_id")["rating_tier"].first())
    df["rating_tier"] = df["game_id"].map(focal_tier)

    white = df["player_color"].eq("white")
    df["player_rating"] = np.where(white, df["white_rating"], df["black_rating"])
    df["opponent_rating"] = np.where(white, df["black_rating"], df["white_rating"])
    return df


# --------------------------------------------------------------------------
# Step 4 (before filtering) - thinking time + opponent context
# --------------------------------------------------------------------------
def add_time_and_context(df: pd.DataFrame) -> pd.DataFrame:
    side = df.groupby(["game_id", "player_color"], sort=False)

    # clock_{i-2} in the interleaved sequence = own previous clock
    df["clock_prev_sec"] = side["clock_remaining_sec"].shift(1)

    # Berserk = started on ~half clock AND never received increment (clock never rises).
    # A half clock whose clock does rise is a short start, not berserk -> keep increment.
    first_clock = side["clock_remaining_sec"].transform("first")
    half_start = first_clock <= BERSERK_RATIO * df["initial_time_sec"]
    gained = (df["clock_remaining_sec"] > df["clock_prev_sec"]).groupby(
        [df["game_id"], df["player_color"]], sort=False).transform("any")
    df["is_berserk"] = half_start & ~(gained & (df["increment_sec"] > 0))
    df["increment_eff_sec"] = df["increment_sec"].where(~df["is_berserk"], 0).astype("float64")
    raw_dt = df["clock_prev_sec"] - df["clock_remaining_sec"] + df["increment_eff_sec"]

    df["flag_time_negative"] = raw_dt < 0                # lag compensation / time added
    df["time_spent_sec"] = raw_dt.clip(lower=0)
    df["burn_rate"] = df["time_spent_sec"] / df["clock_prev_sec"].where(df["clock_prev_sec"] > 0)

    game = df.groupby("game_id", sort=False)
    df["opp_clock_sec"] = game["clock_remaining_sec"].shift(1)       # opponent after their last move
    df["opp_prev_time_spent_sec"] = game["time_spent_sec"].shift(1)

    berserk_sides = df.loc[df["is_berserk"], ["game_id", "player_color"]].drop_duplicates()
    log("time", "n_berserk_player_games", len(berserk_sides))
    log("time", "n_negative_time_capped_to_0", int(df["flag_time_negative"].sum()))
    log("time", "n_time_missing_first_move_per_side", int(raw_dt.isna().sum()))
    return df


# --------------------------------------------------------------------------
# Step 3 - Stockfish evals (raw: centipawn ints from White's POV, '#n' mates)
# --------------------------------------------------------------------------
def parse_eval(s: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    s = s.astype("string").str.strip()
    m = s.str.extract(r"^#\s*([+-]?)\s*(\d+)$")
    is_mate = m[1].notna().to_numpy(dtype=bool)
    neg = m[0].eq("-").fillna(False).to_numpy(dtype=bool)
    num = pd.to_numeric(s.where(~is_mate), errors="coerce").to_numpy(dtype="float64")
    mate0 = m[1].eq("0").fillna(False).to_numpy(dtype=bool)     # '#0': sign set by caller
    cp = np.where(is_mate, np.where(neg, -MATE_CP, MATE_CP), num)
    idx = s.index
    return pd.Series(cp, index=idx), pd.Series(is_mate, index=idx), pd.Series(mate0, index=idx)


def add_evals(df: pd.DataFrame) -> pd.DataFrame:
    sign = np.where(df["player_color"].eq("white"), 1.0, -1.0)
    for which in ("before", "after"):
        raw = df[f"eval_{which}"]
        cp, mate, mate0 = parse_eval(raw)
        cp_self = cp * sign
        # '#0' = already checkmate: after the move the mover delivered mate (+),
        # before the move the side to move is mated (-).
        cp_self = cp_self.mask(mate0, MATE_CP if which == "after" else -MATE_CP)
        df[f"is_mate_{which}"] = mate
        df[f"eval_{which}_cp_self"] = cp_self                       # unclipped, mate = +-10000
        df[f"eval_{which}_cp"] = cp_self.clip(-CLIP_CP, CLIP_CP)    # analysis-ready
        log("eval", "n_mate", int(mate.sum()), column=f"eval_{which}")
        log("eval", "n_mate0_already_mate", int(mate0.sum()), column=f"eval_{which}")
        log("eval", "n_missing", int(raw.isna().sum()), column=f"eval_{which}")
        log("eval", "n_unparsed_nonnull", int((raw.notna() & cp.isna()).sum()), column=f"eval_{which}")
        log("eval", "n_clipped", int((cp_self.abs() > CLIP_CP).sum()), column=f"eval_{which}")
    return df


# --------------------------------------------------------------------------
# Step 2 - filters
# --------------------------------------------------------------------------
def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("game_id")["ply"]
    complete = (g.transform("min").eq(1)
                & g.transform("max").eq(df["total_plies"])
                & g.transform("size").eq(df["total_plies"]))

    steps = [(f"total_plies >= {MIN_TOTAL_PLIES}", df["total_plies"] >= MIN_TOTAL_PLIES)]
    if DROP_INCOMPLETE_GAMES:
        steps.append(("complete ply sequence 1..total_plies", complete))
    steps += [("ply >= 3", df["ply"] >= 3),
              ("is_focal_player", df["is_focal_player"].eq(1))]

    keep = pd.Series(True, index=df.index)
    for name, cond in steps:
        before_rows, before_games = int(keep.sum()), df.loc[keep, "game_id"].nunique()
        keep &= cond
        log("filter", "rows_dropped", before_rows - int(keep.sum()), group=name)
        log("filter", "games_dropped", before_games - df.loc[keep, "game_id"].nunique(), group=name)
    return df[keep].reset_index(drop=True)


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Audit + clean raw move data")
    ap.add_argument("--input", type=Path, default=DEFAULT_IN)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--audit", type=Path, default=AUDIT_OUT)
    args = ap.parse_args()

    raw = pd.read_parquet(args.input)
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")

    snapshot(raw, "raw")

    df = fix_raw(raw)
    df = add_time_and_context(df)
    df = add_evals(df)
    df = apply_filters(df)
    snapshot(df, "clean")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output, index=False)
    pd.DataFrame(audit).to_csv(args.audit, index=False)

    print(f"Raw:   {len(raw):,} rows | {raw['game_id'].nunique():,} games")
    print(f"Clean: {len(df):,} rows | {df['game_id'].nunique():,} games")
    print(f"-> {args.output}\n-> {args.audit}")


if __name__ == "__main__":
    main()
