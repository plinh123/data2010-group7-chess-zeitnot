#!/usr/bin/env python3
"""
Phase 4 - Task #18 (Python): Leakage-Free GroupKFold CV Harness & Feature Contracts.

Loads data/processed/moves_nulls_handled.parquet and config/config.yaml, derives
strictly causal lagged pacing-rhythm features per (game_id, focal_player_id),
enforces three explicit anti-leakage feature contracts (Set A for RQ1 Regression,
Set B1 for RQ2 Strict Rhythm-Only Classification, Set B2 for RQ2 Full Pre-Move
Context Ablation), and verifies 5-fold player-grouped CV splits have zero player,
game, or session overlap.

Outputs:
  - reports/tables/ml_feature_schema.csv

Run from repo root:
    python -m src.phase4_ml_py.cv_utils
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "moves_nulls_handled.parquet"
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"
DEFAULT_SCHEMA_CSV = PROJECT_ROOT / "reports" / "tables" / "ml_feature_schema.csv"

BOARD_POSTURE_CP = 100.0
CATEGORICAL_COLS = ["perf_type", "time_of_day"]

# Feature Contract 1: Set A (RQ1 Explanatory Regression on win_prob_loss)
SET_A_NUMERIC = [
    "clock_prev_sec",
    "clock_frac_before",
    "time_spent_sec",
    "burn_rate",
    "legal_moves_count",
    "eval_before_cp",
    "wp_before",
    "ply",
    "move_number",
    "cum_time_spent_sec",
    "clock_diff_vs_opp",
    "opp_prev_time_spent_sec",
    "player_rating",
    "rating_diff",
    "initial_time_sec",
    "increment_eff_sec",
    "has_increment",
    "is_berserk_int",
    "is_black",
    "consecutive_game_count",
    "prior_loss_streak",
    "flag_time_negative_int",
    "flag_zero_prev_clock_int",
    "flag_opp_prev_time_missing_int",
]
SET_A_FEATURES = SET_A_NUMERIC + CATEGORICAL_COLS

# Feature Contract 2: Set B1 (RQ2 Strict Early-Warning — Rhythm & Game Duration ONLY)
SET_B1_NUMERIC = [
    "clock_prev_sec",
    "clock_frac_before",
    "cum_time_spent_sec",
    "ply",
    "move_number",
    "time_spent_lag1",
    "time_spent_lag2",
    "time_spent_lag3",
    "burn_rate_lag1",
    "burn_rate_lag2",
    "burn_rate_lag3",
    "rolling_mean_time_3",
    "rolling_std_time_3",
    "rolling_mean_time_5",
    "rolling_mean_burn_3",
    "time_trend_lag1_vs_roll3",
    "opp_prev_time_spent_sec",
    "clock_diff_vs_opp",
    "initial_time_sec",
    "increment_eff_sec",
    "has_increment",
    "is_berserk_int",
    "consecutive_game_count",
    "prior_loss_streak",
    "flag_zero_prev_clock_int",
    "flag_opp_prev_time_missing_int",
]
SET_B1_FEATURES = SET_B1_NUMERIC + CATEGORICAL_COLS

# Feature Contract 3: Set B2 (RQ2 Full Pre-Move Context Ablation)
SET_B2_EXTRA_NUMERIC = [
    "legal_moves_count",
    "eval_before_cp",
    "wp_before",
    "is_defending",
    "is_black",
    "player_rating",
    "rating_diff",
    "prior_blunders_in_game",
]
SET_B2_NUMERIC = SET_B1_NUMERIC + SET_B2_EXTRA_NUMERIC
SET_B2_FEATURES = SET_B2_NUMERIC + CATEGORICAL_COLS

# Strictly forbidden columns by scope (automated anti-leakage guardrails)
FORBIDDEN_ALWAYS_POSTMOVE = {
    "eval_after",
    "eval_after_cp",
    "eval_after_cp_self",
    "is_mate_after",
    "wp_after",
    "win_prob_loss",
    "is_blunder",
    "clock_remaining_sec",
    "winner",
    "status",
    "total_plies",
    "flag_terminal_mate_imputed",
}

FORBIDDEN_IN_B2 = FORBIDDEN_ALWAYS_POSTMOVE | {
    "time_spent_sec",
    "burn_rate",
    "flag_time_negative",
    "flag_time_negative_int",
}

FORBIDDEN_IN_B1 = FORBIDDEN_IN_B2 | {
    "eval_before",
    "eval_before_cp",
    "eval_before_cp_self",
    "is_mate_before",
    "wp_before",
    "legal_moves_count",
    "is_defending",
    "board_posture",
    "player_rating",
    "opponent_rating",
    "rating_diff",
    "white_rating",
    "black_rating",
    "rating_tier",
    "prior_blunders_in_game",
    "is_black",
}


@dataclass(frozen=True)
class MLConfig:
    n_splits: int = 5
    random_seed: int = 2010
    wp_scaling_k: float = 0.00368208
    blunder_cutoff: float = 0.20


def load_ml_config(config_path: Path = DEFAULT_CONFIG) -> MLConfig:
    """Load CV and math constants from config/config.yaml."""
    cfg = {}
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    cv = cfg.get("cross_validation", {})
    mc = cfg.get("math_constants", {})
    return MLConfig(
        n_splits=int(cv.get("n_splits", 5)),
        random_seed=int(cv.get("random_seed", 2010)),
        wp_scaling_k=float(mc.get("wp_scaling_k", 0.00368208)),
        blunder_cutoff=float(mc.get("blunder_delta_wp_cutoff", 0.20)),
    )


def load_and_engineer_ml_frame(
    input_path: Path = DEFAULT_INPUT,
    cfg: MLConfig | None = None,
) -> pd.DataFrame:
    """Load moves_nulls_handled.parquet and compute strictly causal Track 4 ML features."""
    if cfg is None:
        cfg = load_ml_config()

    df = pd.read_parquet(input_path, engine="pyarrow")
    if df.isna().any().any():
        bad = df.isna().sum()
        raise ValueError(f"Expected 0 nulls in {input_path}, found: {bad[bad > 0].to_dict()}")

    df = df.sort_values(["game_id", "ply"], kind="mergesort").reset_index(drop=True)

    # Outcomes from unclipped mover-perspective centipawns
    wp_before = 1.0 / (1.0 + np.exp(-cfg.wp_scaling_k * df["eval_before_cp_self"].to_numpy("float64")))
    wp_after = 1.0 / (1.0 + np.exp(-cfg.wp_scaling_k * df["eval_after_cp_self"].to_numpy("float64")))
    df["wp_before"] = wp_before
    df["wp_after"] = wp_after
    df["win_prob_loss"] = np.maximum(0.0, wp_before - wp_after)
    df["is_blunder"] = (df["win_prob_loss"] >= cfg.blunder_cutoff).astype("int64")

    # Pre-move core variables
    df["move_number"] = ((df["ply"].astype("int64") + 1) // 2).astype("int64")
    df["clock_frac_before"] = (
        df["clock_prev_sec"].astype("float64") / df["initial_time_sec"].astype("float64")
    )
    df["clock_diff_vs_opp"] = (
        df["clock_prev_sec"].astype("float64") - df["opp_clock_sec"].astype("float64")
    )
    df["rating_diff"] = (
        df["player_rating"].astype("float64") - df["opponent_rating"].astype("float64")
    )
    df["has_increment"] = (df["increment_eff_sec"].astype("float64") > 0).astype("int64")
    df["is_berserk_int"] = df["is_berserk"].astype("int64")
    df["is_black"] = df["player_color"].eq("black").astype("int64")
    df["is_defending"] = (df["eval_before_cp_self"].astype("float64") <= -BOARD_POSTURE_CP).astype("int64")
    df["flag_time_negative_int"] = df["flag_time_negative"].astype("int64")
    df["flag_zero_prev_clock_int"] = df["flag_zero_prev_clock"].astype("int64")
    df["flag_opp_prev_time_missing_int"] = df["flag_opp_prev_time_missing"].astype("int64")

    # Clean time control label for stratified diagnostics & SHAP panic cutoffs
    df["time_control"] = (
        (df["initial_time_sec"].astype("int64") // 60).astype(str)
        + "+"
        + df["increment_sec"].astype("int64").astype(str)
    )

    # Strictly causal per-game rhythm features (ZERO leakage from current move t)
    grp = df.groupby(["game_id", "focal_player_id"], sort=False)

    # Cumulative time spent BEFORE the current move
    df["cum_time_spent_sec"] = (
        grp["time_spent_sec"].cumsum().astype("float64") - df["time_spent_sec"].astype("float64")
    )
    # Prior blunders strictly BEFORE the current move
    df["prior_blunders_in_game"] = (
        grp["is_blunder"].cumsum().astype("int64") - df["is_blunder"].astype("int64")
    )

    # Lagged own thinking duration and burn rate (lag 1, 2, 3)
    for lag in (1, 2, 3):
        df[f"time_spent_lag{lag}"] = grp["time_spent_sec"].shift(lag).astype("float64")
        df[f"burn_rate_lag{lag}"] = grp["burn_rate"].shift(lag).astype("float64")

    # Rolling statistics over strictly prior moves (computed on lag1..lag5)
    t_lag1 = df["time_spent_lag1"]
    t_lag2 = df["time_spent_lag2"]
    t_lag3 = df["time_spent_lag3"]
    t_lag4 = grp["time_spent_sec"].shift(4).astype("float64")
    t_lag5 = grp["time_spent_sec"].shift(5).astype("float64")

    b_lag1 = df["burn_rate_lag1"]
    b_lag2 = df["burn_rate_lag2"]
    b_lag3 = df["burn_rate_lag3"]

    t3 = np.vstack([t_lag1.to_numpy(), t_lag2.to_numpy(), t_lag3.to_numpy()])
    t5 = np.vstack([t3, t_lag4.to_numpy(), t_lag5.to_numpy()])
    b3 = np.vstack([b_lag1.to_numpy(), b_lag2.to_numpy(), b_lag3.to_numpy()])

    def _masked_mean(mat: np.ndarray) -> np.ndarray:
        valid = np.isfinite(mat)
        cnt = valid.sum(axis=0)
        tot = np.where(valid, mat, 0.0).sum(axis=0)
        out = np.full(mat.shape[1], np.nan, dtype="float64")
        np.divide(tot, cnt, out=out, where=cnt > 0)
        return out

    def _masked_std_ddof1(mat: np.ndarray, mean_arr: np.ndarray) -> np.ndarray:
        valid = np.isfinite(mat)
        cnt = valid.sum(axis=0)
        diff = np.where(valid, mat - mean_arr[None, :], 0.0)
        ss = (diff * diff).sum(axis=0)
        out = np.full(mat.shape[1], np.nan, dtype="float64")
        out[cnt == 1] = 0.0
        mask2 = cnt >= 2
        out[mask2] = np.sqrt(ss[mask2] / (cnt[mask2] - 1.0))
        return out

    mean_t3 = _masked_mean(t3)
    df["rolling_mean_time_3"] = mean_t3
    df["rolling_std_time_3"] = _masked_std_ddof1(t3, mean_t3)
    df["rolling_mean_time_5"] = _masked_mean(t5)
    df["rolling_mean_burn_3"] = _masked_mean(b3)

    df["time_trend_lag1_vs_roll3"] = df["time_spent_lag1"] - df["rolling_mean_time_3"]

    return df


def assert_feature_contracts(df: pd.DataFrame) -> None:
    """Programmatically verify all feature contracts contain zero forbidden columns."""
    contracts = [
        ("Set_A_RQ1", SET_A_FEATURES, FORBIDDEN_ALWAYS_POSTMOVE),
        ("Set_B1_RQ2_Rhythm", SET_B1_FEATURES, FORBIDDEN_IN_B1),
        ("Set_B2_RQ2_Full", SET_B2_FEATURES, FORBIDDEN_IN_B2),
    ]
    for name, feats, forbidden in contracts:
        missing = [c for c in feats if c not in df.columns]
        assert not missing, f"{name} missing engineered columns: {missing}"
        leaked = sorted(set(feats) & forbidden)
        assert not leaked, f"LEAKAGE DETECTED in {name}: forbidden columns present: {leaked}"
        assert len(feats) == len(set(feats)), f"Duplicate feature names in {name}"


def get_regression_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return deterministic 5-fold GroupKFold splits strictly grouped by focal_player_id."""
    gkf = GroupKFold(n_splits=n_splits)
    folds = list(gkf.split(df, df["win_prob_loss"].to_numpy(), groups=df["focal_player_id"].to_numpy()))
    assert_zero_fold_leakage(df, folds, label="RQ1 GroupKFold")
    return folds


def get_classification_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_seed: int = 2010,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return deterministic 5-fold StratifiedGroupKFold splits strictly grouped by focal_player_id."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    folds = list(sgkf.split(df, df["is_blunder"].to_numpy(), groups=df["focal_player_id"].to_numpy()))
    assert_zero_fold_leakage(df, folds, label="RQ2 StratifiedGroupKFold")
    return folds


def assert_zero_fold_leakage(
    df: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
    label: str = "CV",
) -> None:
    """Assert 0 overlap of focal_player_id, game_id, and session_id across train/val folds."""
    players = df["focal_player_id"].to_numpy()
    games = df["game_id"].to_numpy()
    sessions = df["session_id"].to_numpy()
    seen_val = np.zeros(len(df), dtype="int64")

    for fold_idx, (tr, va) in enumerate(folds):
        assert len(set(players[tr]) & set(players[va])) == 0, f"{label} fold {fold_idx}: player overlap!"
        assert len(set(games[tr]) & set(games[va])) == 0, f"{label} fold {fold_idx}: game overlap!"
        assert len(set(sessions[tr]) & set(sessions[va])) == 0, f"{label} fold {fold_idx}: session overlap!"
        seen_val[va] += 1

    assert np.all(seen_val == 1), f"{label}: validation indices do not partition dataset exactly once!"


def build_linear_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Build inside-fold preprocessor for Ridge / Logistic Regression (median impute + scale + OHE)."""
    num_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
    )


def build_tree_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Build inside-fold preprocessor for XGBoost / LightGBM (preserve native NaNs + OHE cats)."""
    cat_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def export_feature_schema(df: pd.DataFrame, out_csv: Path = DEFAULT_SCHEMA_CSV) -> pd.DataFrame:
    """Export ml_feature_schema.csv documenting every Track 4 feature, dtype, and allowed RQ scope."""
    all_feats = list(dict.fromkeys(SET_A_FEATURES + SET_B1_FEATURES + SET_B2_FEATURES))
    set_a, set_b1, set_b2 = set(SET_A_FEATURES), set(SET_B1_FEATURES), set(SET_B2_FEATURES)

    rows = []
    for col in all_feats:
        role = "categorical" if col in CATEGORICAL_COLS else "numeric"
        scopes = []
        if col in set_a:
            scopes.append("RQ1_set_A")
        if col in set_b1:
            scopes.append("RQ2_set_B1_rhythm")
        if col in set_b2:
            scopes.append("RQ2_set_B2_full")
        timing = (
            "current_move_duration"
            if col in {"time_spent_sec", "burn_rate", "flag_time_negative_int"}
            else "strictly_pre_move"
        )
        rows.append(
            {
                "feature": col,
                "role": role,
                "dtype": str(df[col].dtype),
                "timing_boundary": timing,
                "missing_count": int(df[col].isna().sum()),
                "missing_pct": round(float(df[col].isna().mean() * 100.0), 4),
                "in_set_A_rq1": col in set_a,
                "in_set_B1_rq2_rhythm": col in set_b1,
                "in_set_B2_rq2_full": col in set_b2,
                "allowed_rq_scopes": ";".join(scopes),
            }
        )

    schema_df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    schema_df.to_csv(out_csv, index=False)
    return schema_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_SCHEMA_CSV)
    args = parser.parse_args()

    cfg = load_ml_config(args.config)
    df = load_and_engineer_ml_frame(args.input, cfg=cfg)
    assert_feature_contracts(df)

    reg_folds = get_regression_folds(df, n_splits=cfg.n_splits)
    clf_folds = get_classification_folds(df, n_splits=cfg.n_splits, random_seed=cfg.random_seed)
    schema_df = export_feature_schema(df, out_csv=args.out_csv)

    print(
        f"Loaded & engineered: {len(df):,} moves | {df['game_id'].nunique():,} games | "
        f"{df['focal_player_id'].nunique()} players | blunder rate = {df['is_blunder'].mean()*100:.4f}%"
    )
    print(
        f"Feature contracts verified (0 forbidden cols): "
        f"Set A = {len(SET_A_FEATURES)}, Set B1 (Rhythm) = {len(SET_B1_FEATURES)}, "
        f"Set B2 (Full Pre-Move) = {len(SET_B2_FEATURES)}"
    )
    print(f"5-fold GroupKFold (RQ1) & StratifiedGroupKFold (RQ2) passed 0-overlap assertions:")
    for i, (_, va) in enumerate(clf_folds):
        p_va = df.iloc[va]["focal_player_id"].nunique()
        b_rate = df.iloc[va]["is_blunder"].mean() * 100.0
        print(f"  Fold {i + 1}: val_moves={len(va):7,d} | val_players={p_va:2d} | blunder_rate={b_rate:.3f}%")
    print(f"Saved: {args.out_csv} ({len(schema_df)} features)")


if __name__ == "__main__":
    main()
