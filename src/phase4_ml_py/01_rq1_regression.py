#!/usr/bin/env python3
"""
Phase 4 - Task #19 (Python): RQ1 Continuous Move-Error Regression & Benchmark.

Benchmarks 4 models predicting continuous win_prob_loss (Delta WP in [0, 1]) on
Feature Contract Set A (26 features) using strict 5-fold player-grouped GroupKFold
(0 player/game/session overlap; inner player-grouped split for early stopping and
Ridge alpha selection so outer validation folds remain 100% unseen):
  1. DummyRegressor (mean baseline)
  2. Ridge Regression (inside-fold median impute + StandardScaler + OneHotEncoder)
  3. LightGBM Regressor (tuned GBDT, inner player-grouped early stopping)
  4. XGBoost Regressor (tree_method="hist", inner player-grouped early stopping)

Outputs:
  - reports/tables/rq1_regression_cv_metrics.csv
  - reports/figures/fig_rq1_model_comparison.png
  - reports/figures/fig_rq1_time_complexity_surface.png
  - outputs/models/xgb_rq1_reg.joblib

Run from repo root:
    python -m src.phase4_ml_py.01_rq1_regression
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBRegressor

from src.phase4_ml_py.cv_utils import (
    CATEGORICAL_COLS,
    DEFAULT_CONFIG,
    DEFAULT_INPUT,
    PROJECT_ROOT,
    SET_A_FEATURES,
    SET_A_NUMERIC,
    assert_feature_contracts,
    build_linear_preprocessor,
    build_tree_preprocessor,
    get_regression_folds,
    load_and_engineer_ml_frame,
    load_ml_config,
)

OUT_METRICS_CSV = PROJECT_ROOT / "reports" / "tables" / "rq1_regression_cv_metrics.csv"
OUT_FIG_COMP = PROJECT_ROOT / "reports" / "figures" / "fig_rq1_model_comparison.png"
OUT_FIG_SURF = PROJECT_ROOT / "reports" / "figures" / "fig_rq1_time_complexity_surface.png"
OUT_MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "xgb_rq1_reg.joblib"

RATING_TIERS = ["1300-1599", "1600-1899", "1900-2199", "2200+"]
PERF_TYPES = ["blitz", "rapid"]
TAIL_CUTOFF = 0.10


def compute_reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, R2, and High-Error Tail MAE (Delta WP >= 0.10)."""
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    tail_mask = y_true >= TAIL_CUTOFF
    tail_mae = float(mean_absolute_error(y_true[tail_mask], y_pred[tail_mask])) if np.any(tail_mask) else np.nan
    return {
        "n_moves": int(len(y_true)),
        "n_tail_ge_010": int(np.sum(tail_mask)),
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "tail_mae_ge_010": tail_mae,
    }


def make_inner_player_split(
    groups_tr: np.ndarray,
    seed: int,
    test_size: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Split an outer training fold into inner fit/early-stop subsets grouped by player."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    fit_rel, es_rel = next(gss.split(np.zeros(len(groups_tr)), groups=groups_tr))
    assert len(set(groups_tr[fit_rel]) & set(groups_tr[es_rel])) == 0
    return fit_rel, es_rel


def run_cv_benchmarks(
    df: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, list[dict[str, float]]], dict[str, list[int]]]:
    """Run strict 5-fold player-grouped CV across Dummy, Ridge, LightGBM, and XGBoost."""
    X_all = df[SET_A_FEATURES].copy()
    y_all = df["win_prob_loss"].to_numpy("float64")
    players_all = df["focal_player_id"].to_numpy()

    model_names = ["Dummy_Mean", "Ridge", "LightGBM", "XGBoost"]
    oof_preds = {m: np.zeros(len(df), dtype="float64") for m in model_names}
    fold_metrics = {m: [] for m in model_names}
    best_iters = {"LightGBM": [], "XGBoost": [], "Ridge_alpha": []}

    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        X_tr_raw, y_tr = X_all.iloc[tr_idx], y_all[tr_idx]
        X_va_raw, y_va = X_all.iloc[va_idx], y_all[va_idx]
        players_tr = players_all[tr_idx]

        fit_rel, es_rel = make_inner_player_split(players_tr, seed=seed + 100 + fold_idx)
        X_fit_raw, y_fit = X_tr_raw.iloc[fit_rel], y_tr[fit_rel]
        X_es_raw, y_es = X_tr_raw.iloc[es_rel], y_tr[es_rel]

        # 1. DummyRegressor (mean)
        dummy = DummyRegressor(strategy="mean")
        dummy.fit(X_tr_raw, y_tr)
        pred_dummy = np.clip(dummy.predict(X_va_raw), 0.0, 1.0)
        oof_preds["Dummy_Mean"][va_idx] = pred_dummy
        fold_metrics["Dummy_Mean"].append(compute_reg_metrics(y_va, pred_dummy))

        # 2. Ridge Regression (inside-fold scaling + player-grouped alpha selection)
        lin_prep_inner = build_linear_preprocessor(SET_A_NUMERIC, CATEGORICAL_COLS)
        X_fit_lin = lin_prep_inner.fit_transform(X_fit_raw)
        X_es_lin = lin_prep_inner.transform(X_es_raw)
        best_alpha, best_es_rmse = 100.0, np.inf
        for alpha in (1.0, 10.0, 100.0, 1000.0):
            cand = Ridge(alpha=alpha, random_state=seed)
            cand.fit(X_fit_lin, y_fit)
            es_pred = np.clip(cand.predict(X_es_lin), 0.0, 1.0)
            es_rmse = float(root_mean_squared_error(y_es, es_pred))
            if es_rmse < best_es_rmse:
                best_es_rmse = es_rmse
                best_alpha = alpha
        best_iters["Ridge_alpha"].append(int(best_alpha))

        lin_prep = build_linear_preprocessor(SET_A_NUMERIC, CATEGORICAL_COLS)
        X_tr_lin = lin_prep.fit_transform(X_tr_raw)
        X_va_lin = lin_prep.transform(X_va_raw)
        ridge = Ridge(alpha=best_alpha, random_state=seed)
        ridge.fit(X_tr_lin, y_tr)
        pred_ridge = np.clip(ridge.predict(X_va_lin), 0.0, 1.0)
        oof_preds["Ridge"][va_idx] = pred_ridge
        fold_metrics["Ridge"].append(compute_reg_metrics(y_va, pred_ridge))

        # Shared tree preprocessor fit ONLY on inner fit split for early stopping
        tree_prep_inner = build_tree_preprocessor(SET_A_NUMERIC, CATEGORICAL_COLS)
        X_fit_tree = tree_prep_inner.fit_transform(X_fit_raw).astype("float32")
        X_es_tree = tree_prep_inner.transform(X_es_raw).astype("float32")
        X_va_tree_inner = tree_prep_inner.transform(X_va_raw).astype("float32")

        # 3. LightGBM Regressor
        lgbm = lgb.LGBMRegressor(
            n_estimators=1500,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=80,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=2.0,
            random_state=seed + fold_idx,
            n_jobs=-1,
            verbosity=-1,
        )
        lgbm.fit(
            X_fit_tree,
            y_fit,
            eval_set=[(X_es_tree, y_es)],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        lgb_best = max(int(lgbm.best_iteration_ or 200), 50)
        best_iters["LightGBM"].append(lgb_best)
        pred_lgb = np.clip(lgbm.predict(X_va_tree_inner), 0.0, 1.0)
        oof_preds["LightGBM"][va_idx] = pred_lgb
        fold_metrics["LightGBM"].append(compute_reg_metrics(y_va, pred_lgb))

        # 4. XGBoost Regressor
        xgb_reg = XGBRegressor(
            tree_method="hist",
            n_estimators=1500,
            learning_rate=0.05,
            max_depth=6,
            min_child_weight=80,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=2.0,
            early_stopping_rounds=40,
            eval_metric="rmse",
            random_state=seed + fold_idx,
            n_jobs=-1,
        )
        xgb_reg.fit(
            X_fit_tree,
            y_fit,
            eval_set=[(X_es_tree, y_es)],
            verbose=False,
        )
        xgb_best = max(int((xgb_reg.best_iteration or 200) + 1), 50)
        best_iters["XGBoost"].append(xgb_best)
        pred_xgb = np.clip(xgb_reg.predict(X_va_tree_inner), 0.0, 1.0)
        oof_preds["XGBoost"][va_idx] = pred_xgb
        fold_metrics["XGBoost"].append(compute_reg_metrics(y_va, pred_xgb))

        print(
            f"Fold {fold_idx + 1}/5 | "
            f"Dummy RMSE={fold_metrics['Dummy_Mean'][-1]['rmse']:.5f} | "
            f"Ridge(a={int(best_alpha)}) RMSE={fold_metrics['Ridge'][-1]['rmse']:.5f} | "
            f"LGBM(t={lgb_best}) RMSE={fold_metrics['LightGBM'][-1]['rmse']:.5f} | "
            f"XGB(t={xgb_best}) RMSE={fold_metrics['XGBoost'][-1]['rmse']:.5f}"
        )

    return oof_preds, fold_metrics, best_iters


def build_metrics_table(
    df: pd.DataFrame,
    oof_preds: dict[str, np.ndarray],
    fold_metrics: dict[str, list[dict[str, float]]],
    best_iters: dict[str, list[int]],
) -> pd.DataFrame:
    """Assemble overall 5-fold CV and subgroup (rating_tier, perf_type) metrics table."""
    y_true = df["win_prob_loss"].to_numpy("float64")
    dummy_overall_rmse = compute_reg_metrics(y_true, oof_preds["Dummy_Mean"])["rmse"]

    rows = []
    for model, pred in oof_preds.items():
        # Overall OOF + fold mean/SD
        overall = compute_reg_metrics(y_true, pred)
        fms = fold_metrics[model]
        rmse_folds = [m["rmse"] for m in fms]
        mae_folds = [m["mae"] for m in fms]
        r2_folds = [m["r2"] for m in fms]
        tail_folds = [m["tail_mae_ge_010"] for m in fms]
        best_n = (
            int(np.median(best_iters[model]))
            if model in best_iters
            else np.nan
        )
        rows.append(
            {
                "scope": "overall",
                "subgroup": "all_moves",
                "model": model,
                "n_moves": overall["n_moves"],
                "n_tail_ge_010": overall["n_tail_ge_010"],
                "oof_rmse": round(overall["rmse"], 6),
                "fold_rmse_mean": round(float(np.mean(rmse_folds)), 6),
                "fold_rmse_sd": round(float(np.std(rmse_folds, ddof=1)), 6),
                "oof_mae": round(overall["mae"], 6),
                "fold_mae_mean": round(float(np.mean(mae_folds)), 6),
                "fold_mae_sd": round(float(np.std(mae_folds, ddof=1)), 6),
                "oof_r2": round(overall["r2"], 6),
                "fold_r2_mean": round(float(np.mean(r2_folds)), 6),
                "fold_r2_sd": round(float(np.std(r2_folds, ddof=1)), 6),
                "oof_tail_mae_ge_010": round(overall["tail_mae_ge_010"], 6),
                "fold_tail_mae_sd": round(float(np.std(tail_folds, ddof=1)), 6),
                "rmse_gain_vs_dummy_pct": round((1.0 - overall["rmse"] / dummy_overall_rmse) * 100.0, 3),
                "median_best_trees": best_n,
            }
        )

        # Rating tier subgroups
        for tier in RATING_TIERS:
            mask = df["rating_tier"].eq(tier).to_numpy()
            sm = compute_reg_metrics(y_true[mask], pred[mask])
            d_rmse = compute_reg_metrics(y_true[mask], oof_preds["Dummy_Mean"][mask])["rmse"]
            rows.append(
                {
                    "scope": "rating_tier",
                    "subgroup": tier,
                    "model": model,
                    "n_moves": sm["n_moves"],
                    "n_tail_ge_010": sm["n_tail_ge_010"],
                    "oof_rmse": round(sm["rmse"], 6),
                    "fold_rmse_mean": np.nan,
                    "fold_rmse_sd": np.nan,
                    "oof_mae": round(sm["mae"], 6),
                    "fold_mae_mean": np.nan,
                    "fold_mae_sd": np.nan,
                    "oof_r2": round(sm["r2"], 6),
                    "fold_r2_mean": np.nan,
                    "fold_r2_sd": np.nan,
                    "oof_tail_mae_ge_010": round(sm["tail_mae_ge_010"], 6),
                    "fold_tail_mae_sd": np.nan,
                    "rmse_gain_vs_dummy_pct": round((1.0 - sm["rmse"] / d_rmse) * 100.0, 3),
                    "median_best_trees": best_n,
                }
            )

        # Perf type subgroups
        for pt in PERF_TYPES:
            mask = df["perf_type"].eq(pt).to_numpy()
            sm = compute_reg_metrics(y_true[mask], pred[mask])
            d_rmse = compute_reg_metrics(y_true[mask], oof_preds["Dummy_Mean"][mask])["rmse"]
            rows.append(
                {
                    "scope": "perf_type",
                    "subgroup": pt,
                    "model": model,
                    "n_moves": sm["n_moves"],
                    "n_tail_ge_010": sm["n_tail_ge_010"],
                    "oof_rmse": round(sm["rmse"], 6),
                    "fold_rmse_mean": np.nan,
                    "fold_rmse_sd": np.nan,
                    "oof_mae": round(sm["mae"], 6),
                    "fold_mae_mean": np.nan,
                    "fold_mae_sd": np.nan,
                    "oof_r2": round(sm["r2"], 6),
                    "fold_r2_mean": np.nan,
                    "fold_r2_sd": np.nan,
                    "oof_tail_mae_ge_010": round(sm["tail_mae_ge_010"], 6),
                    "fold_tail_mae_sd": np.nan,
                    "rmse_gain_vs_dummy_pct": round((1.0 - sm["rmse"] / d_rmse) * 100.0, 3),
                    "median_best_trees": best_n,
                }
            )

        # Rating tier x perf type (used in subgroup comparison figure)
        for tier in RATING_TIERS:
            for pt in PERF_TYPES:
                mask = (df["rating_tier"].eq(tier) & df["perf_type"].eq(pt)).to_numpy()
                sm = compute_reg_metrics(y_true[mask], pred[mask])
                d_rmse = compute_reg_metrics(y_true[mask], oof_preds["Dummy_Mean"][mask])["rmse"]
                rows.append(
                    {
                        "scope": "rating_tier_x_perf_type",
                        "subgroup": f"{tier}_{pt}",
                        "model": model,
                        "n_moves": sm["n_moves"],
                        "n_tail_ge_010": sm["n_tail_ge_010"],
                        "oof_rmse": round(sm["rmse"], 6),
                        "fold_rmse_mean": np.nan,
                        "fold_rmse_sd": np.nan,
                        "oof_mae": round(sm["mae"], 6),
                        "fold_mae_mean": np.nan,
                        "fold_mae_sd": np.nan,
                        "oof_r2": round(sm["r2"], 6),
                        "fold_r2_mean": np.nan,
                        "fold_r2_sd": np.nan,
                        "oof_tail_mae_ge_010": round(sm["tail_mae_ge_010"], 6),
                        "fold_tail_mae_sd": np.nan,
                        "rmse_gain_vs_dummy_pct": round((1.0 - sm["rmse"] / d_rmse) * 100.0, 3),
                        "median_best_trees": best_n,
                    }
                )

    return pd.DataFrame(rows)


def fit_final_xgb_bundle(
    df: pd.DataFrame,
    n_estimators: int,
    seed: int,
    overall_cv_row: dict,
) -> dict:
    """Refit final XGBRegressor on full dataset with median fold tree count."""
    X_raw = df[SET_A_FEATURES].copy()
    y = df["win_prob_loss"].to_numpy("float64")

    preprocessor = build_tree_preprocessor(SET_A_NUMERIC, CATEGORICAL_COLS)
    X_proc = preprocessor.fit_transform(X_raw).astype("float32")
    feature_names = list(preprocessor.get_feature_names_out())

    model = XGBRegressor(
        tree_method="hist",
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=80,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=2.0,
        eval_metric="rmse",
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(X_proc, y, verbose=False)

    return {
        "task": "RQ1_Regression_SetA",
        "target": "win_prob_loss",
        "model": model,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "raw_features": list(SET_A_FEATURES),
        "numeric_cols": list(SET_A_NUMERIC),
        "categorical_cols": list(CATEGORICAL_COLS),
        "n_estimators": n_estimators,
        "seed": seed,
        "cv_summary": overall_cv_row,
    }


def plot_model_comparison(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Render 2-panel RQ1 model comparison & Elo/perf_type subgroup figure."""
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#444444", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.6), dpi=300)

    # Panel A: Overall RMSE & Tail MAE across the 4 models
    ax = axes[0]
    ov = metrics_df[metrics_df["scope"] == "overall"].set_index("model")
    models = ["Dummy_Mean", "Ridge", "LightGBM", "XGBoost"]
    labels = ["Dummy\n(Mean)", "Ridge\n(Linear)", "LightGBM\n(GBDT)", "XGBoost\n(GBDT)"]
    x = np.arange(len(models))
    w = 0.36

    rmses = [ov.loc[m, "oof_rmse"] for m in models]
    rmse_sds = [ov.loc[m, "fold_rmse_sd"] for m in models]
    tails = [ov.loc[m, "oof_tail_mae_ge_010"] for m in models]
    tail_sds = [ov.loc[m, "fold_tail_mae_sd"] for m in models]
    r2s = [ov.loc[m, "oof_r2"] for m in models]

    b1 = ax.bar(
        x - w / 2,
        rmses,
        width=w,
        yerr=rmse_sds,
        capsize=4,
        color="#2B5C8F",
        edgecolor="white",
        label="Overall OOF RMSE (±1 fold SD)",
    )
    b2 = ax.bar(
        x + w / 2,
        tails,
        width=w,
        yerr=tail_sds,
        capsize=4,
        color="#D95F02",
        edgecolor="white",
        label="High-Error Tail MAE (ΔWP ≥ 0.10)",
    )

    for rect, val in zip(b1, rmses):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.008,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1B3B5C",
        )
    for rect, val in zip(b2, tails):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.008,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#9E4200",
        )

    for xi, r2v in zip(x, r2s):
        r2_disp = 0.0 if abs(r2v) < 0.0005 else r2v
        ax.text(
            xi,
            0.012,
            f"R² = {r2_disp:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F5F7FA", edgecolor="#CCCCCC", alpha=0.92),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Error in Win-Probability Loss (ΔWP)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(tails) * 1.18)
    ax.set_title("A. 5-Fold Player-Grouped CV Error (Set A, N = 418,631)", fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, fontsize=8.8)

    # Panel B: Subgroup RMSE across Rating Tiers x Blitz/Rapid (XGBoost vs Ridge vs Dummy)
    ax2 = axes[1]
    sub = metrics_df[metrics_df["scope"] == "rating_tier_x_perf_type"]
    xt = np.arange(len(RATING_TIERS))

    style_map = [
        ("XGBoost", "blitz", "#1B9E77", "-", "o", "XGBoost — Blitz"),
        ("XGBoost", "rapid", "#0B5D46", "--", "s", "XGBoost — Rapid"),
        ("Ridge", "blitz", "#7570B3", "-", "^", "Ridge — Blitz"),
        ("Ridge", "rapid", "#4A4485", "--", "v", "Ridge — Rapid"),
        ("Dummy_Mean", "blitz", "#888888", ":", "x", "Dummy — Blitz"),
    ]
    for model, pt, color, ls, marker, label in style_map:
        vals = [
            float(
                sub[(sub["model"] == model) & (sub["subgroup"] == f"{tier}_{pt}")]["oof_rmse"].iloc[0]
            )
            for tier in RATING_TIERS
        ]
        ax2.plot(xt, vals, color=color, linestyle=ls, marker=marker, linewidth=2.1, markersize=6.5, label=label)

    ax2.set_xticks(xt)
    ax2.set_xticklabels(RATING_TIERS, fontsize=9.8)
    ax2.set_xlabel("Player Elo Rating Tier", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Out-of-Fold RMSE (ΔWP)", fontsize=10.5, fontweight="bold")
    ax2.set_title("B. Subgroup RMSE Across Skill Tiers & Time Controls", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5, ncol=1)

    fig.suptitle(
        "RQ1 Continuous Move-Error Regression: Model & Subgroup Performance",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_time_complexity_surface(
    df: pd.DataFrame,
    bundle: dict,
    out_path: Path,
    seed: int = 2010,
) -> None:
    """Render 2-panel Monte-Carlo 2D PDP surfaces for Clock x Complexity and Clock x Think Time."""
    # Stratified deterministic sample of 3,500 moves across perf_type x rating_tier
    rng = np.random.default_rng(seed)
    strata = df["perf_type"].astype(str) + "_" + df["rating_tier"].astype(str)
    sample_idx = []
    n_target = 3500
    for _, grp_idx in df.groupby(strata, sort=True).groups.items():
        k = max(50, int(round(n_target * len(grp_idx) / len(df))))
        idx_arr = np.asarray(grp_idx)
        chosen = rng.choice(idx_arr, size=min(k, len(idx_arr)), replace=False)
        sample_idx.append(chosen)
    base_df = df.iloc[np.concatenate(sample_idx)][SET_A_FEATURES].reset_index(drop=True)

    preprocessor = bundle["preprocessor"]
    model = bundle["model"]

    # Dense grid under 60s + wider spacing up to 300s
    clock_grid = np.concatenate([np.linspace(2, 60, 20), np.linspace(70, 300, 12)])
    legal_grid = np.linspace(5, 55, 22)
    spend_grid = np.linspace(0.5, 25.0, 22)

    # Surface A: clock_prev_sec x legal_moves_count
    Z_complex = np.zeros((len(legal_grid), len(clock_grid)), dtype="float64")
    init_t = base_df["initial_time_sec"].to_numpy("float64")
    orig_spend = base_df["time_spent_sec"].to_numpy("float64")
    inc_eff = base_df["increment_eff_sec"].to_numpy("float64")

    for j, c_val in enumerate(clock_grid):
        tmp = base_df.copy()
        tmp["clock_prev_sec"] = c_val
        tmp["clock_frac_before"] = np.minimum(1.5, c_val / init_t)
        eff_spend = np.minimum(orig_spend, c_val + inc_eff)
        tmp["time_spent_sec"] = eff_spend
        tmp["burn_rate"] = np.clip(eff_spend / max(c_val, 0.5), 0.0, 1.0)
        for i, lm_val in enumerate(legal_grid):
            tmp["legal_moves_count"] = lm_val
            X_p = preprocessor.transform(tmp).astype("float32")
            Z_complex[i, j] = float(np.mean(np.clip(model.predict(X_p), 0.0, 1.0)))

    # Surface B: clock_prev_sec x time_spent_sec (mask physically impossible time_spent > clock + 3s)
    Z_spend = np.full((len(spend_grid), len(clock_grid)), np.nan, dtype="float64")
    for j, c_val in enumerate(clock_grid):
        tmp = base_df.copy()
        tmp["clock_prev_sec"] = c_val
        tmp["clock_frac_before"] = np.minimum(1.5, c_val / init_t)
        for i, s_val in enumerate(spend_grid):
            if s_val > c_val + 3.0:
                continue
            tmp["time_spent_sec"] = s_val
            tmp["burn_rate"] = np.clip(s_val / max(c_val, 0.5), 0.0, 1.0)
            X_p = preprocessor.transform(tmp).astype("float32")
            Z_spend[i, j] = float(np.mean(np.clip(model.predict(X_p), 0.0, 1.0)))

    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.7), dpi=300)

    # Panel A
    ax = axes[0]
    C1, L1 = np.meshgrid(clock_grid, legal_grid)
    cf1 = ax.contourf(C1, L1, Z_complex, levels=18, cmap="magma_r")
    c_levels1 = [0.030, 0.040, 0.050, 0.060, 0.075, 0.095]
    cs1 = ax.contour(C1, L1, Z_complex, levels=c_levels1, colors="white", linewidths=0.8, alpha=0.88)
    ax.clabel(cs1, inline=True, fontsize=7.8, fmt="%.3f")
    ax.axvline(30.0, color="#00E5FF", linestyle="--", linewidth=1.8, label="Zeitnot (30s)")
    cb1 = fig.colorbar(cf1, ax=ax, pad=0.02)
    cb1.set_label("Predicted Mean ΔWP (Error)", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Remaining Clock Before Move (seconds)", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("Position Complexity (Legal Moves Count)", fontsize=10.2, fontweight="bold")
    ax.set_title("A. Time Pressure × Tactical Complexity Surface", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlim(2, 300)
    ax.legend(loc="upper right", frameon=True, facecolor="black", edgecolor="white", labelcolor="white", fontsize=8.8)

    # Panel B
    ax2 = axes[1]
    ax2.set_facecolor("#E6E8EC")
    C2, S2 = np.meshgrid(clock_grid, spend_grid)
    Z_masked = np.ma.masked_invalid(Z_spend)
    cf2 = ax2.contourf(C2, S2, Z_masked, levels=18, cmap="magma_r")
    c_levels2 = [0.030, 0.040, 0.050, 0.060, 0.070, 0.080, 0.090]
    cs2 = ax2.contour(C2, S2, Z_masked, levels=c_levels2, colors="white", linewidths=0.8, alpha=0.88)
    ax2.clabel(cs2, inline=True, fontsize=7.8, fmt="%.3f")
    ax2.axvline(30.0, color="#00E5FF", linestyle="--", linewidth=1.8, label="Zeitnot (30s)")
    ax2.annotate(
        "Infeasible\n(Think > Clock)",
        xy=(11.0, 21.5),
        xytext=(58.0, 22.8),
        fontsize=8.0,
        fontweight="bold",
        color="#222222",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F6F8", edgecolor="#888888", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#F4F6F8", linewidth=1.5, connectionstyle="arc3,rad=0.1"),
    )
    cb2 = fig.colorbar(cf2, ax=ax2, pad=0.02)
    cb2.set_label("Predicted Mean ΔWP (Error)", fontsize=9.5, fontweight="bold")
    ax2.set_xlabel("Remaining Clock Before Move (seconds)", fontsize=10.2, fontweight="bold")
    ax2.set_ylabel("Thinking Time Spent on Move (seconds)", fontsize=10.2, fontweight="bold")
    ax2.set_title("B. Time Pressure × Deliberation Duration Surface", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xlim(2, 300)
    ax2.set_ylim(0.5, 25.0)
    ax2.legend(loc="upper right", frameon=True, facecolor="black", edgecolor="white", labelcolor="white", fontsize=8.8)

    fig.suptitle(
        "RQ1 XGBoost 2D Partial Dependence: Non-Linear Error Breakdown Under Time Pressure",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    cfg = load_ml_config(args.config)
    df = load_and_engineer_ml_frame(args.input, cfg=cfg)
    assert_feature_contracts(df)
    folds = get_regression_folds(df, n_splits=cfg.n_splits)

    print(f"=== Task #19: RQ1 Continuous Regression Benchmark (N={len(df):,}, 5-fold GroupKFold) ===")
    oof_preds, fold_metrics, best_iters = run_cv_benchmarks(df, folds, seed=cfg.random_seed)
    metrics_df = build_metrics_table(df, oof_preds, fold_metrics, best_iters)

    OUT_METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(OUT_METRICS_CSV, index=False)
    print(f"Saved metrics table: {OUT_METRICS_CSV}")

    ov = metrics_df[metrics_df["scope"] == "overall"]
    print("\nOverall 5-Fold OOF Summary:")
    print(
        ov[["model", "oof_rmse", "fold_rmse_sd", "oof_mae", "oof_r2", "oof_tail_mae_ge_010", "rmse_gain_vs_dummy_pct"]]
        .to_string(index=False)
    )

    xgb_n_trees = max(int(np.median(best_iters["XGBoost"])), 100)
    xgb_ov_row = ov[ov["model"] == "XGBoost"].iloc[0].to_dict()
    print(f"\nRefitting final XGBRegressor on full dataset (n_estimators={xgb_n_trees})...")
    bundle = fit_final_xgb_bundle(df, n_estimators=xgb_n_trees, seed=cfg.random_seed, overall_cv_row=xgb_ov_row)
    OUT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, OUT_MODEL_PATH, compress=3)
    print(f"Saved model bundle: {OUT_MODEL_PATH} ({OUT_MODEL_PATH.stat().st_size / 1e6:.2f} MB)")

    plot_model_comparison(metrics_df, OUT_FIG_COMP)
    print(f"Saved figure: {OUT_FIG_COMP}")

    plot_time_complexity_surface(df, bundle, OUT_FIG_SURF, seed=cfg.random_seed)
    print(f"Saved figure: {OUT_FIG_SURF}")


if __name__ == "__main__":
    main()
