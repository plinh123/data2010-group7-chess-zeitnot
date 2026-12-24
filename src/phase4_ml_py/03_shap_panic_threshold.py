#!/usr/bin/env python3
"""
Phase 4 - Task #21 (Python): Exact TreeSHAP Explainability & Critical Panic Clock Thresholds.

Loads the trained XGBoost production bundles from Tasks #19 and #20:
  - outputs/models/xgb_rq1_reg.joblib        (RQ1 continuous win_prob_loss, Set A)
  - outputs/models/xgb_rq2_rhythm.joblib     (RQ2 blunder early-warning, Set B1 Rhythm-Only)
  - outputs/models/xgb_rq2_full.joblib       (RQ2 blunder early-warning, Set B2 Full Pre-Move)

Computes exact Lundberg et al. (2020) TreeSHAP attributions via XGBoost's native C++
`pred_contribs=True` (and exact TreeSHAP pairwise interactions via `pred_interactions=True`)
on a deterministic stratified sample of 30,000 moves (stratified by perf_type x rating_tier,
seed=2010), verifies exact TreeSHAP additivity, ranks global feature importance, and discovers
empirical Critical Panic Clock Thresholds using:
  1. 1-knot piecewise-linear changepoint regression (with 200-resample bootstrap 95% CI)
  2. Smoothed SHAP zero-crossing threshold (where clock pressure shifts from protective to harmful)
stratified across Overall, Time Controls (3+0, 5+0, 10+0, 3+2, No Increment, With Increment),
and Elo Rating Tiers (1300-1599, 1600-1899, 1900-2199, 2200+).

Outputs:
  - reports/tables/shap_global_importance.csv
  - reports/tables/panic_clock_thresholds.csv
  - reports/figures/fig_shap_summary_rq1_rq2.png
  - reports/figures/fig_shap_panic_clock_curve.png
  - reports/figures/fig_shap_interaction_clock_complexity.png

Run from repo root:
    python -m src.phase4_ml_py.03_shap_panic_threshold
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr

from src.phase4_ml_py.cv_utils import (
    DEFAULT_CONFIG,
    DEFAULT_INPUT,
    PROJECT_ROOT,
    SET_B1_FEATURES,
    assert_feature_contracts,
    load_and_engineer_ml_frame,
    load_ml_config,
)

MODEL_RQ1 = PROJECT_ROOT / "outputs" / "models" / "xgb_rq1_reg.joblib"
MODEL_RQ2_B1 = PROJECT_ROOT / "outputs" / "models" / "xgb_rq2_rhythm.joblib"
MODEL_RQ2_B2 = PROJECT_ROOT / "outputs" / "models" / "xgb_rq2_full.joblib"

OUT_GLOBAL_CSV = PROJECT_ROOT / "reports" / "tables" / "shap_global_importance.csv"
OUT_PANIC_CSV = PROJECT_ROOT / "reports" / "tables" / "panic_clock_thresholds.csv"
OUT_FIG_SUM = PROJECT_ROOT / "reports" / "figures" / "fig_shap_summary_rq1_rq2.png"
OUT_FIG_PANIC = PROJECT_ROOT / "reports" / "figures" / "fig_shap_panic_clock_curve.png"
OUT_FIG_INTER = PROJECT_ROOT / "reports" / "figures" / "fig_shap_interaction_clock_complexity.png"

PRETTY_NAMES = {
    "clock_prev_sec": "Remaining Clock (s)",
    "clock_frac_before": "Clock Fraction Left",
    "time_spent_sec": "Move Think Time (s)",
    "burn_rate": "Move Burn Rate",
    "legal_moves_count": "Legal Moves (Complexity)",
    "eval_before_cp": "Pre-Move Eval (cp)",
    "wp_before": "Pre-Move Win Prob",
    "ply": "Game Ply",
    "move_number": "Move Number",
    "cum_time_spent_sec": "Cumulative Time Used (s)",
    "clock_diff_vs_opp": "Clock Diff vs Opponent (s)",
    "opp_prev_time_spent_sec": "Opp Prior Think Time (s)",
    "player_rating": "Player Elo Rating",
    "rating_diff": "Elo Diff vs Opponent",
    "initial_time_sec": "Initial Clock (s)",
    "increment_eff_sec": "Effective Increment (s)",
    "has_increment": "Has Increment",
    "is_berserk_int": "Berserk Flag",
    "is_black": "Playing Black",
    "is_defending": "Defending (≤ −100 cp)",
    "consecutive_game_count": "Session Game #",
    "prior_loss_streak": "Prior Loss Streak",
    "prior_blunders_in_game": "Prior Blunders in Game",
    "time_spent_lag1": "Think Time (Lag 1)",
    "time_spent_lag2": "Think Time (Lag 2)",
    "time_spent_lag3": "Think Time (Lag 3)",
    "burn_rate_lag1": "Burn Rate (Lag 1)",
    "burn_rate_lag2": "Burn Rate (Lag 2)",
    "burn_rate_lag3": "Burn Rate (Lag 3)",
    "rolling_mean_time_3": "Rolling Mean Time (3)",
    "rolling_std_time_3": "Rolling Time SD (3)",
    "rolling_mean_time_5": "Rolling Mean Time (5)",
    "rolling_mean_burn_3": "Rolling Mean Burn (3)",
    "time_trend_lag1_vs_roll3": "Think Time Spike (Lag1−Roll3)",
    "perf_type_blitz": "Format: Blitz",
    "perf_type_rapid": "Format: Rapid",
}


def pretty_name(feat: str) -> str:
    if feat in PRETTY_NAMES:
        return PRETTY_NAMES[feat]
    if feat.startswith("time_of_day_"):
        return "Time: " + feat.replace("time_of_day_", "").title()
    return feat.replace("_", " ").title()


def stratified_sample(df: pd.DataFrame, n_samples: int, seed: int) -> pd.DataFrame:
    """Draw a deterministic stratified sample across perf_type x rating_tier."""
    rng = np.random.default_rng(seed)
    strata = df["perf_type"].astype(str) + "_" + df["rating_tier"].astype(str)
    chosen_idx = []
    for _, grp_idx in df.groupby(strata, sort=True).groups.items():
        k = max(50, int(round(n_samples * len(grp_idx) / len(df))))
        arr = np.asarray(grp_idx)
        sel = rng.choice(arr, size=min(k, len(arr)), replace=False)
        chosen_idx.append(sel)
    idx = np.sort(np.concatenate(chosen_idx))
    return df.iloc[idx].reset_index(drop=True)


def compute_exact_treeshap(bundle: dict, df_sample: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Compute exact TreeSHAP attributions via XGBoost native C++ pred_contribs=True."""
    X_raw = df_sample[bundle["raw_features"]]
    X_proc = bundle["preprocessor"].transform(X_raw).astype("float32")
    feature_names = list(bundle["feature_names"])

    booster = bundle["model"].get_booster()
    dmat = xgb.DMatrix(X_proc, feature_names=feature_names)
    contribs = booster.predict(dmat, pred_contribs=True)
    shap_vals = contribs[:, :-1].astype("float64")
    base_vals = contribs[:, -1].astype("float64")

    # Verify exact TreeSHAP additivity against raw margin
    raw_margin = booster.predict(dmat, output_margin=True).astype("float64")
    max_err = float(np.max(np.abs(base_vals + shap_vals.sum(axis=1) - raw_margin)))
    assert max_err < 1e-2, f"TreeSHAP additivity failed for {bundle['task']}: max_err={max_err:.6f}"
    print(
        f"  [{bundle['task']}] Exact TreeSHAP computed: shape={shap_vals.shape}, "
        f"base={base_vals[0]:.5f}, max_additivity_err={max_err:.2e}"
    )
    return shap_vals, base_vals, X_proc, feature_names


def compute_exact_treeshap_interactions(
    bundle: dict,
    df_sub: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute exact TreeSHAP pairwise interactions via pred_interactions=True."""
    X_raw = df_sub[bundle["raw_features"]]
    X_proc = bundle["preprocessor"].transform(X_raw).astype("float32")
    feature_names = list(bundle["feature_names"])

    booster = bundle["model"].get_booster()
    dmat = xgb.DMatrix(X_proc, feature_names=feature_names)
    inter = booster.predict(dmat, pred_interactions=True)
    # inter[:, :-1, :-1] sums across axis 2 to exact shap_vals
    return inter[:, :-1, :-1].astype("float64"), X_proc, feature_names


def build_global_importance_table(
    models_data: list[tuple[str, str, np.ndarray, np.ndarray, list[str]]],
) -> pd.DataFrame:
    """Rank global mean |SHAP| and directional Spearman r across RQ1, RQ2 B1, and RQ2 B2."""
    rows = []
    for model_label, unit, shap_vals, X_proc, feat_names in models_data:
        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        tot_abs = float(np.sum(mean_abs))
        order = np.argsort(-mean_abs)
        for rank, j in enumerate(order, start=1):
            col_x = X_proc[:, j]
            col_s = shap_vals[:, j]
            valid = np.isfinite(col_x) & np.isfinite(col_s)
            if np.sum(valid) >= 20 and np.std(col_x[valid]) > 0 and np.std(col_s[valid]) > 0:
                rho = float(spearmanr(col_x[valid], col_s[valid]).statistic)
            else:
                rho = np.nan
            rows.append(
                {
                    "model": model_label,
                    "shap_unit": unit,
                    "rank": rank,
                    "feature": feat_names[j],
                    "display_name": pretty_name(feat_names[j]),
                    "mean_abs_shap": round(float(mean_abs[j]), 6),
                    "share_pct": round(float(mean_abs[j] / max(tot_abs, 1e-12) * 100.0), 3),
                    "mean_shap": round(float(np.mean(col_s)), 6),
                    "std_shap": round(float(np.std(col_s, ddof=1)), 6),
                    "p95_abs_shap": round(float(np.quantile(np.abs(col_s), 0.95)), 6),
                    "spearman_r_value_vs_shap": round(rho, 4) if np.isfinite(rho) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _fit_one_knot_piecewise(
    x: np.ndarray,
    y: np.ndarray,
    k_grid: np.ndarray,
    w: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Fit 1-knot piecewise linear model:
        y = b0 + b1 * min(x - k, 0) + b2 * max(x - k, 0)
    selecting knot k that minimizes weighted SSE subject to b1 < b2 (steeper penalty below k).
    """
    if w is None:
        w = np.ones_like(x, dtype="float64")
    sw = np.sqrt(w)

    # Null single-line OLS baseline for R2 comparison
    X_lin = np.column_stack([np.ones_like(x), x])
    beta_lin, *_ = np.linalg.lstsq(X_lin * sw[:, None], y * sw, rcond=None)
    yhat_lin = X_lin @ beta_lin
    sse_lin = float(np.sum(w * (y - yhat_lin) ** 2))
    sst = float(np.sum(w * (y - np.average(y, weights=w)) ** 2))

    best = None
    best_sse = np.inf
    # Also keep unconstrained best as fallback if no strictly b1 < b2 knot exists
    best_unconstrained = None
    best_sse_uncon = np.inf

    for k in k_grid:
        x_lo = np.minimum(x - k, 0.0)
        x_hi = np.maximum(x - k, 0.0)
        if np.sum(x < k) < 3 or np.sum(x > k) < 3:
            continue
        X = np.column_stack([np.ones_like(x), x_lo, x_hi])
        beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        yhat = X @ beta
        sse = float(np.sum(w * (y - yhat) ** 2))
        rec = {
            "knot": float(k),
            "intercept_at_knot": float(beta[0]),
            "slope_below_knot": float(beta[1]),
            "slope_above_knot": float(beta[2]),
            "sse": sse,
            "r2_piecewise": float(1.0 - sse / max(sst, 1e-12)),
            "r2_linear": float(1.0 - sse_lin / max(sst, 1e-12)),
            "sse_reduction_vs_linear_pct": float((1.0 - sse / max(sse_lin, 1e-12)) * 100.0),
        }
        if sse < best_sse_uncon:
            best_sse_uncon = sse
            best_unconstrained = rec
        # Expect monotone panic curve: steeper negative slope below knot (b1 < b2 <= 0)
        # Allow tiny positive tolerance on b2 for noise, preventing edge-artifact knots
        if beta[1] < beta[2] and beta[1] < 0 and beta[2] <= 0.0002 and sse < best_sse:
            best_sse = sse
            best = rec

    chosen = best if best is not None else best_unconstrained
    if chosen is None:
        return {
            "knot": np.nan,
            "intercept_at_knot": np.nan,
            "slope_below_knot": np.nan,
            "slope_above_knot": np.nan,
            "r2_piecewise": np.nan,
            "r2_linear": np.nan,
            "sse_reduction_vs_linear_pct": np.nan,
        }
    return chosen


def estimate_panic_threshold_for_stratum(
    clock_sec: np.ndarray,
    clock_frac: np.ndarray,
    shap_clock_total: np.ndarray,
    max_clock_sec: float = 180.0,
    max_knot_sec: float = 90.0,
    seed: int = 2010,
    n_boot: int = 200,
) -> dict[str, float]:
    """
    Discover empirical panic clock threshold via:
      1. Weighted 1-knot piecewise-linear regression on binned SHAP curve
         (plus 200-resample bootstrap 95% CI on raw moves).
      2. Smoothed SHAP zero-crossing threshold (where clock pressure shifts > 0).
      3. Relative clock fraction (0-100%) 1-knot changepoint and zero-crossing.
    """
    mask = np.isfinite(clock_sec) & np.isfinite(shap_clock_total) & (clock_sec >= 0.0) & (clock_sec <= max_clock_sec)
    c = clock_sec[mask]
    cf = clock_frac[mask]
    s = shap_clock_total[mask]
    n = len(c)
    if n < 250:
        return {}

    # Adaptive fine bins (denser under 60s; coarser for 10+0 up to 480s)
    if max_clock_sec > 300.0:
        edges = np.concatenate([np.arange(0.0, 60.0, 5.0), np.arange(60.0, 180.0, 10.0), np.arange(180.0, max_clock_sec + 25.0, 20.0)])
        min_bin_cnt = 8
    else:
        edges = np.concatenate([np.arange(0.0, 60.0, 2.0), np.arange(60.0, 120.0, 4.0), np.arange(120.0, max_clock_sec + 6.0, 6.0)])
        min_bin_cnt = 10
    edges = edges[edges <= min(max_clock_sec, float(np.quantile(c, 0.995))) + 6.0]
    bin_x, bin_y, bin_w = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (c >= lo) & (c < hi)
        cnt = int(np.sum(m))
        if cnt >= min_bin_cnt:
            bin_x.append(float(np.mean(c[m])))
            bin_y.append(float(np.mean(s[m])))
            bin_w.append(float(cnt))

    bx = np.asarray(bin_x, dtype="float64")
    by = np.asarray(bin_y, dtype="float64")
    bw = np.asarray(bin_w, dtype="float64")
    if len(bx) < 8:
        return {}

    # Candidate knots inside interior active panic range (prevents upper-edge compositional artifacts)
    k_max = min(max_knot_sec, float(np.quantile(c, 0.80)))
    k_grid = np.arange(8.0, max(15.0, k_max) + 1.0, 1.0)
    fit = _fit_one_knot_piecewise(bx, by, k_grid, w=bw)

    # Bootstrap 95% CI over n_boot resamples of raw moves (re-binning inside each bootstrap)
    rng = np.random.default_rng(seed)
    boot_knots = []
    bin_ids = np.digitize(c, edges) - 1
    n_bins = len(edges) - 1
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        b_id = bin_ids[idx]
        c_b = c[idx]
        s_b = s[idx]
        valid_b = (b_id >= 0) & (b_id < n_bins)
        b_id, c_b, s_b = b_id[valid_b], c_b[valid_b], s_b[valid_b]
        cnts = np.bincount(b_id, minlength=n_bins).astype("float64")
        keep = cnts >= min_bin_cnt
        if np.sum(keep) < 8:
            continue
        sum_c = np.bincount(b_id, weights=c_b, minlength=n_bins)
        sum_s = np.bincount(b_id, weights=s_b, minlength=n_bins)
        bfit = _fit_one_knot_piecewise(
            sum_c[keep] / cnts[keep],
            sum_s[keep] / cnts[keep],
            k_grid,
            w=cnts[keep],
        )
        if np.isfinite(bfit["knot"]):
            boot_knots.append(bfit["knot"])

    ci_lo = float(np.quantile(boot_knots, 0.025)) if len(boot_knots) >= 20 else np.nan
    ci_hi = float(np.quantile(boot_knots, 0.975)) if len(boot_knots) >= 20 else np.nan

    # Smoothed SHAP zero-crossing (3-point moving average on fine bins, walking up from 0s)
    kernel = np.array([0.25, 0.50, 0.25])
    by_smooth = np.convolve(np.pad(by, 1, mode="edge"), kernel, mode="valid")
    zero_cross_sec = np.nan
    for i in range(len(bx) - 1):
        if by_smooth[i] > 0.0 and by_smooth[i + 1] <= 0.0:
            frac = by_smooth[i] / (by_smooth[i] - by_smooth[i + 1])
            zero_cross_sec = float(bx[i] + frac * (bx[i + 1] - bx[i]))
            break

    # Relative clock fraction (0..100%) 1-knot changepoint & zero-crossing
    cf_pct = np.clip(cf * 100.0, 0.0, 100.0)
    cf_edges = np.arange(0.0, 102.0, 2.0)
    fx, fy, fw = [], [], []
    for lo, hi in zip(cf_edges[:-1], cf_edges[1:]):
        m = (cf_pct >= lo) & (cf_pct < hi)
        cnt = int(np.sum(m))
        if cnt >= 10:
            fx.append(float(np.mean(cf_pct[m])))
            fy.append(float(np.mean(s[m])))
            fw.append(float(cnt))
    fx_a, fy_a, fw_a = np.asarray(fx), np.asarray(fy), np.asarray(fw)
    cf_knot = np.nan
    cf_zero = np.nan
    if len(fx_a) >= 8:
        cf_fit = _fit_one_knot_piecewise(fx_a, fy_a, np.arange(3.0, 61.0, 1.0), w=fw_a)
        cf_knot = cf_fit["knot"]
        fy_sm = np.convolve(np.pad(fy_a, 1, mode="edge"), kernel, mode="valid")
        for i in range(len(fx_a) - 1):
            if fy_sm[i] > 0.0 and fy_sm[i + 1] <= 0.0:
                frac = fy_sm[i] / (fy_sm[i] - fy_sm[i + 1])
                cf_zero = float(fx_a[i] + frac * (fx_a[i + 1] - fx_a[i]))
                break

    # Magnitude contrasts
    m_lt15 = c < 15.0
    m_lt30 = c < 30.0
    m_ge60 = c >= 60.0
    slope_ratio = (
        abs(fit["slope_below_knot"]) / max(abs(fit["slope_above_knot"]), 1e-7)
        if np.isfinite(fit["slope_below_knot"])
        else np.nan
    )

    return {
        "n_moves_sample": n,
        "panic_knot_sec": round(fit["knot"], 2),
        "panic_knot_ci_lo": round(ci_lo, 2) if np.isfinite(ci_lo) else np.nan,
        "panic_knot_ci_hi": round(ci_hi, 2) if np.isfinite(ci_hi) else np.nan,
        "zero_crossing_sec": round(zero_cross_sec, 2) if np.isfinite(zero_cross_sec) else np.nan,
        "panic_knot_clock_frac_pct": round(cf_knot, 2) if np.isfinite(cf_knot) else np.nan,
        "zero_crossing_clock_frac_pct": round(cf_zero, 2) if np.isfinite(cf_zero) else np.nan,
        "slope_below_knot_per_10s": round(fit["slope_below_knot"] * 10.0, 6),
        "slope_above_knot_per_10s": round(fit["slope_above_knot"] * 10.0, 6),
        "slope_steepness_ratio": round(min(slope_ratio, 999.0), 2) if np.isfinite(slope_ratio) else np.nan,
        "piecewise_r2_binned": round(fit["r2_piecewise"], 4),
        "linear_r2_binned": round(fit["r2_linear"], 4),
        "sse_gain_vs_linear_pct": round(fit["sse_reduction_vs_linear_pct"], 2),
        "mean_shap_lt15s": round(float(np.mean(s[m_lt15])), 5) if np.any(m_lt15) else np.nan,
        "mean_shap_lt30s": round(float(np.mean(s[m_lt30])), 5) if np.any(m_lt30) else np.nan,
        "mean_shap_ge60s": round(float(np.mean(s[m_ge60])), 5) if np.any(m_ge60) else np.nan,
    }


def _plot_beeswarm_panel(
    ax: plt.Axes,
    shap_vals: np.ndarray,
    X_proc: np.ndarray,
    feat_names: list[str],
    top_k: int,
    title: str,
    xlabel: str,
    highlight_rhythm: bool = False,
    seed: int = 2010,
) -> plt.cm.ScalarMappable:
    """Render a publication-grade density-jittered TreeSHAP beeswarm panel."""
    rng = np.random.default_rng(seed)
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    top_idx = np.argsort(-mean_abs)[:top_k][::-1]  # bottom to top

    n_plot = min(5000, shap_vals.shape[0])
    sub_rows = rng.choice(shap_vals.shape[0], size=n_plot, replace=False)

    cmap = plt.get_cmap("coolwarm")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0.0, vmax=1.0))

    rhythm_set = set(SET_B1_FEATURES) | {"perf_type_blitz", "perf_type_rapid"}
    x_lo = float(np.quantile(shap_vals[:, top_idx], 0.005))
    x_hi = float(np.quantile(shap_vals[:, top_idx], 0.995))
    x_span = max(x_hi - x_lo, 1e-5)

    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0, zorder=1)

    y_labels = []
    for pos, j in enumerate(top_idx):
        sv = shap_vals[sub_rows, j]
        xv = X_proc[sub_rows, j].astype("float64")
        # Rank-percentile coloring (robust to skew/outliers; NaNs colored neutral gray)
        finite = np.isfinite(xv)
        colors = np.full((len(xv), 4), [0.65, 0.65, 0.65, 0.45], dtype="float64")
        if np.any(finite):
            lo_q, hi_q = np.quantile(xv[finite], [0.02, 0.98])
            if hi_q > lo_q:
                norm_x = np.clip((xv[finite] - lo_q) / (hi_q - lo_q), 0.0, 1.0)
            else:
                norm_x = np.full(np.sum(finite), 0.5)
            rgba = cmap(norm_x)
            rgba[:, 3] = 0.55
            colors[finite] = rgba

        # Density-proportional vertical jitter (narrow histogram smoothing)
        sv_clip = np.clip(sv, x_lo, x_hi)
        counts, edges = np.histogram(sv_clip, bins=40, range=(x_lo, x_hi))
        bin_i = np.clip(np.digitize(sv_clip, edges) - 1, 0, len(counts) - 1)
        dens = counts[bin_i] / max(float(np.max(counts)), 1.0)
        jitter = rng.uniform(-0.34, 0.34, size=len(sv)) * (0.18 + 0.82 * np.sqrt(dens))

        ax.scatter(sv_clip, pos + jitter, c=colors, s=5.5, linewidths=0, rasterized=True, zorder=2)

        # Annotate mean |SHAP| cleanly on right edge
        ax.text(
            x_hi + 0.03 * x_span,
            pos,
            f"{mean_abs[j]:.4f}" if x_span < 0.5 else f"{mean_abs[j]:.3f}",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
            color="#222222",
        )

        fname = feat_names[j]
        lbl = pretty_name(fname)
        if highlight_rhythm:
            tag = "[R]" if (fname in rhythm_set or fname.startswith("time_of_day_")) else "[B]"
            lbl = f"{tag} {lbl}"
        y_labels.append(lbl)

    ax.set_yticks(np.arange(top_k))
    ax.set_yticklabels(y_labels, fontsize=8.8)
    ax.set_xlim(x_lo - 0.05 * x_span, x_hi + 0.24 * x_span)
    ax.set_ylim(-0.65, top_k - 0.35)
    ax.set_xlabel(xlabel, fontsize=9.8, fontweight="bold")
    ax.set_title(title, fontsize=10.6, fontweight="bold", pad=16)
    ax.text(
        x_hi + 0.03 * x_span,
        top_k - 0.22,
        "mean |SHAP|",
        va="bottom",
        ha="left",
        fontsize=7.8,
        fontweight="bold",
        color="#555555",
    )
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return sm


def plot_shap_summary(
    shap_rq1: np.ndarray,
    X_rq1: np.ndarray,
    names_rq1: list[str],
    shap_rq2_b2: np.ndarray,
    X_rq2_b2: np.ndarray,
    names_rq2_b2: list[str],
    out_path: Path,
    seed: int = 2010,
) -> None:
    """Render 2-panel TreeSHAP beeswarm summary for RQ1 (Delta WP) and RQ2 Full (is_blunder)."""
    plt.rcParams.update({"font.size": 9.5})
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 6.8), dpi=300)

    _plot_beeswarm_panel(
        axes[0],
        shap_rq1,
        X_rq1,
        names_rq1,
        top_k=12,
        title="A. RQ1 Move Error (ΔWP) — Top 12 Features (Set A)",
        xlabel="TreeSHAP Value (Impact on Predicted ΔWP)",
        highlight_rhythm=False,
        seed=seed,
    )
    sm = _plot_beeswarm_panel(
        axes[1],
        shap_rq2_b2,
        X_rq2_b2,
        names_rq2_b2,
        top_k=12,
        title="B. RQ2 Pre-Move Blunder — Top 12 Features (Set B2; [R]=Rhythm, [B]=Board)",
        xlabel="TreeSHAP Value (Impact on Blunder Log-Odds)",
        highlight_rhythm=True,
        seed=seed + 1,
    )

    cbar_ax = fig.add_axes([0.935, 0.16, 0.014, 0.68])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["Low", "Mid", "High"])
    cbar.set_label("Feature Value (2nd–98th Percentile)", fontsize=9.2, fontweight="bold")

    fig.suptitle(
        f"Exact TreeSHAP Feature Attribution Summary (N = {shap_rq1.shape[0]:,} Stratified Moves)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.145, right=0.915, top=0.89, bottom=0.11, wspace=0.44)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _binned_curve(x: np.ndarray, y: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, ses = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        cnt = int(np.sum(m))
        if cnt >= 15:
            xs.append(float(np.mean(x[m])))
            ys.append(float(np.mean(y[m])))
            ses.append(float(np.std(y[m], ddof=1) / np.sqrt(cnt)))
    return np.asarray(xs), np.asarray(ys), np.asarray(ses)


def plot_panic_clock_curves(
    df_s: pd.DataFrame,
    phi_clk_rq1: np.ndarray,
    phi_clk_b2: np.ndarray,
    phi_clk_b1: np.ndarray,
    panic_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render 2x2 publication figure showing overall & stratified Critical Panic Clock curves."""
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#444444"})
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.8), dpi=300)

    c = df_s["clock_prev_sec"].to_numpy("float64")
    edges_180 = np.concatenate([np.arange(0, 40, 2.5), np.arange(40, 100, 5.0), np.arange(100, 190, 10.0)])

    # Helper to pull threshold row
    def _get_row(model_lbl: str, stratum_lbl: str) -> pd.Series | None:
        sub = panic_df[(panic_df["model"] == model_lbl) & (panic_df["stratum"] == stratum_lbl)]
        return sub.iloc[0] if len(sub) > 0 else None

    # Panel A: RQ1 Overall (Delta WP)
    ax = axes[0, 0]
    m180 = c <= 180.0
    xs, ys, ses = _binned_curve(c[m180], phi_clk_rq1[m180], edges_180)
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=1.0)
    ax.fill_between(xs, ys - 1.96 * ses, ys + 1.96 * ses, color="#2B5C8F", alpha=0.22)
    ax.plot(xs, ys, color="#1B4F72", linewidth=2.3, label="Binned Mean Clock SHAP (±95% CI)")

    r_rq1 = _get_row("RQ1_Regression_SetA", "Overall")
    if r_rq1 is not None and np.isfinite(r_rq1["panic_knot_sec"]):
        k = float(r_rq1["panic_knot_sec"])
        lo, hi = float(r_rq1["panic_knot_ci_lo"]), float(r_rq1["panic_knot_ci_hi"])
        if np.isfinite(lo) and np.isfinite(hi):
            ax.axvspan(lo, hi, color="#D95F02", alpha=0.14, label=f"Changepoint 95% CI [{lo:.0f}s, {hi:.0f}s]")
        ax.axvline(k, color="#D95F02", linestyle="-", linewidth=2.0, label=f"Panic Knot c* = {k:.0f}s")
        if np.isfinite(r_rq1["zero_crossing_sec"]):
            zc = float(r_rq1["zero_crossing_sec"])
            ax.axvline(zc, color="#1B9E77", linestyle="-.", linewidth=1.6, label=f"Zero-Crossing c₀ = {zc:.0f}s")
    ax.axvline(30.0, color="#333333", linestyle="--", linewidth=1.3, label="Literature Zeitnot (30s)")
    ax.set_xlim(0, 180)
    ax.set_xlabel("Remaining Clock Before Move (seconds)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Combined Clock SHAP (ΔWP)", fontsize=9.8, fontweight="bold")
    ax.set_title("A. RQ1 Continuous Error (ΔWP): Overall Panic Curve", fontsize=10.8, fontweight="bold", pad=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel B: RQ2 Overall (Blunder Log-Odds: Set B2 Full vs Set B1 Rhythm)
    ax2 = axes[0, 1]
    xs2, ys2, ses2 = _binned_curve(c[m180], phi_clk_b2[m180], edges_180)
    xs1, ys1, ses1 = _binned_curve(c[m180], phi_clk_b1[m180], edges_180)
    ax2.axhline(0.0, color="#666666", linestyle=":", linewidth=1.0)
    ax2.fill_between(xs2, ys2 - 1.96 * ses2, ys2 + 1.96 * ses2, color="#1B4F72", alpha=0.20)
    ax2.plot(xs2, ys2, color="#1B4F72", linewidth=2.3, label="Set B2 Full Pre-Move (±95% CI)")
    ax2.fill_between(xs1, ys1 - 1.96 * ses1, ys1 + 1.96 * ses1, color="#C0392B", alpha=0.16)
    ax2.plot(xs1, ys1, color="#C0392B", linewidth=2.0, linestyle="--", label="Set B1 Rhythm-Only (±95% CI)")

    r_b2 = _get_row("RQ2_Blunder_SetB2_Full", "Overall")
    if r_b2 is not None and np.isfinite(r_b2["panic_knot_sec"]):
        k2 = float(r_b2["panic_knot_sec"])
        lo2, hi2 = float(r_b2["panic_knot_ci_lo"]), float(r_b2["panic_knot_ci_hi"])
        if np.isfinite(lo2) and np.isfinite(hi2):
            ax2.axvspan(lo2, hi2, color="#D95F02", alpha=0.14, label=f"Set B2 Knot CI [{lo2:.0f}s, {hi2:.0f}s]")
        ax2.axvline(k2, color="#D95F02", linestyle="-", linewidth=2.0, label=f"Set B2 Panic Knot c* = {k2:.0f}s")
    ax2.axvline(30.0, color="#333333", linestyle="--", linewidth=1.3, label="Literature Zeitnot (30s)")
    ax2.set_xlim(0, 180)
    ax2.set_xlabel("Remaining Clock Before Move (seconds)", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Combined Clock SHAP (Blunder Log-Odds)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. RQ2 Pre-Move Blunder Risk: Overall Panic Curve", fontsize=10.8, fontweight="bold", pad=8)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel C: Stratified by Time Control (3+0, 5+0, 10+0, 3+2) in RQ2 Full Log-Odds
    ax3 = axes[1, 0]
    ax3.axhline(0.0, color="#666666", linestyle=":", linewidth=1.0)
    tc_styles = [
        ("3+0", "#D95F02", "-"),
        ("5+0", "#1B4F72", "-"),
        ("10+0", "#1B9E77", "-"),
        ("3+2", "#8E44AD", "--"),
    ]
    edges_tc = np.concatenate([np.arange(0, 40, 4.0), np.arange(40, 120, 8.0), np.arange(120, 190, 15.0)])
    for tc, col, ls in tc_styles:
        mt = (df_s["time_control"].eq(tc).to_numpy()) & m180
        if np.sum(mt) < 200:
            continue
        xt, yt, set_ = _binned_curve(c[mt], phi_clk_b2[mt], edges_tc)
        row_tc = _get_row("RQ2_Blunder_SetB2_Full", f"TC_{tc}")
        k_lbl = f" (c*={row_tc['panic_knot_sec']:.0f}s)" if (row_tc is not None and np.isfinite(row_tc["panic_knot_sec"])) else ""
        ax3.fill_between(xt, yt - 1.96 * set_, yt + 1.96 * set_, color=col, alpha=0.12)
        ax3.plot(xt, yt, color=col, linestyle=ls, linewidth=2.1, label=f"{tc}{k_lbl}")
    ax3.axvline(30.0, color="#333333", linestyle="--", linewidth=1.2)
    ax3.set_xlim(0, 180)
    ax3.set_xlabel("Remaining Clock Before Move (seconds)", fontsize=9.8, fontweight="bold")
    ax3.set_ylabel("Combined Clock SHAP (Blunder Log-Odds)", fontsize=9.8, fontweight="bold")
    ax3.set_title("C. Stratified by Time Control (RQ2 Full Model)", fontsize=10.8, fontweight="bold", pad=8)
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(loc="upper right", fontsize=8.4, frameon=True)

    # Panel D: Stratified by Rating Tier (1300-1599 to 2200+) in RQ2 Full Log-Odds
    ax4 = axes[1, 1]
    ax4.axhline(0.0, color="#666666", linestyle=":", linewidth=1.0)
    tier_styles = [
        ("1300-1599", "#C0392B", "-"),
        ("1600-1899", "#E67E22", "-"),
        ("1900-2199", "#2E86C1", "-"),
        ("2200+", "#1B9E77", "-"),
    ]
    for tier, col, ls in tier_styles:
        mt = (df_s["rating_tier"].eq(tier).to_numpy()) & m180
        xt, yt, set_ = _binned_curve(c[mt], phi_clk_b2[mt], edges_tc)
        row_t = _get_row("RQ2_Blunder_SetB2_Full", f"Elo_{tier}")
        k_lbl = f" (c*={row_t['panic_knot_sec']:.0f}s)" if (row_t is not None and np.isfinite(row_t["panic_knot_sec"])) else ""
        ax4.fill_between(xt, yt - 1.96 * set_, yt + 1.96 * set_, color=col, alpha=0.12)
        ax4.plot(xt, yt, color=col, linestyle=ls, linewidth=2.1, label=f"{tier}{k_lbl}")
    ax4.axvline(30.0, color="#333333", linestyle="--", linewidth=1.2)
    ax4.set_xlim(0, 180)
    ax4.set_xlabel("Remaining Clock Before Move (seconds)", fontsize=9.8, fontweight="bold")
    ax4.set_ylabel("Combined Clock SHAP (Blunder Log-Odds)", fontsize=9.8, fontweight="bold")
    ax4.set_title("D. Stratified by Elo Rating Tier (RQ2 Full Model)", fontsize=10.8, fontweight="bold", pad=8)
    ax4.grid(True, linestyle="--", alpha=0.35)
    ax4.legend(loc="upper right", fontsize=8.4, frameon=True)

    fig.suptitle(
        "Empirical Discovery of Critical Panic Clock Thresholds (Exact TreeSHAP + 1-Knot Changepoint)",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_interaction_clock_complexity(
    df_s: pd.DataFrame,
    phi_clk_rq1: np.ndarray,
    df_sub: pd.DataFrame,
    inter_rq1: np.ndarray,
    names_rq1: list[str],
    out_path: Path,
) -> dict[str, float]:
    """Render 2-panel SHAP interaction figure for Remaining Clock x Legal Moves Complexity."""
    plt.rcParams.update({"font.size": 9.8, "axes.edgecolor": "#444444"})
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.8), dpi=300)

    c = df_s["clock_prev_sec"].to_numpy("float64")
    lm = df_s["legal_moves_count"].to_numpy("float64")
    m180 = c <= 180.0

    # Panel A: Combined Clock SHAP vs clock_prev_sec stratified by tactical complexity
    ax = axes[0]
    rng = np.random.default_rng(2010)
    idx_m = np.where(m180)[0]
    sc_idx = rng.choice(idx_m, size=min(6000, len(idx_m)), replace=False)
    sc = ax.scatter(
        c[sc_idx],
        phi_clk_rq1[sc_idx],
        c=np.clip(lm[sc_idx], 5, 55),
        cmap="viridis",
        s=6.0,
        alpha=0.22,
        linewidths=0,
        rasterized=True,
    )
    cb = fig.colorbar(sc, ax=ax, pad=0.015)
    cb.set_label("Legal Moves Count", fontsize=9.0, fontweight="bold")

    edges = np.concatenate([np.arange(0, 40, 4.0), np.arange(40, 120, 8.0), np.arange(120, 190, 15.0)])
    bins_lm = [
        ("Low Complexity (≤ 20 legal moves)", lm <= 20, "#2ECC71"),
        ("Medium Complexity (21–35 legal moves)", (lm > 20) & (lm <= 35), "#F39C12"),
        ("High Complexity (> 35 legal moves)", lm > 35, "#C0392B"),
    ]
    ax.axhline(0.0, color="#444444", linestyle=":", linewidth=1.0)
    for label, cond, col in bins_lm:
        mm = m180 & cond
        xs, ys, ses = _binned_curve(c[mm], phi_clk_rq1[mm], edges)
        ax.fill_between(xs, ys - 1.96 * ses, ys + 1.96 * ses, color=col, alpha=0.18)
        ax.plot(xs, ys, color=col, linewidth=2.3, label=label)
    ax.axvline(30.0, color="#222222", linestyle="--", linewidth=1.4, label="Zeitnot (30s)")

    y_lo, y_hi = np.quantile(phi_clk_rq1[m180], [0.01, 0.99])
    ax.set_xlim(0, 180)
    ax.set_ylim(y_lo - 0.005, y_hi + 0.012)
    ax.set_xlabel("Remaining Clock Before Move (seconds)", fontsize=10.0, fontweight="bold")
    ax.set_ylabel("Combined Clock SHAP Impact on ΔWP", fontsize=10.0, fontweight="bold")
    ax.set_title("A. Clock SHAP Dependence Stratified by Complexity", fontsize=10.8, fontweight="bold", pad=9)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel B: Exact TreeSHAP Pairwise Interaction (clock_prev + clock_frac) x legal_moves_count
    ax2 = axes[1]
    j_clk = names_rq1.index("clock_prev_sec")
    j_frac = names_rq1.index("clock_frac_before")
    j_lm = names_rq1.index("legal_moves_count")

    # Full symmetric interaction = 2 * inter[:, a, b] summed across both clock features
    pair_inter = 2.0 * (inter_rq1[:, j_clk, j_lm] + inter_rq1[:, j_frac, j_lm])
    c_sub = df_sub["clock_prev_sec"].to_numpy("float64")
    lm_sub = df_sub["legal_moves_count"].to_numpy("float64")

    c_edges = np.array([0, 10, 20, 30, 45, 60, 90, 120, 180, 300], dtype="float64")
    l_edges = np.array([0, 15, 22, 29, 36, 44, 65], dtype="float64")
    grid = np.full((len(l_edges) - 1, len(c_edges) - 1), np.nan)
    for i in range(len(l_edges) - 1):
        for j in range(len(c_edges) - 1):
            m = (
                (lm_sub >= l_edges[i])
                & (lm_sub < l_edges[i + 1])
                & (c_sub >= c_edges[j])
                & (c_sub < c_edges[j + 1])
            )
            if np.sum(m) >= 8:
                grid[i, j] = float(np.mean(pair_inter[m]))

    vmax = max(float(np.nanmax(np.abs(grid))), 0.002)
    im = ax2.imshow(
        grid,
        origin="lower",
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )
    cb2 = fig.colorbar(im, ax=ax2, pad=0.02)
    cb2.set_label("Exact TreeSHAP Interaction (ΔWP)", fontsize=9.2, fontweight="bold")

    # Cell annotations
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if np.isfinite(grid[i, j]):
                txt_col = "white" if abs(grid[i, j]) > 0.55 * vmax else "#111111"
                ax2.text(j, i, f"{grid[i, j]:+.4f}", ha="center", va="center", fontsize=7.0, color=txt_col)

    ax2.set_xticks(np.arange(len(c_edges) - 1))
    ax2.set_xticklabels([f"{int(c_edges[j])}–{int(c_edges[j+1])}" for j in range(len(c_edges) - 1)], rotation=30, ha="right", fontsize=8.4)
    ax2.set_yticks(np.arange(len(l_edges) - 1))
    ax2.set_yticklabels([f"{int(l_edges[i])}–{int(l_edges[i+1])}" for i in range(len(l_edges) - 1)], fontsize=8.8)
    ax2.axvline(2.5, color="#111111", linestyle="--", linewidth=1.6)
    ax2.set_xlabel("Remaining Clock Bin (seconds; dashed = 30s Zeitnot)", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Position Complexity Bin (Legal Moves)", fontsize=10.0, fontweight="bold")
    ax2.set_title(
        f"B. Exact TreeSHAP Interaction Matrix (N={len(df_sub):,}, mean |int|={np.mean(np.abs(pair_inter)):.5f})",
        fontsize=10.4,
        fontweight="bold",
        pad=9,
    )

    fig.suptitle(
        "Time Pressure × Tactical Complexity Interaction: How High Branching Amplifies Zeitnot Error",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Summary interaction stats
    m_z_hi = (c_sub < 30.0) & (lm_sub > 35.0)
    m_z_lo = (c_sub < 30.0) & (lm_sub <= 20.0)
    return {
        "mean_abs_interaction": float(np.mean(np.abs(pair_inter))),
        "mean_inter_zeitnot_high_complex": float(np.mean(pair_inter[m_z_hi])) if np.any(m_z_hi) else np.nan,
        "mean_inter_zeitnot_low_complex": float(np.mean(pair_inter[m_z_lo])) if np.any(m_z_lo) else np.nan,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--n-shap", type=int, default=50000)
    parser.add_argument("--n-inter", type=int, default=8000)
    args = parser.parse_args()

    cfg = load_ml_config(args.config)
    df = load_and_engineer_ml_frame(args.input, cfg=cfg)
    assert_feature_contracts(df)

    for p in (MODEL_RQ1, MODEL_RQ2_B1, MODEL_RQ2_B2):
        if not p.exists():
            raise FileNotFoundError(f"Required model bundle missing: {p}. Run Tasks #19 & #20 first.")

    b_rq1 = joblib.load(MODEL_RQ1)
    b_rq2_b1 = joblib.load(MODEL_RQ2_B1)
    b_rq2_b2 = joblib.load(MODEL_RQ2_B2)

    df_s = stratified_sample(df, n_samples=args.n_shap, seed=cfg.random_seed)
    df_inter = stratified_sample(df, n_samples=args.n_inter, seed=cfg.random_seed + 7)

    print(f"=== Task #21: Exact TreeSHAP & Panic Clock Thresholds (N_shap={len(df_s):,}, N_inter={len(df_inter):,}) ===")
    shap_rq1, _, X_rq1, names_rq1 = compute_exact_treeshap(b_rq1, df_s)
    shap_b1, _, X_b1, names_b1 = compute_exact_treeshap(b_rq2_b1, df_s)
    shap_b2, _, X_b2, names_b2 = compute_exact_treeshap(b_rq2_b2, df_s)

    # 1. Global SHAP Importance Table
    imp_df = build_global_importance_table(
        [
            ("RQ1_Regression_SetA", "delta_wp", shap_rq1, X_rq1, names_rq1),
            ("RQ2_Blunder_SetB1_Rhythm", "log_odds", shap_b1, X_b1, names_b1),
            ("RQ2_Blunder_SetB2_Full", "log_odds", shap_b2, X_b2, names_b2),
        ]
    )
    OUT_GLOBAL_CSV.parent.mkdir(parents=True, exist_ok=True)
    imp_df.to_csv(OUT_GLOBAL_CSV, index=False)
    print(f"Saved global importance: {OUT_GLOBAL_CSV} ({len(imp_df)} rows)")
    for m_lbl in ("RQ1_Regression_SetA", "RQ2_Blunder_SetB1_Rhythm", "RQ2_Blunder_SetB2_Full"):
        top5 = imp_df[imp_df["model"] == m_lbl].head(6)
        print(f"\nTop 6 TreeSHAP features - {m_lbl}:")
        print(top5[["rank", "feature", "mean_abs_shap", "share_pct", "spearman_r_value_vs_shap"]].to_string(index=False))

    # 2. Combined Clock Pressure SHAP (clock_prev_sec + clock_frac_before)
    def _combined_clock_shap(sv: np.ndarray, fnames: list[str]) -> np.ndarray:
        return sv[:, fnames.index("clock_prev_sec")] + sv[:, fnames.index("clock_frac_before")]

    phi_clk_rq1 = _combined_clock_shap(shap_rq1, names_rq1)
    phi_clk_b1 = _combined_clock_shap(shap_b1, names_b1)
    phi_clk_b2 = _combined_clock_shap(shap_b2, names_b2)

    # 3. Empirical Critical Panic Clock Thresholds across Strata
    c_sec = df_s["clock_prev_sec"].to_numpy("float64")
    c_frac = df_s["clock_frac_before"].to_numpy("float64")

    strata_defs = [
        ("overall", "Overall", np.ones(len(df_s), dtype=bool), 180.0, 90.0),
        ("time_control", "TC_3+0", df_s["time_control"].eq("3+0").to_numpy(), 180.0, 80.0),
        ("time_control", "TC_5+0", df_s["time_control"].eq("5+0").to_numpy(), 260.0, 100.0),
        ("time_control", "TC_10+0", df_s["time_control"].eq("10+0").to_numpy(), 480.0, 160.0),
        ("time_control", "TC_3+2", df_s["time_control"].eq("3+2").to_numpy(), 180.0, 80.0),
        ("increment", "No_Increment", df_s["has_increment"].eq(0).to_numpy(), 180.0, 90.0),
        ("increment", "With_Increment", df_s["has_increment"].eq(1).to_numpy(), 180.0, 90.0),
        ("rating_tier", "Elo_1300-1599", df_s["rating_tier"].eq("1300-1599").to_numpy(), 180.0, 90.0),
        ("rating_tier", "Elo_1600-1899", df_s["rating_tier"].eq("1600-1899").to_numpy(), 180.0, 90.0),
        ("rating_tier", "Elo_1900-2199", df_s["rating_tier"].eq("1900-2199").to_numpy(), 180.0, 90.0),
        ("rating_tier", "Elo_2200+", df_s["rating_tier"].eq("2200+").to_numpy(), 180.0, 90.0),
    ]

    panic_rows = []
    model_specs = [
        ("RQ1_Regression_SetA", "delta_wp", phi_clk_rq1),
        ("RQ2_Blunder_SetB2_Full", "log_odds", phi_clk_b2),
        ("RQ2_Blunder_SetB1_Rhythm", "log_odds", phi_clk_b1),
    ]
    for m_idx, (m_lbl, unit, phi_arr) in enumerate(model_specs):
        for s_idx, (s_group, s_name, mask, max_c, max_k) in enumerate(strata_defs):
            res = estimate_panic_threshold_for_stratum(
                c_sec[mask],
                c_frac[mask],
                phi_arr[mask],
                max_clock_sec=max_c,
                max_knot_sec=max_k,
                seed=cfg.random_seed + 100 * m_idx + s_idx,
                n_boot=200,
            )
            if res:
                panic_rows.append(
                    {
                        "model": m_lbl,
                        "shap_unit": unit,
                        "stratum_group": s_group,
                        "stratum": s_name,
                        **res,
                    }
                )

    panic_df = pd.DataFrame(panic_rows)
    panic_df.to_csv(OUT_PANIC_CSV, index=False)
    print(f"\nSaved panic clock thresholds: {OUT_PANIC_CSV} ({len(panic_df)} rows)")
    print(
        panic_df[panic_df["model"].isin(["RQ1_Regression_SetA", "RQ2_Blunder_SetB2_Full"])][
            [
                "model",
                "stratum",
                "panic_knot_sec",
                "panic_knot_ci_lo",
                "panic_knot_ci_hi",
                "zero_crossing_sec",
                "panic_knot_clock_frac_pct",
                "slope_steepness_ratio",
            ]
        ].to_string(index=False)
    )

    # 4. Exact TreeSHAP Pairwise Interactions (RQ1 clock x legal_moves)
    print("\nComputing exact TreeSHAP interaction tensor for RQ1...")
    inter_rq1, _, _ = compute_exact_treeshap_interactions(b_rq1, df_inter)

    # 5. Render the 3 publication figures
    plot_shap_summary(shap_rq1, X_rq1, names_rq1, shap_b2, X_b2, names_b2, OUT_FIG_SUM, seed=cfg.random_seed)
    print(f"Saved figure: {OUT_FIG_SUM}")

    plot_panic_clock_curves(df_s, phi_clk_rq1, phi_clk_b2, phi_clk_b1, panic_df, OUT_FIG_PANIC)
    print(f"Saved figure: {OUT_FIG_PANIC}")

    inter_stats = plot_interaction_clock_complexity(df_s, phi_clk_rq1, df_inter, inter_rq1, names_rq1, OUT_FIG_INTER)
    print(
        f"Saved figure: {OUT_FIG_INTER} | mean |clock x complexity interaction| = "
        f"{inter_stats['mean_abs_interaction']:.5f} "
        f"(Zeitnot High-Complex={inter_stats['mean_inter_zeitnot_high_complex']:+.5f}, "
        f"Zeitnot Low-Complex={inter_stats['mean_inter_zeitnot_low_complex']:+.5f})"
    )


if __name__ == "__main__":
    main()
