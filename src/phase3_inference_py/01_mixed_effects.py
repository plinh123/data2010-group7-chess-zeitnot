#!/usr/bin/env python3
"""
Phase 3 - Task #15 (Python): Hierarchical Mixed-Effects Models (RQ1 & RQ3 Defense).

Fits hierarchical linear mixed-effects models (statsmodels MixedLM) and binary
blunder sensitivity models (Exchangeable Binomial GEE & player-clustered Logit)
directly on data/interim/moves_nulls_handled.parquet:

  - Model 1A (RQ1): Time Scarcity x Thinking Duration x Tactical Complexity
    (player-grouped MixedLM + game-grouped nested robustness check).
  - Model 1B (RQ3): Defensive Asymmetry & Session Tilt under Zeitnot (<= 30s)
    (player-grouped MixedLM + game-grouped check + relative <= 15% sensitivity).
  - Model 1C (Sensitivity): Binary Blunder (delta_WP >= 0.20) via game-grouped
    Exchangeable Binomial GEE and player-clustered Logistic Regression (both
    <= 30s and <= 15% clock cutoffs), reporting Odds Ratios.

Outputs:
  - reports/tables/mixed_effects_results.csv
  - reports/tables/mixed_effects_diagnostics.csv
  - reports/figures/fig_defensive_asymmetry_zeitnot.png
  - reports/figures/fig_mixed_effects_qq.png

Run from repo root:
    python -m src.phase3_inference_py.01_mixed_effects
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
import yaml
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"
DEFAULT_RESULTS_CSV = PROJECT_ROOT / "reports" / "tables" / "mixed_effects_results.csv"
DEFAULT_DIAG_CSV = PROJECT_ROOT / "reports" / "tables" / "mixed_effects_diagnostics.csv"
DEFAULT_FIG_MAIN = (
    PROJECT_ROOT / "reports" / "figures" / "fig_defensive_asymmetry_zeitnot.png"
)
DEFAULT_FIG_QQ = PROJECT_ROOT / "reports" / "figures" / "fig_mixed_effects_qq.png"

BOARD_POSTURE_CP = 100.0
ZEITNOT_SEC_CUTOFF = 30.0
ZEITNOT_FRAC_CUTOFF = 0.15


def resolve_input_path(override: Path | None) -> Path:
    """Find moves_nulls_handled.parquet in data/interim/ or data/processed/."""
    if override is not None:
        return override
    candidates = [
        PROJECT_ROOT / "data" / "interim" / "moves_nulls_handled.parquet",
        PROJECT_ROOT / "data" / "processed" / "moves_nulls_handled.parquet",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not locate moves_nulls_handled.parquet in data/interim/ or data/processed/"
    )


def load_math_constants(config_path: Path) -> tuple[float, float]:
    """Load wp_scaling_k and blunder_delta_wp_cutoff from config/config.yaml."""
    k, cutoff = 0.00368208, 0.20
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        mc = cfg.get("math_constants", {})
        k = float(mc.get("wp_scaling_k", k))
        cutoff = float(mc.get("blunder_delta_wp_cutoff", cutoff))
    return k, cutoff


def zscore(series: pd.Series) -> pd.Series:
    """Return standardized (mean 0, SD 1) float64 series."""
    s = series.astype("float64")
    return (s - s.mean()) / s.std(ddof=0)


def prepare_modeling_frame(input_path: Path, k: float, blunder_cutoff: float) -> pd.DataFrame:
    """Load moves_nulls_handled.parquet and construct standardized model variables."""
    df = pd.read_parquet(input_path, engine="pyarrow")
    if df.isna().any().any():
        bad = df.isna().sum()
        raise ValueError(f"Expected zero nulls in {input_path}, found: {bad[bad > 0].to_dict()}")

    df = df.sort_values(["game_id", "ply"], kind="mergesort").reset_index(drop=True)

    # Targets from unclipped mover-perspective centipawns
    if "win_prob_loss" not in df.columns:
        wp_before = 1.0 / (
            1.0 + np.exp(-k * df["eval_before_cp_self"].to_numpy(dtype="float64"))
        )
        wp_after = 1.0 / (
            1.0 + np.exp(-k * df["eval_after_cp_self"].to_numpy(dtype="float64"))
        )
        df["wp_before"] = wp_before
        df["wp_after"] = wp_after
        df["win_prob_loss"] = np.maximum(0.0, wp_before - wp_after)

    if "is_blunder" not in df.columns:
        df["is_blunder"] = (df["win_prob_loss"] >= blunder_cutoff).astype("int64")
    else:
        df["is_blunder"] = df["is_blunder"].astype("int64")

    # Core predictors and controls
    df["log_clock_prev"] = np.log1p(df["clock_prev_sec"].astype("float64"))
    df["log_time_spent"] = np.log1p(df["time_spent_sec"].astype("float64"))
    df["z_log_clock_prev"] = zscore(df["log_clock_prev"])
    df["z_log_time_spent"] = zscore(df["log_time_spent"])
    df["z_legal_moves"] = zscore(df["legal_moves_count"])
    df["z_player_rating"] = zscore(df["player_rating"])

    df["rating_diff"] = (df["player_rating"] - df["opponent_rating"]).astype("float64")
    df["has_increment"] = (df["increment_eff_sec"] > 0).astype("int64")
    df["is_berserk_int"] = df["is_berserk"].astype("int64")
    df["is_black"] = df["player_color"].eq("black").astype("int64")

    eval_self = df["eval_before_cp_self"]
    df["board_posture"] = np.select(
        [eval_self <= -BOARD_POSTURE_CP, eval_self >= BOARD_POSTURE_CP],
        ["defending", "initiative"],
        default="equal",
    )
    df["clock_frac_before"] = df["clock_prev_sec"] / df["initial_time_sec"]
    df["is_zeitnot_30s"] = (df["clock_prev_sec"] <= ZEITNOT_SEC_CUTOFF).astype("int64")
    df["is_zeitnot_15pct"] = (df["clock_frac_before"] <= ZEITNOT_FRAC_CUTOFF).astype("int64")

    return df


def fit_mixedlm_robust(formula: str, data: pd.DataFrame, group_col: str):
    """Fit statsmodels MixedLM via REML with OLS warm-start + BFGS to avoid boundary collapse."""
    model = smf.mixedlm(formula, data=data, groups=data[group_col])
    ols_beta = np.linalg.lstsq(model.exog, model.endog, rcond=None)[0]
    start_params = np.concatenate([ols_beta, [0.02]])

    for method in ("bfgs", "lbfgs", "powell"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res = model.fit(
                    reml=True,
                    method=method,
                    start_params=start_params,
                    maxiter=200,
                )
                if res.converged and np.isfinite(res.llf):
                    return res, method
            except Exception:
                continue
    res = model.fit(reml=True, start_params=start_params, maxiter=300)
    return res, "default"


def extract_mixedlm_table(
    res,
    model_id: str,
    rq_scope: str,
    group_col: str,
    outcome: str = "win_prob_loss",
) -> pd.DataFrame:
    """Extract tidy fixed-effect coefficients, SEs, 95% CIs, and p-values from MixedLM."""
    fe_names = list(res.fe_params.index)
    ci = res.conf_int().loc[fe_names]
    rows = []
    for term in fe_names:
        est = float(res.fe_params[term])
        se = float(res.bse_fe[term])
        z_val = float(res.tvalues[term])
        p_val = float(res.pvalues[term])
        lo = float(ci.loc[term, 0])
        hi = float(ci.loc[term, 1])
        rows.append(
            {
                "model_id": model_id,
                "rq_scope": rq_scope,
                "model_type": "MixedLM (REML)",
                "group_var": group_col,
                "outcome": outcome,
                "term": term,
                "estimate": est,
                "std_err": se,
                "stat": z_val,
                "p_value": p_val,
                "ci_low": lo,
                "ci_high": hi,
                "odds_ratio": np.nan,
                "or_ci_low": np.nan,
                "or_ci_high": np.nan,
            }
        )
    return pd.DataFrame(rows)


def extract_binary_table(
    res,
    model_id: str,
    rq_scope: str,
    model_type: str,
    group_col: str,
) -> pd.DataFrame:
    """Extract tidy log-odds and Odds Ratio table from Binomial GEE or clustered Logit."""
    ci = res.conf_int()
    rows = []
    for term in res.params.index:
        est = float(res.params[term])
        se = float(res.bse[term])
        z_val = float(res.tvalues[term])
        p_val = float(res.pvalues[term])
        lo = float(ci.loc[term, 0])
        hi = float(ci.loc[term, 1])
        rows.append(
            {
                "model_id": model_id,
                "rq_scope": rq_scope,
                "model_type": model_type,
                "group_var": group_col,
                "outcome": "is_blunder",
                "term": term,
                "estimate": est,
                "std_err": se,
                "stat": z_val,
                "p_value": p_val,
                "ci_low": lo,
                "ci_high": hi,
                "odds_ratio": float(np.exp(est)),
                "or_ci_low": float(np.exp(lo)),
                "or_ci_high": float(np.exp(hi)),
            }
        )
    return pd.DataFrame(rows)


def compute_mixedlm_diagnostics(
    res,
    df: pd.DataFrame,
    model_id: str,
    group_col: str,
    optimizer: str,
) -> dict:
    """Compute ICC, Nakagawa marginal/conditional R2, and residual diagnostics."""
    var_re = float(res.cov_re.iloc[0, 0])
    var_resid = float(res.scale)
    icc = var_re / (var_re + var_resid) if (var_re + var_resid) > 0 else np.nan

    # Fixed-effects linear predictor variance (Nakagawa & Schielzeth, 2013)
    fe_pred = np.asarray(res.model.exog @ res.fe_params.to_numpy(dtype="float64"))
    var_fixed = float(np.var(fe_pred, ddof=0))
    total_var = var_fixed + var_re + var_resid
    r2_marginal = var_fixed / total_var if total_var > 0 else np.nan
    r2_conditional = (var_fixed + var_re) / total_var if total_var > 0 else np.nan

    resid = np.asarray(res.resid, dtype="float64")
    # Q-Q normality correlation on deterministic 50k subsample for speed
    rng = np.random.default_rng(2010)
    idx = rng.choice(len(resid), size=min(50_000, len(resid)), replace=False)
    sample_r = np.sort(resid[idx])
    probs = (np.arange(1, len(sample_r) + 1) - 0.5) / len(sample_r)
    theo_q = stats.norm.ppf(probs)
    qq_r = float(np.corrcoef(theo_q, sample_r)[0, 1])

    k_params = len(res.fe_params) + 2
    n_obs = int(res.nobs)
    llf = float(res.llf)
    aic = float(-2.0 * llf + 2.0 * k_params)
    bic = float(-2.0 * llf + np.log(n_obs) * k_params)

    return {
        "section": "model_fit",
        "model_id": model_id,
        "group_var": group_col,
        "term": "",
        "n_obs": n_obs,
        "n_groups": int(df[group_col].nunique()),
        "converged": bool(res.converged),
        "optimizer": optimizer,
        "var_fixed": round(var_fixed, 8),
        "var_random_intercept": round(var_re, 8),
        "var_residual": round(var_resid, 8),
        "icc": round(icc, 6),
        "marginal_r2": round(r2_marginal, 6),
        "conditional_r2": round(r2_conditional, 6),
        "log_lik": round(llf, 2),
        "aic": round(aic, 2),
        "bic": round(bic, 2),
        "resid_mean": round(float(np.mean(resid)), 6),
        "resid_std": round(float(np.std(resid, ddof=0)), 6),
        "resid_skew": round(float(stats.skew(resid)), 4),
        "resid_kurtosis": round(float(stats.kurtosis(resid)), 4),
        "qq_norm_corr": round(qq_r, 6),
        "vif": np.nan,
        "note": "",
    }


def compute_vif_rows(df: pd.DataFrame, model_id: str, feature_cols: list[str]) -> list[dict]:
    """Compute Variance Inflation Factors on main-effects design matrix."""
    X = df[feature_cols].astype("float64").copy()
    X = sm.add_constant(X, has_constant="add")
    mat = X.to_numpy(dtype="float64")
    rows = []
    for idx, col in enumerate(X.columns):
        if col == "const":
            continue
        vif_val = float(variance_inflation_factor(mat, idx))
        rows.append(
            {
                "section": "vif_check",
                "model_id": model_id,
                "group_var": "",
                "term": col,
                "n_obs": len(df),
                "n_groups": np.nan,
                "converged": True,
                "optimizer": "",
                "var_fixed": np.nan,
                "var_random_intercept": np.nan,
                "var_residual": np.nan,
                "icc": np.nan,
                "marginal_r2": np.nan,
                "conditional_r2": np.nan,
                "log_lik": np.nan,
                "aic": np.nan,
                "bic": np.nan,
                "resid_mean": np.nan,
                "resid_std": np.nan,
                "resid_skew": np.nan,
                "resid_kurtosis": np.nan,
                "qq_norm_corr": np.nan,
                "vif": round(vif_val, 4),
                "note": "PASS (VIF < 5)" if vif_val < 5.0 else "WARNING (VIF >= 5)",
            }
        )
    return rows


def predict_marginal_1b(
    res_1b,
    res_logit,
    df: pd.DataFrame,
    grid_rows: list[dict],
) -> pd.DataFrame:
    """Compute marginal predicted delta_WP & blunder probability with 95% CIs at sample means."""
    # Hold non-focal covariates at sample means / modal reference levels
    base = {
        "consecutive_game_count": float(df["consecutive_game_count"].mean()),
        "prior_loss_streak": float(df["prior_loss_streak"].mean()),
        "z_legal_moves": 0.0,
        "z_log_time_spent": 0.0,
        "z_player_rating": 0.0,
        "perf_type": "blitz",
        "is_berserk_int": 0,
        "time_of_day": "afternoon",
    }
    grid_df = pd.DataFrame([{**base, **row} for row in grid_rows])

    # Fixed-effect design matrix via patsy from res_1b.model.data.design_info
    design_info = res_1b.model.data.design_info
    import patsy

    X = np.asarray(patsy.build_design_matrices([design_info], grid_df)[0], dtype="float64")
    fe_beta = res_1b.fe_params.to_numpy(dtype="float64")
    k_fe = len(fe_beta)
    fe_cov = res_1b.cov_params().iloc[:k_fe, :k_fe].to_numpy(dtype="float64")

    pred_wp = X @ fe_beta
    se_wp = np.sqrt(np.einsum("ij,jk,ik->i", X, fe_cov, X))
    grid_df["pred_delta_wp"] = pred_wp
    grid_df["ci_low_wp"] = pred_wp - 1.96 * se_wp
    grid_df["ci_high_wp"] = pred_wp + 1.96 * se_wp

    # Binary blunder probability + delta-method / link-scale 95% CI from player-clustered Logit
    logit_info = res_logit.model.data.design_info
    Xl = np.asarray(patsy.build_design_matrices([logit_info], grid_df)[0], dtype="float64")
    b_l = res_logit.params.to_numpy(dtype="float64")
    cov_l = res_logit.cov_params().to_numpy(dtype="float64")
    eta = Xl @ b_l
    se_eta = np.sqrt(np.einsum("ij,jk,ik->i", Xl, cov_l, Xl))
    grid_df["pred_blunder_prob"] = 1.0 / (1.0 + np.exp(-eta))
    grid_df["prob_ci_low"] = 1.0 / (1.0 + np.exp(-(eta - 1.96 * se_eta)))
    grid_df["prob_ci_high"] = 1.0 / (1.0 + np.exp(-(eta + 1.96 * se_eta)))
    return grid_df


def plot_defensive_asymmetry(res_1b, res_logit, df: pd.DataFrame, out_path: Path) -> None:
    """Plot marginal predicted delta_WP and blunder probability across posture & color x Zeitnot."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.08)
    palette = {0: "#2b6cb0", 1: "#c53030"}
    labels = {0: "Normal Time (>30s)", 1: "Zeitnot (<=30s)"}

    posture_order = ["defending", "equal", "initiative"]
    posture_labels = [
        "Defending\n(<= -100 cp)",
        "Equal\n(-100 to +100 cp)",
        "Initiative\n(>= +100 cp)",
    ]
    posture_grid = predict_marginal_1b(
        res_1b,
        res_logit,
        df,
        [
            {"board_posture": p, "is_zeitnot_30s": z, "is_black": 0}
            for p in posture_order
            for z in (0, 1)
        ],
    )

    color_grid = predict_marginal_1b(
        res_1b,
        res_logit,
        df,
        [
            {"board_posture": "equal", "is_zeitnot_30s": z, "is_black": b}
            for b in (0, 1)
            for z in (0, 1)
        ],
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=300)
    x_post = np.arange(len(posture_order))
    x_col = np.arange(2)
    offset = 0.11

    def draw_panel(ax, grid_df, index_col, order, x_vals, x_labels, y_col, lo_col, hi_col, fmt_str, scale, marker, ylabel, title):
        y_max_seen = 0.0
        for z in (0, 1):
            sub = grid_df[grid_df["is_zeitnot_30s"] == z].set_index(index_col).loc[order]
            xpos = x_vals + (-offset if z == 0 else offset)
            y = scale * sub[y_col].to_numpy()
            lo = scale * sub[lo_col].to_numpy()
            hi = scale * sub[hi_col].to_numpy()
            y_max_seen = max(y_max_seen, float(np.max(hi)))
            yerr = np.vstack([y - lo, hi - y])
            ax.errorbar(
                xpos,
                y,
                yerr=yerr,
                fmt=f"{marker}-",
                capsize=5,
                lw=2.2,
                ms=7,
                color=palette[z],
                label=labels[z],
            )
            for xi, yi, hii in zip(xpos, y, hi):
                ax.annotate(
                    fmt_str.format(yi),
                    (xi, hii),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="semibold",
                    color=palette[z],
                )
        ax.set_xticks(x_vals)
        ax.set_xticklabels(x_labels)
        ax.set_xlim(x_vals[0] - 0.45, x_vals[-1] + 0.45)
        ax.set_ylim(bottom=0, top=y_max_seen * 1.18)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold", pad=10)

    draw_panel(
        axes[0, 0], posture_grid, "board_posture", posture_order, x_post, posture_labels,
        "pred_delta_wp", "ci_low_wp", "ci_high_wp", "{:.4f}", 1.0, "o",
        "Predicted Decision Error (delta_WP)", "A. Continuous Error (MixedLM): Posture x Zeitnot",
    )
    draw_panel(
        axes[0, 1], color_grid, "is_black", [0, 1], x_col,
        ["White\n(First Mover)", "Black\n(Second Mover)"],
        "pred_delta_wp", "ci_low_wp", "ci_high_wp", "{:.4f}", 1.0, "o",
        "Predicted Decision Error (delta_WP)", "B. Continuous Error (MixedLM): Color x Zeitnot",
    )
    draw_panel(
        axes[1, 0], posture_grid, "board_posture", posture_order, x_post, posture_labels,
        "pred_blunder_prob", "prob_ci_low", "prob_ci_high", "{:.2f}%", 100.0, "s",
        "Predicted Blunder Probability (%)", "C. Blunder Probability (Logit): Posture x Zeitnot",
    )
    draw_panel(
        axes[1, 1], color_grid, "is_black", [0, 1], x_col,
        ["White\n(First Mover)", "Black\n(Second Mover)"],
        "pred_blunder_prob", "prob_ci_low", "prob_ci_high", "{:.2f}%", 100.0, "s",
        "Predicted Blunder Probability (%)", "D. Blunder Probability (Logit): Color x Zeitnot",
    )

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=2,
        frameon=True,
        fontsize=11,
    )
    fig.suptitle(
        "RQ3 Defensive Asymmetry Under Severe Time Pressure (Marginal Predictions with 95% CIs)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.01,
        "Covariates held at sample means (Blitz, non-Berserk, Afternoon; Equal board for Color panels, White for Posture panels). N = 418,631 focal moves across 323 players.",
        ha="center",
        fontsize=9.5,
        color="#4a5568",
    )
    plt.tight_layout(rect=[0.0, 0.03, 1.0, 0.90], w_pad=2.5, h_pad=2.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_residual_qq(res_1a, res_1b, out_path: Path) -> None:
    """Save residual Q-Q and residual-vs-fitted diagnostic plots for Models 1A and 1B."""
    sns.set_theme(style="whitegrid", context="notebook")
    rng = np.random.default_rng(2010)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)

    for ax, (title, res) in zip(
        axes,
        [("Model 1A (RQ1 MixedLM)", res_1a), ("Model 1B (RQ3 MixedLM)", res_1b)],
    ):
        resid = np.asarray(res.resid, dtype="float64")
        idx = rng.choice(len(resid), size=min(20_000, len(resid)), replace=False)
        sample_r = np.sort(resid[idx])
        probs = (np.arange(1, len(sample_r) + 1) - 0.5) / len(sample_r)
        theo_q = stats.norm.ppf(probs)
        slope, intercept = np.polyfit(theo_q, sample_r, 1)
        ax.scatter(theo_q, sample_r, s=4, alpha=0.35, color="#2b6cb0")
        ax.plot(theo_q, slope * theo_q + intercept, color="#c53030", lw=1.8, linestyle="--")
        ax.set_title(f"{title} — Residual Q-Q Plot", fontweight="bold")
        ax.set_xlabel("Theoretical Normal Quantiles")
        ax.set_ylabel("Observed Residual Quantiles")

    fig.suptitle(
        "MixedLM Residual Normality Diagnostics (Right-Skewed Tail Justifies Binary Logit/GEE Sensitivity)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Task #15: Hierarchical mixed-effects models (RQ1 & RQ3 Defense)."
    )
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--results-out", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--diagnostics-out", type=Path, default=DEFAULT_DIAG_CSV)
    parser.add_argument("--figure-out", type=Path, default=DEFAULT_FIG_MAIN)
    parser.add_argument("--qq-figure-out", type=Path, default=DEFAULT_FIG_QQ)
    args = parser.parse_args()

    input_path = resolve_input_path(args.input)
    k, blunder_cutoff = load_math_constants(args.config)
    df = prepare_modeling_frame(input_path, k=k, blunder_cutoff=blunder_cutoff)
    print(
        f"Loaded {len(df):,} moves | {df['game_id'].nunique():,} games | "
        f"{df['focal_player_id'].nunique():,} focal players from {input_path}"
    )

    # Formulas
    formula_null = "win_prob_loss ~ 1"
    formula_1a = (
        "win_prob_loss ~ z_log_clock_prev * z_log_time_spent * z_legal_moves "
        "+ z_player_rating + rating_diff + C(perf_type, Treatment(reference='blitz')) "
        "+ has_increment + is_berserk_int"
    )
    formula_1b_30s = (
        "win_prob_loss ~ is_zeitnot_30s * C(board_posture, Treatment(reference='equal')) "
        "+ is_zeitnot_30s * is_black + consecutive_game_count + prior_loss_streak "
        "+ z_legal_moves + z_log_time_spent + z_player_rating "
        "+ C(perf_type, Treatment(reference='blitz')) + is_berserk_int "
        "+ C(time_of_day, Treatment(reference='afternoon'))"
    )
    formula_1b_15pct = formula_1b_30s.replace("is_zeitnot_30s", "is_zeitnot_15pct")
    formula_1c_30s = formula_1b_30s.replace("win_prob_loss ~", "is_blunder ~")
    formula_1c_15pct = formula_1b_15pct.replace("win_prob_loss ~", "is_blunder ~")

    result_tables: list[pd.DataFrame] = []
    diag_rows: list[dict] = []

    # 0. Null models for unconditional Player & Game ICC
    print("Fitting unconditional null MixedLM models (player & game ICC)...")
    res_null_p, opt_np = fit_mixedlm_robust(formula_null, df, "focal_player_id")
    diag_rows.append(
        compute_mixedlm_diagnostics(res_null_p, df, "Null_player", "focal_player_id", opt_np)
    )
    res_null_g, opt_ng = fit_mixedlm_robust(formula_null, df, "game_id")
    diag_rows.append(
        compute_mixedlm_diagnostics(res_null_g, df, "Null_game", "game_id", opt_ng)
    )

    # 1A. RQ1 MixedLM (player-grouped primary + game-grouped robustness)
    print("Fitting Model 1A (RQ1 Time x Thinking x Complexity) — player & game grouped...")
    res_1a_p, opt_1ap = fit_mixedlm_robust(formula_1a, df, "focal_player_id")
    result_tables.append(extract_mixedlm_table(res_1a_p, "Model_1A_player", "RQ1", "focal_player_id"))
    diag_rows.append(
        compute_mixedlm_diagnostics(res_1a_p, df, "Model_1A_player", "focal_player_id", opt_1ap)
    )

    res_1a_g, opt_1ag = fit_mixedlm_robust(formula_1a, df, "game_id")
    result_tables.append(extract_mixedlm_table(res_1a_g, "Model_1A_game", "RQ1_nested_check", "game_id"))
    diag_rows.append(
        compute_mixedlm_diagnostics(res_1a_g, df, "Model_1A_game", "game_id", opt_1ag)
    )

    # 1B. RQ3 MixedLM (player-grouped primary + game-grouped check + relative 15% sensitivity)
    print("Fitting Model 1B (RQ3 Defense & Tilt) — player, game & relative-15% checks...")
    res_1b_p, opt_1bp = fit_mixedlm_robust(formula_1b_30s, df, "focal_player_id")
    result_tables.append(extract_mixedlm_table(res_1b_p, "Model_1B_player", "RQ3", "focal_player_id"))
    diag_rows.append(
        compute_mixedlm_diagnostics(res_1b_p, df, "Model_1B_player", "focal_player_id", opt_1bp)
    )

    res_1b_g, opt_1bg = fit_mixedlm_robust(formula_1b_30s, df, "game_id")
    result_tables.append(extract_mixedlm_table(res_1b_g, "Model_1B_game", "RQ3_nested_check", "game_id"))
    diag_rows.append(
        compute_mixedlm_diagnostics(res_1b_g, df, "Model_1B_game", "game_id", opt_1bg)
    )

    res_1b_rel, opt_1br = fit_mixedlm_robust(formula_1b_15pct, df, "focal_player_id")
    result_tables.append(
        extract_mixedlm_table(res_1b_rel, "Model_1B_rel15_player", "RQ3_rel15_sensitivity", "focal_player_id")
    )
    diag_rows.append(
        compute_mixedlm_diagnostics(
            res_1b_rel, df, "Model_1B_rel15_player", "focal_player_id", opt_1br
        )
    )

    # 1C. Binary Blunder Sensitivity: Player-Grouped Exchangeable Binomial GEE + Player-Clustered Logit
    print("Fitting Model 1C (Binary Blunder GEE & Player-Clustered Logit)...", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gee_1c = smf.gee(
            formula_1c_30s,
            groups="focal_player_id",
            data=df,
            family=sm.families.Binomial(),
            cov_struct=sm.cov_struct.Exchangeable(),
        ).fit(maxiter=60)
    result_tables.append(
        extract_binary_table(
            gee_1c,
            "Model_1C_gee_player",
            "RQ3_binary_gee",
            "GEE Binomial (Exchangeable)",
            "focal_player_id",
        )
    )
    diag_rows.append(
        {
            "section": "model_fit",
            "model_id": "Model_1C_gee_player",
            "group_var": "focal_player_id",
            "term": "",
            "n_obs": int(gee_1c.nobs),
            "n_groups": int(df["focal_player_id"].nunique()),
            "converged": bool(gee_1c.converged),
            "optimizer": "IRLS",
            "var_fixed": np.nan,
            "var_random_intercept": np.nan,
            "var_residual": np.nan,
            "icc": round(float(gee_1c.cov_struct.dep_params), 6),
            "marginal_r2": np.nan,
            "conditional_r2": np.nan,
            "log_lik": np.nan,
            "aic": np.nan,
            "bic": np.nan,
            "resid_mean": np.nan,
            "resid_std": np.nan,
            "resid_skew": np.nan,
            "resid_kurtosis": np.nan,
            "qq_norm_corr": np.nan,
            "vif": np.nan,
            "note": "icc column reports GEE Exchangeable within-player correlation alpha",
        }
    )

    logit_1c_30s = smf.logit(formula_1c_30s, data=df).fit(
        disp=False,
        cov_type="cluster",
        cov_kwds={"groups": df["focal_player_id"]},
    )
    result_tables.append(
        extract_binary_table(
            logit_1c_30s,
            "Model_1C_logit_player",
            "RQ3_binary_logit",
            "Logit (Player-Clustered SE)",
            "focal_player_id",
        )
    )
    diag_rows.append(
        {
            "section": "model_fit",
            "model_id": "Model_1C_logit_player",
            "group_var": "focal_player_id",
            "term": "",
            "n_obs": int(logit_1c_30s.nobs),
            "n_groups": int(df["focal_player_id"].nunique()),
            "converged": bool(logit_1c_30s.mle_retvals.get("converged", True)),
            "optimizer": "newton",
            "var_fixed": np.nan,
            "var_random_intercept": np.nan,
            "var_residual": np.nan,
            "icc": np.nan,
            "marginal_r2": round(float(logit_1c_30s.prsquared), 6),
            "conditional_r2": np.nan,
            "log_lik": round(float(logit_1c_30s.llf), 2),
            "aic": round(float(logit_1c_30s.aic), 2),
            "bic": round(float(logit_1c_30s.bic), 2),
            "resid_mean": np.nan,
            "resid_std": np.nan,
            "resid_skew": np.nan,
            "resid_kurtosis": np.nan,
            "qq_norm_corr": np.nan,
            "vif": np.nan,
            "note": "marginal_r2 column reports McFadden pseudo-R2",
        }
    )

    logit_1c_rel = smf.logit(formula_1c_15pct, data=df).fit(
        disp=False,
        cov_type="cluster",
        cov_kwds={"groups": df["focal_player_id"]},
    )
    result_tables.append(
        extract_binary_table(
            logit_1c_rel,
            "Model_1C_logit_rel15_player",
            "RQ3_binary_rel15",
            "Logit (Player-Clustered SE)",
            "focal_player_id",
        )
    )
    diag_rows.append(
        {
            "section": "model_fit",
            "model_id": "Model_1C_logit_rel15_player",
            "group_var": "focal_player_id",
            "term": "",
            "n_obs": int(logit_1c_rel.nobs),
            "n_groups": int(df["focal_player_id"].nunique()),
            "converged": bool(logit_1c_rel.mle_retvals.get("converged", True)),
            "optimizer": "newton",
            "var_fixed": np.nan,
            "var_random_intercept": np.nan,
            "var_residual": np.nan,
            "icc": np.nan,
            "marginal_r2": round(float(logit_1c_rel.prsquared), 6),
            "conditional_r2": np.nan,
            "log_lik": round(float(logit_1c_rel.llf), 2),
            "aic": round(float(logit_1c_rel.aic), 2),
            "bic": round(float(logit_1c_rel.bic), 2),
            "resid_mean": np.nan,
            "resid_std": np.nan,
            "resid_skew": np.nan,
            "resid_kurtosis": np.nan,
            "qq_norm_corr": np.nan,
            "vif": np.nan,
            "note": "marginal_r2 column reports McFadden pseudo-R2 (relative 15% clock cutoff)",
        }
    )

    # VIF checks on main effects for Model 1A and Model 1B
    print("Computing VIF multicollinearity checks...")
    vif_df = df.copy()
    vif_df["is_rapid"] = df["perf_type"].eq("rapid").astype("int64")
    vif_df["posture_defending"] = df["board_posture"].eq("defending").astype("int64")
    vif_df["posture_initiative"] = df["board_posture"].eq("initiative").astype("int64")
    vif_df["tod_morning"] = df["time_of_day"].eq("morning").astype("int64")
    vif_df["tod_evening"] = df["time_of_day"].eq("evening").astype("int64")
    vif_df["tod_night"] = df["time_of_day"].eq("night").astype("int64")

    diag_rows.extend(
        compute_vif_rows(
            vif_df,
            "Model_1A",
            [
                "z_log_clock_prev",
                "z_log_time_spent",
                "z_legal_moves",
                "z_player_rating",
                "rating_diff",
                "is_rapid",
                "has_increment",
                "is_berserk_int",
            ],
        )
    )
    diag_rows.extend(
        compute_vif_rows(
            vif_df,
            "Model_1B",
            [
                "is_zeitnot_30s",
                "posture_defending",
                "posture_initiative",
                "is_black",
                "consecutive_game_count",
                "prior_loss_streak",
                "z_legal_moves",
                "z_log_time_spent",
                "z_player_rating",
                "is_rapid",
                "is_berserk_int",
                "tod_morning",
                "tod_evening",
                "tod_night",
            ],
        )
    )

    # Save tables
    results_all = pd.concat(result_tables, ignore_index=True)
    diag_all = pd.DataFrame(diag_rows)

    args.results_out.parent.mkdir(parents=True, exist_ok=True)
    args.diagnostics_out.parent.mkdir(parents=True, exist_ok=True)
    results_all.to_csv(args.results_out, index=False)
    diag_all.to_csv(args.diagnostics_out, index=False)

    # Generate figures
    print("Rendering marginal defensive-asymmetry & residual Q-Q figures...")
    plot_defensive_asymmetry(res_1b_p, logit_1c_30s, df, args.figure_out)
    plot_residual_qq(res_1a_p, res_1b_p, args.qq_figure_out)

    max_vif = diag_all.loc[diag_all["section"] == "vif_check", "vif"].max()
    all_conv = diag_all.loc[diag_all["section"] == "model_fit", "converged"].all()
    print(f"Saved results:     {args.results_out} ({len(results_all)} rows)")
    print(f"Saved diagnostics: {args.diagnostics_out} ({len(diag_all)} rows)")
    print(f"Saved figures:     {args.figure_out}, {args.qq_figure_out}")
    print(f"All models converged: {all_conv} | Max VIF: {max_vif:.3f}")


if __name__ == "__main__":
    main()
