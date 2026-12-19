#!/usr/bin/env python3
"""
Phase 3 - Task #16 (Python): Cox proportional hazards survival analysis
(RQ3 Tilt & Complexity).

Time scale: ply. Event: the focal player's first blunder (delta_WP >= 0.20).
Games without a blunder are right-censored at their last observed focal move.

Steps
  1. Game-level Kaplan-Meier curves of time to first blunder, stratified by
     consecutive_game_group (1 / 2-3 / 4+) and prior_loss_streak_group
     (0 / 1 / 2+), each with a multivariate log-rank test.
  2. Time-varying counting-process Cox model (CoxTimeVaryingFitter,
     strata=perf_type) on consecutive_game_count, prior_loss_streak,
     z_legal_moves, z_log_clock_prev, is_defending, is_black,
     z_player_rating and is_berserk. The same partial likelihood is refitted
     with CoxPHFitter(entry_col='ply_start', cluster_col='focal_player_id')
     to get player-clustered robust (Lin-Wei) standard errors, because
     lifelines does not implement robust errors for CoxTimeVaryingFitter.
     A game-level CoxPHFitter on time-fixed covariates, clustered by player,
     gives a Concordance index (C-index).
  3. Proportional hazards check with scaled Schoenfeld residual tests
     (rank-transformed time). If any covariate violates PH at p < 0.05, a
     sensitivity model adds covariate x log(ply) interactions.
  4. Exports hazard ratios, diagnostics, KM plot and HR forest plot.

Outputs
  - reports/tables/cox_results.csv
  - reports/tables/cox_ph_diagnostics.csv
  - reports/figures/fig_km_tilt_survival.png
  - reports/figures/fig_cox_forest_hr.png

Run from repo root:
    python -m src.phase3_inference_py.02_cox_survival
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, CoxTimeVaryingFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "survival_first_blunder.parquet"
TABLES = PROJECT_ROOT / "reports" / "tables"
FIGURES = PROJECT_ROOT / "reports" / "figures"

KEYS = ["game_id", "focal_player_id"]
TV_COVARIATES = [
    "consecutive_game_count",
    "prior_loss_streak",
    "z_legal_moves",
    "z_log_clock_prev",
    "is_defending",
    "is_black",
    "z_player_rating",
    "is_berserk",
]
GAME_COVARIATES = [
    "consecutive_game_count",
    "prior_loss_streak",
    "is_black",
    "z_player_rating",
    "is_berserk",
]
LABELS = {
    "consecutive_game_count": "Consecutive game count (+1 game)",
    "prior_loss_streak": "Prior loss streak (+1 loss)",
    "z_legal_moves": "Legal moves (+1 SD)",
    "z_log_clock_prev": "log pre-move clock (+1 SD)",
    "is_defending": "Defending (eval <= -100 cp)",
    "is_black": "Playing Black",
    "z_player_rating": "Player rating (+1 SD)",
    "is_berserk": "Berserk",
}
PH_ALPHA = 0.05


def zscore(series: pd.Series) -> pd.Series:
    """Standardize to mean 0 and SD 1 (population SD, as in Task #15)."""
    values = series.astype("float64")
    return (values - values.mean()) / values.std(ddof=0)


def load_panel(path: Path) -> pd.DataFrame:
    """Read the Task #14 start-stop panel, validate it and add model columns."""
    panel = pd.read_parquet(path, engine="pyarrow")
    required = {*KEYS, "ply_start", "ply_stop", "event", "perf_type",
                "legal_moves_count", "clock_prev_sec", "is_defending", "is_black",
                "player_rating", "is_berserk", "consecutive_game_count",
                "prior_loss_streak", "consecutive_game_group", "prior_loss_streak_group"}
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f"Missing survival-panel columns: {sorted(missing)}")
    if panel[list(required)].isna().any().any():
        raise ValueError("Survival panel has missing values in required columns")
    if panel["ply_start"].ge(panel["ply_stop"]).any():
        raise ValueError("Found nonpositive intervals")
    if panel.groupby("game_id")["event"].sum().gt(1).any():
        raise ValueError("A game has more than one event")
    last = panel.groupby("game_id")["ply_stop"].transform("max")
    if panel.loc[panel["event"].eq(1), "ply_stop"].ne(last[panel["event"].eq(1)]).any():
        raise ValueError("An event is not the last interval of its game")

    panel = panel.sort_values(["game_id", "ply_stop"], ignore_index=True)
    for col in ["is_defending", "is_black", "is_berserk"]:
        panel[col] = panel[col].astype("int64")
    panel["event"] = panel["event"].astype("int64")
    panel["z_legal_moves"] = zscore(panel["legal_moves_count"])
    panel["z_log_clock_prev"] = zscore(np.log1p(panel["clock_prev_sec"]))
    panel["z_player_rating"] = zscore(panel["player_rating"])
    return panel


def game_level(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per game: plies to first blunder (or censoring) and fixed covariates."""
    first = ["focal_player_id", "perf_type", "rating_tier", "consecutive_game_count",
             "prior_loss_streak", "consecutive_game_group", "prior_loss_streak_group",
             "is_black", "player_rating", "is_berserk"]
    games = panel.groupby("game_id", sort=False).agg(
        **{c: (c, "first") for c in first},
        duration=("ply_stop", "max"),
        entry=("ply_start", "min"),
        event=("event", "max"),
    ).reset_index()
    games["z_player_rating"] = zscore(games["player_rating"])
    return games


def km_and_logrank(games: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Fit KM curves per group and run a multivariate log-rank test per factor."""
    curves, rows = {}, []
    for factor, title in [("consecutive_game_group", "Consecutive game in session"),
                          ("prior_loss_streak_group", "Prior loss streak")]:
        levels = [lvl for lvl in games[factor].cat.categories if (games[factor] == lvl).any()]
        fits = []
        for lvl in levels:
            sub = games[games[factor] == lvl]
            kmf = KaplanMeierFitter(label=f"{lvl} (n={len(sub):,})")
            kmf.fit(sub["duration"], sub["event"], entry=sub["entry"])
            fits.append((lvl, kmf, len(sub), int(sub["event"].sum())))
            rows.append({
                "section": "kaplan_meier", "test": factor, "term": str(lvl),
                "statistic": float(kmf.median_survival_time_), "df": np.nan,
                "p_value": np.nan, "n": len(sub), "events": int(sub["event"].sum()),
                "note": "median plies to first blunder",
            })
        lr = multivariate_logrank_test(games["duration"], games[factor].astype(str), games["event"])
        rows.append({
            "section": "logrank", "test": factor, "term": "multivariate",
            "statistic": float(lr.test_statistic), "df": len(levels) - 1,
            "p_value": float(lr.p_value), "n": len(games), "events": int(games["event"].sum()),
            "note": "multivariate log-rank test across groups",
        })
        curves[factor] = (title, fits)
    return curves, rows


def tidy_rows(label: str, se_type: str, terms, coef, se) -> list[dict]:
    """Hazard-ratio rows from coefficients and standard errors (Wald 95% CI)."""
    coef = np.asarray(coef, dtype=float)
    se = np.asarray(se, dtype=float)
    z = coef / se
    p = 2 * stats.norm.sf(np.abs(z))
    out = []
    for i, term in enumerate(terms):
        out.append({
            "model": label, "se_type": se_type, "term": term,
            "label": LABELS.get(term, term),
            "coef": coef[i], "se": se[i], "hazard_ratio": np.exp(coef[i]),
            "hr_ci_lower": np.exp(coef[i] - 1.959964 * se[i]),
            "hr_ci_upper": np.exp(coef[i] + 1.959964 * se[i]),
            "z": z[i], "p_value": p[i],
        })
    return out


def counting_process_residuals(data: pd.DataFrame, covs: list[str], beta: np.ndarray,
                               strata_col: str = "perf_type"):
    """Score and Schoenfeld residuals for a stratified start-stop Cox model.

    Uses the Breslow form of the residuals at the fitted (Efron) coefficients.
    The ply scale has few distinct event times, so looping over them is cheap.
    Returns (score residuals per row, Schoenfeld residuals per event row,
    event times for those rows).
    """
    X = data[covs].to_numpy(dtype="float64")
    start = data["ply_start"].to_numpy()
    stop = data["ply_stop"].to_numpy()
    event = data["event"].to_numpy().astype(bool)
    strata = data[strata_col].to_numpy()
    eta = X @ beta
    w = np.exp(eta - eta.max())
    score = np.zeros_like(X)
    sch_rows, sch_resid, sch_time = [], [], []
    for s in np.unique(strata):
        in_s = strata == s
        for t in np.unique(stop[in_s & event]):
            risk = in_s & (start < t) & (stop >= t)
            ev_t = in_s & event & (stop == t)
            wr = w[risk]
            s0 = wr.sum()
            xbar = (wr[:, None] * X[risk]).sum(0) / s0
            d = ev_t.sum()
            score[ev_t] += X[ev_t] - xbar
            score[risk] -= (wr * d / s0)[:, None] * (X[risk] - xbar)
            idx = np.flatnonzero(ev_t)
            sch_rows.append(idx)
            sch_resid.append(X[idx] - xbar)
            sch_time.append(np.full(len(idx), t))
    return score, np.vstack(sch_resid), np.concatenate(sch_time)


def clustered_se(score: np.ndarray, clusters: pd.Series, variance: np.ndarray) -> np.ndarray:
    """Lin-Wei sandwich SEs: V (sum_c U_c U_c') V with U_c the summed score residuals."""
    U = pd.DataFrame(score).groupby(clusters.to_numpy()).sum().to_numpy()
    sandwich = variance @ (U.T @ U) @ variance
    return np.sqrt(np.diag(sandwich))


def schoenfeld_test(resid: np.ndarray, times: np.ndarray, beta: np.ndarray,
                    variance: np.ndarray, terms, label: str) -> pd.DataFrame:
    """Grambsch-Therneau one-df test per covariate against rank(time).

    Same statistic as lifelines.statistics.proportional_hazard_test, but with
    model-based variance in the denominator.
    """
    d = len(times)
    scaled = d * resid @ variance + beta
    g = stats.rankdata(times)
    g = g - g.mean()
    T = (g[:, None] * scaled).sum(0) ** 2 / (d * np.diag(variance) * (g ** 2).sum())
    return pd.DataFrame({
        "section": "schoenfeld", "test": label, "term": list(terms),
        "statistic": T, "df": 1, "p_value": stats.chi2.sf(T, 1),
        "n": np.nan, "events": d, "note": "scaled Schoenfeld residuals vs rank(time)",
    })


def fit_time_varying(panel: pd.DataFrame, covs: list[str], label: str):
    """Fit a stratified counting-process Cox model and add player-clustered SEs."""
    cols = ["game_id", "ply_start", "ply_stop", "event", "perf_type", *covs]
    ctv = CoxTimeVaryingFitter()
    ctv.fit(panel[cols], id_col="game_id", event_col="event",
            start_col="ply_start", stop_col="ply_stop", strata=["perf_type"])
    order = [list(ctv.params_.index).index(c) for c in covs]
    beta = ctv.params_.to_numpy()[order]
    V = ctv.variance_matrix_.to_numpy()[np.ix_(order, order)]
    score, sch, sch_t = counting_process_residuals(panel, covs, beta)
    se_cl = clustered_se(score, panel["focal_player_id"], V)
    rows = [*tidy_rows(label, "model_based", covs, beta, np.sqrt(np.diag(V))),
            *tidy_rows(label, "player_clustered", covs, beta, se_cl)]
    ph = schoenfeld_test(sch, sch_t, beta, V, covs, label)
    return ctv, rows, ph


def time_varying_concordance(panel: pd.DataFrame, ctv) -> float:
    """Concordance for a time-varying model.

    At each event ply, each blundering game is compared with every other game
    still at risk in the same stratum, using the covariates in force at that
    ply. A pair is concordant when the blundering game has the higher risk score.
    """
    covs = list(ctv.params_.index)
    score = panel[covs].to_numpy(dtype="float64") @ ctv.params_.to_numpy()
    start, stop = panel["ply_start"].to_numpy(), panel["ply_stop"].to_numpy()
    event = panel["event"].to_numpy().astype(bool)
    strata = panel["perf_type"].to_numpy()
    concordant = pairs = 0.0
    for s in np.unique(strata):
        in_s = strata == s
        for t in np.unique(stop[in_s & event]):
            risk = in_s & (start < t) & (stop >= t)
            ev_t = risk & event & (stop == t)
            others = np.sort(score[risk & ~ev_t])
            if len(others) == 0:
                continue
            e = score[ev_t]
            lo = np.searchsorted(others, e, side="left")
            hi = np.searchsorted(others, e, side="right")
            concordant += (lo + 0.5 * (hi - lo)).sum()
            pairs += len(e) * len(others)
    return concordant / pairs


def fit_game_level(games: pd.DataFrame):
    """Game-level Cox model on time-fixed covariates, clustered by player."""
    cols = ["focal_player_id", "duration", "event", "perf_type", *GAME_COVARIATES]
    cph = CoxPHFitter()
    cph.fit(games[cols], duration_col="duration", event_col="event",
            strata=["perf_type"], cluster_col="focal_player_id")
    s = cph.summary
    rows = tidy_rows("game_level_cox", "player_clustered", s.index, s["coef"], s["se(coef)"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ph = proportional_hazard_test(cph, games[cols], time_transform="rank")
    ph = ph.summary.reset_index().rename(columns={"index": "term", "test_statistic": "statistic", "p": "p_value"})
    ph = ph[["term", "statistic", "p_value"]].assign(
        section="schoenfeld", test="game_level_cox", df=1, events=int(games["event"].sum()),
        note="lifelines proportional_hazard_test, rank(time)")
    return cph, rows, ph, cols


def plot_km(curves: dict, out_path: Path) -> None:
    """Two-panel KM survival curves for session fatigue and loss streak."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    palette = ["#2a6f97", "#e07a1f", "#b23a48"]
    for ax, (factor, (title, fits)) in zip(axes, curves.items()):
        for (lvl, kmf, n, ev), color in zip(fits, palette):
            kmf.plot_survival_function(ax=ax, ci_show=True, color=color, linewidth=1.8)
        ax.set_title(title)
        ax.set_xlabel("Ply (half-move)")
        ax.set_xlim(0, 120)
        ax.grid(alpha=0.3)
        ax.legend(title="Group", frameon=False)
    axes[0].set_ylabel("P(no blunder yet)")
    fig.suptitle("Kaplan-Meier time to first blunder (delta WP >= 0.20)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_forest(results: pd.DataFrame, out_path: Path) -> None:
    """Forest plot of hazard ratios with player-clustered 95% CIs."""
    r = results[results["model"].eq("time_varying_cox") & results["se_type"].eq("player_clustered")]
    r = r.set_index("term").loc[TV_COVARIATES[::-1]].reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = np.arange(len(r))
    colors = ["#b23a48" if lo > 1 else "#2a6f97" if hi < 1 else "#777777"
              for lo, hi in zip(r["hr_ci_lower"], r["hr_ci_upper"])]
    for yi, lo, hi, col in zip(y, r["hr_ci_lower"], r["hr_ci_upper"], colors):
        ax.plot([lo, hi], [yi, yi], color=col, linewidth=1.6)
        ax.plot([lo, lo], [yi - 0.12, yi + 0.12], color=col, linewidth=1.2)
        ax.plot([hi, hi], [yi - 0.12, yi + 0.12], color=col, linewidth=1.2)
    ax.scatter(r["hazard_ratio"], y, color=colors, zorder=3, s=36)
    ax.axvline(1, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y, r["label"])
    ax.set_xscale("log")
    ticks = [0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.25, 1.4]
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_xlabel("Hazard ratio of first blunder (log scale, 95% CI)")
    for yi, (hr, lo, hi) in enumerate(zip(r["hazard_ratio"], r["hr_ci_lower"], r["hr_ci_upper"])):
        ax.text(1.5, yi, f"{hr:.3f} [{lo:.3f}, {hi:.3f}]", va="center", fontsize=8)
    ax.set_xlim(0.6, 2.05)
    ax.set_title("Time-varying Cox model, stratified by perf_type\n(player-clustered robust SEs)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    panel = load_panel(args.input)
    games = game_level(panel)
    print(f"Panel: {len(panel):,} intervals, {games.shape[0]:,} games, "
          f"{panel['focal_player_id'].nunique():,} players, {int(games['event'].sum()):,} events")

    curves, diag = km_and_logrank(games)
    plot_km(curves, FIGURES / "fig_km_tilt_survival.png")

    ctv, results, sch_tv = fit_time_varying(panel, TV_COVARIATES, "time_varying_cox")
    cph_game, game_rows, sch_gl, gl_cols = fit_game_level(games)
    results += game_rows
    violators = sch_tv.loc[sch_tv["p_value"] < PH_ALPHA, "term"].tolist()
    print(f"PH violations (time-varying model, p < {PH_ALPHA}): {violators or 'none'}")

    # Console printout of lifelines' check_assumptions for the game-level model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cph_game.check_assumptions(games[gl_cols], p_value_threshold=PH_ALPHA, show_plots=False)

    sens = None
    if violators:
        sens_panel = panel.copy()
        log_t = np.log(sens_panel["ply_stop"].astype("float64"))
        log_t = log_t - log_t.mean()
        extra = []
        for v in violators:
            name = f"{v}_x_log_ply"
            sens_panel[name] = sens_panel[v] * log_t
            LABELS[name] = f"{LABELS.get(v, v)} x log(ply), centred"
            extra.append(name)
        sens, sens_rows, _ = fit_time_varying(sens_panel, [*TV_COVARIATES, *extra],
                                              "time_interaction_sensitivity")
        results += sens_rows

    results_df = pd.DataFrame(results)
    results_df.to_csv(TABLES / "cox_results.csv", index=False)

    n_ev = int(panel["event"].sum())
    fit_rows = []
    for name, m, n_obs in [("time_varying_cox", ctv, len(panel)),
                           ("game_level_cox", cph_game, len(games))] + (
                          [("time_interaction_sensitivity", sens, len(panel))] if sens else []):
        k = len(m.params_)
        fit_rows.append({"section": "model_fit", "test": name, "term": "log_partial_likelihood",
                         "statistic": m.log_likelihood_, "n": n_obs, "events": n_ev})
        fit_rows.append({"section": "model_fit", "test": name, "term": "partial_AIC",
                         "statistic": -2 * m.log_likelihood_ + 2 * k, "n": n_obs, "events": n_ev})
        lr = m.log_likelihood_ratio_test()
        fit_rows.append({"section": "model_fit", "test": name, "term": "likelihood_ratio_test",
                         "statistic": lr.test_statistic, "df": lr.degrees_freedom,
                         "p_value": lr.p_value, "n": n_obs, "events": n_ev})
    fit_rows.append({"section": "model_fit", "test": "game_level_cox", "term": "concordance_index",
                     "statistic": cph_game.concordance_index_, "n": len(games), "events": n_ev,
                     "note": "Harrell C-index, time-fixed covariates"})
    fit_rows.append({"section": "model_fit", "test": "time_varying_cox", "term": "concordance_index",
                     "statistic": time_varying_concordance(panel, ctv), "n": len(panel), "events": n_ev,
                     "note": "C-index of the risk score at each event ply vs games still at risk"})

    diag_df = pd.concat([pd.DataFrame(diag), sch_tv, sch_gl, pd.DataFrame(fit_rows)], ignore_index=True)
    diag_df.to_csv(TABLES / "cox_ph_diagnostics.csv", index=False)

    plot_forest(results_df, FIGURES / "fig_cox_forest_hr.png")

    pd.set_option("display.width", 200)
    print(results_df.round(4).to_string(index=False))
    print(diag_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
