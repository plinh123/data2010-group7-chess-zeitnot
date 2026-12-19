"""
src/phase3_inference_py/03_paired_wilcoxon.py
=============================================
Track 3 / Task 17 - Paired pre- vs. post-blunder thinking-time test
(scipy two-sided Wilcoxon Signed-Rank).

Input
-----
data/processed/paired_blunder_times.parquet   (one row = one valid blunder window)
    t_{k-1}  -> *_pre      thinking time / burn rate on the move BEFORE the blunder
    t_k      -> *_blunder  thinking time / burn rate on the blunder move
    t_{k+1}  -> *_post     thinking time / burn rate on the move AFTER the blunder

Tests (each run on BOTH time_spent_sec and burn_rate)
-----------------------------------------------------
    (a) pre     vs. blunder      d = blunder - pre
    (b) blunder vs. post         d = post    - blunder
    (c) pre     vs. post         d = post    - pre
    d > 0  <=>  the player spent MORE time / burned MORE clock at the later move.

Analysis levels
---------------
    PRIMARY      player-level medians (one row per player, ~321 players)  -> avoids pseudoreplication
    SENSITIVITY  player-level medians restricted to players with >= MIN_WINDOWS_SENS windows
    SENSITIVITY  player-level AND move-level using only 'disjoint' windows (see below)
    SENSITIVITY  move-level (one row per blunder window): overall, by rating_tier, by is_zeitnot_30s

Column semantics (from the Data Explore dictionary, sheet 00_prep_inference_panels.py)
-------------------------------------------------------------------------------------
    * A window is centred on a blunder (delta_WP >= 0.20) at ply k and uses the SAME player's moves at
      plies k-2, k, k+2 of one game. Blunders without a move on both sides (e.g. the game ends right after
      the blunder) have no window, so 'post' is only observed when the game went on.
    * time_spent_sec = clock before move - clock after move + effective increment (negatives set to 0);
      burn_rate = time_spent_sec / clock before move (0.5 s denominator if that clock is 0).
    * is_zeitnot_30s is evaluated AT THE BLUNDER move (clock before the blunder <= 30 s).
    * Windows of the same player and game share a move whenever their blunder plies are <= 4 apart
      (ply gap 2 shares two moves, gap 4 shares one). 'Disjoint' windows share no move with any other window.

Statistics reported per test
----------------------------
    Wilcoxon W+/W-, p-value, rank-biserial effect size r, median paired difference,
    Hodges-Lehmann (HL) pseudomedian with bootstrap 95% CI (seed = 2010),
    Holm-adjusted p-value (statsmodels.multipletests; family = analysis level x stratifier).

Outputs
-------
    reports/tables/wilcoxon_blunder_timing.csv
    reports/figures/fig_blunder_timing_shift.png

Run
---
    python -m src.phase3_inference_py.03_paired_wilcoxon
    python 03_paired_wilcoxon.py --input path/to/paired_blunder_times.parquet --n-boot 500   # quick test
"""
from __future__ import annotations

import argparse
import warnings
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: we only save figures, never show them
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
SEED = 2010                      # project-wide seed (config.yaml: random_seed)
ALPHA = 0.05
N_BOOT_DEFAULT = 2000            # bootstrap replicates for the HL confidence interval
HL_EXACT_LIMIT = 400             # n <= this: exact Walsh averages; above: Monte-Carlo pairs
HL_MC_PAIRS_POINT = 200_000      # Monte-Carlo pairs for the HL point estimate (large n)
HL_MC_PAIRS_BOOT = 20_000        # Monte-Carlo pairs inside each bootstrap replicate (large n)
MIN_WINDOWS_SENS = 5             # player-level sensitivity: keep players with >= this many windows
TIER_ORDER = ["1300-1599", "1600-1899", "1900-2199", "2200+"]

ROOT = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
DEFAULT_INPUT = ROOT / "data" / "processed" / "paired_blunder_times.parquet"
TABLE_OUT = ROOT / "reports" / "tables" / "wilcoxon_blunder_timing.csv"
FIG_OUT = ROOT / "reports" / "figures" / "fig_blunder_timing_shift.png"

METRICS = {"time_spent_sec": "Thinking time (s)", "burn_rate": "Burn rate (time / clock before move)"}
STAGES = ["pre", "blunder", "post"]
COMPARISONS = {  # name -> (earlier stage, later stage); difference is always later - earlier
    "a_pre_vs_blunder": ("pre", "blunder"),
    "b_blunder_vs_post": ("blunder", "post"),
    "c_pre_vs_post": ("pre", "post"),
}
COMP_LABELS = {
    "a_pre_vs_blunder": "(a) blunder - pre",
    "b_blunder_vs_post": "(b) post - blunder",
    "c_pre_vs_post": "(c) post - pre",
}

REQUIRED_COLS = (
    ["game_id", "focal_player_id", "blunder_ply", "rating_tier", "perf_type", "player_color",
     "is_zeitnot_30s", "player_n_windows"]
    + [f"{m}_{s}" for m in METRICS for s in STAGES]
)


# --------------------------------------------------------------------------------------
# 1. Loading + data audit
# --------------------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    """Load paired_blunder_times.parquet and fail loudly if the schema is not what Task 14 promised."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    df = pd.read_parquet(path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in {path}: {missing}")
    return df


def audit_data(df: pd.DataFrame) -> list[str]:
    """
    Run data-quality checks and print a report. Returns the list of issues found.

    Checks: nulls / inf / negatives, duplicate windows, burn_rate bounds, integer-valued times
    (-> ties and zero differences that Wilcoxon discards), overlapping windows (consecutive
    blunders by one player share moves), players with very few windows, consistency of the stored
    player-level medians, and players mixing blitz and rapid.
    """
    issues: list[str] = []
    num_cols = [f"{m}_{s}" for m in METRICS for s in STAGES]
    print("=" * 78 + "\nDATA AUDIT\n" + "=" * 78)
    print(f"rows = {len(df):,} | games = {df['game_id'].nunique():,} | players = {df['focal_player_id'].nunique():,}")

    # --- nulls / inf / negatives -------------------------------------------------------
    nulls = df[REQUIRED_COLS].isna().sum()
    nulls = nulls[nulls > 0]
    if len(nulls):
        issues.append(f"NULLS in required columns: {nulls.to_dict()} (rows with nulls are dropped pairwise per test)")
    n_inf = int(np.isinf(df[num_cols].to_numpy(dtype=float)).sum())
    if n_inf:
        issues.append(f"{n_inf} infinite values in time/burn-rate columns")
    neg = (df[num_cols] < 0).sum()
    neg = neg[neg > 0]
    if len(neg):
        issues.append(f"NEGATIVE values (should have been capped at 0 in Task 10): {neg.to_dict()}")

    # --- duplicates ----------------------------------------------------------------------
    n_dup = int(df.duplicated(["game_id", "focal_player_id", "blunder_ply"]).sum())
    if n_dup:
        issues.append(f"{n_dup} duplicated (game_id, focal_player_id, blunder_ply) windows")

    # --- burn_rate bounds ----------------------------------------------------------------
    for s in STAGES:
        col = f"burn_rate_{s}"
        n_gt1, n_eq1 = int((df[col] > 1).sum()), int((df[col] == 1).sum())
        if n_gt1:
            issues.append(f"{col}: {n_gt1} values > 1 (player spent more than the clock they had)")
        if n_eq1:
            issues.append(f"{col}: {n_eq1} values == 1.0 (whole remaining clock spent on one move - plausible but extreme)")

    # --- ties / zero differences ---------------------------------------------------------
    for m in METRICS:
        for name, (a, b) in COMPARISONS.items():
            d = df[f"{m}_{b}"] - df[f"{m}_{a}"]
            share = float((d == 0).mean())
            if share > 0.05:
                issues.append(f"{m} {name}: {share:.1%} of paired differences are exactly 0 "
                              "(integer-second clocks -> ties; scipy drops zeros with zero_method='wilcox')")
    if (df[[f"time_spent_sec_{s}" for s in STAGES]] % 1 == 0).all().all():
        issues.append("time_spent_sec is integer-valued (1-second clock resolution) -> many tied ranks; "
                      "p-values use the normal approximation")

    # --- overlapping windows -------------------------------------------------------------
    n_share = int((~flag_disjoint_windows(df)).sum())
    if n_share:
        issues.append(f"{n_share} windows ({n_share / len(df):.1%}) share at least one move with another window of the same "
                      "player and game (window = plies k-2, k, k+2, so blunders <= 4 plies apart overlap) -> observations "
                      "are reused. Move-level p-values are therefore anti-conservative; the player-level test is primary "
                      "and the 'disjoint_windows' rows are the robustness check.")

    # --- is_zeitnot_30s must agree with the clock (flag is evaluated at the blunder move) ------
    # The clock before the move is not in this table, but it equals time_spent / burn_rate (burn_rate > 0).
    ok = df["burn_rate_blunder"] > 0
    implied_clock = df.loc[ok, "time_spent_sec_blunder"] / df.loc[ok, "burn_rate_blunder"]
    flag = df.loc[ok, "is_zeitnot_30s"].astype(bool)
    n_bad = int(((implied_clock > 30.5) & flag).sum() + ((implied_clock < 29.5) & ~flag).sum())
    if n_bad:
        issues.append(f"{n_bad} windows where is_zeitnot_30s disagrees with the clock implied by time_spent / burn_rate")

    # --- players with few windows --------------------------------------------------------
    per_player = df.groupby("focal_player_id").size()
    for k in (5, 10):
        n_small = int((per_player < k).sum())
        if n_small:
            issues.append(f"{n_small} of {len(per_player)} players have < {k} blunder windows "
                          "(their player-level median is very noisy; see the 'min_windows' sensitivity rows)")

    # --- stored player_n_windows / player medians vs. recomputed ---------------------------
    stored_n = df.groupby("focal_player_id")["player_n_windows"].first()
    if not stored_n.equals(per_player.rename("player_n_windows")):
        issues.append("player_n_windows does not match the actual number of rows per player")
    for c in num_cols:
        pc = f"player_median_{c}"
        if pc in df.columns:
            rec = df.groupby("focal_player_id")[c].median()
            given = df.groupby("focal_player_id")[pc].first()
            n_bad = int((~np.isclose(rec, given.reindex(rec.index), equal_nan=True)).sum())
            if n_bad:
                issues.append(f"{pc}: stored player medians differ from recomputed medians for {n_bad} players")

    # --- mixed time controls per player ----------------------------------------------------
    n_mixed = int((df.groupby("focal_player_id")["perf_type"].nunique() > 1).sum())
    if n_mixed:
        issues.append(f"{n_mixed} players have both blitz and rapid windows -> their player-level medians pool both "
                      "time controls (fine for burn_rate, less comparable for raw seconds)")
    n_multi_tier = int((df.groupby("focal_player_id")["rating_tier"].nunique() > 1).sum())
    if n_multi_tier:
        issues.append(f"{n_multi_tier} players appear in more than one rating_tier")

    print("\nIssues / caveats found:" if issues else "\nNo issues found.")
    for i, msg in enumerate(issues, 1):
        print(f"  [{i}] {msg}")
    print("=" * 78 + "\n")
    return issues


def flag_disjoint_windows(df: pd.DataFrame) -> pd.Series:
    """
    Boolean Series (aligned to df.index): True when a window shares NO move with any other window of the
    same player and game.

    A window uses plies k-2, k, k+2, so two windows overlap whenever their blunder plies are <= 4 apart
    (gap 2 -> two shared moves, gap 4 -> one shared move). Disjoint windows are used for the
    'disjoint_windows' sensitivity analysis, where no move is counted in more than one window.
    """
    key = ["game_id", "focal_player_id"]
    s = df.sort_values(key + ["blunder_ply"])
    grp = s.groupby(key)["blunder_ply"]
    prev_gap = grp.diff()          # distance to the previous window (NaN for the first one)
    next_gap = -grp.diff(-1)       # distance to the next window (NaN for the last one)
    shares_move = (prev_gap <= 4) | (next_gap <= 4)   # NaN comparisons are False
    return (~shares_move).reindex(df.index)


def build_player_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse windows to one row per player: median of each (metric, stage) column plus window count.

    This is the 'player-level paired median' table used for the PRIMARY test. It is recomputed here
    (not read from the player_median_* columns) so the script does not depend on those columns;
    audit_data() cross-checks that both agree.
    """
    cols = [f"{m}_{s}" for m in METRICS for s in STAGES]
    out = df.groupby("focal_player_id")[cols].median()
    out["n_windows"] = df.groupby("focal_player_id").size()
    out["rating_tier"] = df.groupby("focal_player_id")["rating_tier"].first()
    return out.reset_index()


# --------------------------------------------------------------------------------------
# 2. Statistics helpers
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _triu(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached upper-triangle index pairs (i <= j) used to build all n(n+1)/2 Walsh averages."""
    return np.triu_indices(n)


def hodges_lehmann(d: np.ndarray, rng: np.random.Generator | None = None,
                   mc_pairs: int = HL_MC_PAIRS_POINT) -> float:
    """
    Hodges-Lehmann estimator (pseudomedian) of a paired difference = median of all Walsh averages
    (d_i + d_j) / 2, i <= j.

    Exact for n <= HL_EXACT_LIMIT. For larger n the full set (~n^2/2 values) is too big, so the median
    of `mc_pairs` randomly drawn Walsh averages is used instead (error is negligible at this size).
    """
    n = d.size
    if n <= HL_EXACT_LIMIT:
        i, j = _triu(n)
        return float(np.median((d[i] + d[j]) / 2.0))
    rng = rng or np.random.default_rng(SEED)
    i, j = rng.integers(0, n, mc_pairs), rng.integers(0, n, mc_pairs)
    return float(np.median((d[i] + d[j]) / 2.0))


def bootstrap_hl_ci(d: np.ndarray, n_boot: int, seed: int = SEED, alpha: float = ALPHA) -> tuple[float, float]:
    """Percentile bootstrap (1 - alpha) confidence interval of the Hodges-Lehmann estimate (seed = 2010)."""
    rng = np.random.default_rng(seed)
    n = d.size
    est = np.empty(n_boot)
    for b in range(n_boot):
        est[b] = hodges_lehmann(d[rng.integers(0, n, n)], rng, mc_pairs=HL_MC_PAIRS_BOOT)
    lo, hi = np.percentile(est, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def signed_rank_sums(d: np.ndarray) -> tuple[float, float]:
    """
    Wilcoxon rank sums (W+, W-) of the non-zero differences: rank |d| (ties get average ranks) and sum
    the ranks of positive and of negative differences. Needed for the rank-biserial effect size.
    """
    nz = d[d != 0]
    if nz.size == 0:
        return 0.0, 0.0
    ranks = stats.rankdata(np.abs(nz))
    return float(ranks[nz > 0].sum()), float(ranks[nz < 0].sum())


def paired_wilcoxon(earlier: pd.Series, later: pd.Series, n_boot: int) -> dict:
    """
    Two-sided paired Wilcoxon Signed-Rank test on d = later - earlier plus effect sizes.

    Returns a dict with: n_pairs, n_nonzero, pct_zero, medians, median_diff, W+/W-, scipy statistic,
    p_value, rank_biserial_r (= (W+ - W-)/(W+ + W-), positive => later > earlier), HL estimate and
    bootstrap CI, and a `note` describing anything that went wrong (all-zero differences, warnings, errors).
    Never raises: a failed test comes back as NaNs with the reason in `note`.
    """
    pair = pd.DataFrame({"e": earlier, "l": later}).replace([np.inf, -np.inf], np.nan).dropna()
    d = (pair["l"] - pair["e"]).to_numpy(dtype=float)
    res = {
        "n_pairs": int(d.size), "n_nonzero": int((d != 0).sum()),
        "pct_zero_diff": float((d == 0).mean()) if d.size else np.nan,
        "median_earlier": float(pair["e"].median()) if d.size else np.nan,
        "median_later": float(pair["l"].median()) if d.size else np.nan,
        "median_diff": float(np.median(d)) if d.size else np.nan,
        "w_plus": np.nan, "w_minus": np.nan, "statistic": np.nan, "p_value": np.nan,
        "rank_biserial_r": np.nan, "hl_estimate": np.nan, "hl_ci_low": np.nan, "hl_ci_high": np.nan, "note": "",
    }
    notes = []
    if res["n_nonzero"] == 0:
        res["note"] = "all paired differences are zero - Wilcoxon undefined"
        return res
    if res["n_nonzero"] < 10:
        notes.append("fewer than 10 non-zero differences - interpret with caution")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            w = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        res["statistic"], res["p_value"] = float(w.statistic), float(w.pvalue)
        notes += sorted({str(c.message)[:80] for c in caught})
        res["w_plus"], res["w_minus"] = signed_rank_sums(d)
        tot = res["w_plus"] + res["w_minus"]
        res["rank_biserial_r"] = (res["w_plus"] - res["w_minus"]) / tot if tot > 0 else np.nan
        res["hl_estimate"] = hodges_lehmann(d)
        res["hl_ci_low"], res["hl_ci_high"] = bootstrap_hl_ci(d, n_boot)
    except Exception as exc:  # keep the batch running; the reason is stored in the table
        notes.append(f"ERROR: {type(exc).__name__}: {exc}")
    res["note"] = "; ".join(notes)
    return res


def run_family(data: pd.DataFrame, level: str, stratifier: str, stratum: str, n_boot: int) -> list[dict]:
    """
    Run all 2 metrics x 3 comparisons on one dataset (all players, one subgroup, ...).
    `data` must contain columns '<metric>_<stage>'. Returns one result row per test.
    """
    rows = []
    for metric in METRICS:
        for comp, (a, b) in COMPARISONS.items():
            r = paired_wilcoxon(data[f"{metric}_{a}"], data[f"{metric}_{b}"], n_boot)
            rows.append({"analysis_level": level, "stratifier": stratifier, "stratum": stratum,
                         "metric": metric, "comparison": comp, **r})
    return rows


def add_holm(results: pd.DataFrame) -> pd.DataFrame:
    """
    Add Holm-adjusted p-values (statsmodels.multipletests, method='holm').
    Family = analysis_level x stratifier (e.g. all 6 primary player-level tests are one family; all
    rating_tier x metric x comparison move-level tests are another).
    """
    results = results.copy()
    results["p_holm"] = np.nan
    for _, idx in results.groupby(["analysis_level", "stratifier"]).groups.items():
        p = results.loc[idx, "p_value"]
        ok = p.notna()
        if ok.any():
            results.loc[p[ok].index, "p_holm"] = multipletests(p[ok], alpha=ALPHA, method="holm")[1]
    results["significant_holm"] = results["p_holm"] < ALPHA
    return results


# --------------------------------------------------------------------------------------
# 3. Plot
# --------------------------------------------------------------------------------------
def plot_shift(players: pd.DataFrame, results: pd.DataFrame, path: Path) -> None:
    """
    Paired distribution-shift figure (player-level medians).
    Left column : pre / blunder / post medians per player (thin grey lines = individual players, boxes = distribution).
    Right column: distribution of the paired differences for tests (a)-(c) with the Hodges-Lehmann estimate,
                  its bootstrap 95% CI and the Holm-adjusted p-value.
    Row 1 = thinking time (s), row 2 = burn rate.
    """
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), gridspec_kw={"width_ratios": [1.0, 1.15]})
    prim = results[(results["analysis_level"] == "player") & (results["stratifier"] == "overall")]

    for row, (metric, label) in enumerate(METRICS.items()):
        # ---- left: paired profiles ---------------------------------------------------
        ax = axes[row, 0]
        vals = players[[f"{metric}_{s}" for s in STAGES]].to_numpy()
        for v in vals:
            ax.plot(range(3), v, color="grey", alpha=0.07, lw=0.8)
        long = pd.DataFrame(vals, columns=["Move before blunder\n(t$_{k-1}$)", "Blunder move\n(t$_k$)", "Move after blunder\n(t$_{k+1}$)"]).melt()
        sns.boxplot(data=long, x="variable", y="value", hue="variable", palette="Blues", legend=False,
                    showfliers=False, width=0.45, ax=ax)
        ax.set_ylim(0, np.nanpercentile(vals, 98) * 1.1)
        ax.set_xlabel("")
        ax.set_ylabel(f"Player-level median\n{label}")
        ax.set_title(f"{label}: per-player medians (n = {len(players)})", fontsize=11)

        # ---- right: paired differences -------------------------------------------------
        ax = axes[row, 1]
        diffs = []
        for comp, (a, b) in COMPARISONS.items():
            diffs.append(pd.DataFrame({"comparison": COMP_LABELS[comp],
                                       "d": players[f"{metric}_{b}"] - players[f"{metric}_{a}"]}))
        diffs = pd.concat(diffs)
        sns.violinplot(data=diffs, x="comparison", y="d", hue="comparison", palette="pastel", legend=False,
                       inner="quartile", cut=0, ax=ax)
        ax.axhline(0, color="crimson", lw=1.2, ls="--")
        lo_q, hi_q = np.nanpercentile(diffs["d"], [1, 99])
        pad = 0.15 * (hi_q - lo_q)
        ax.set_ylim(lo_q - pad, hi_q + 2.2 * pad)
        for k, comp in enumerate(COMPARISONS):
            r = prim[(prim["metric"] == metric) & (prim["comparison"] == comp)].iloc[0]
            ax.errorbar(k, r["hl_estimate"], yerr=[[r["hl_estimate"] - r["hl_ci_low"]], [r["hl_ci_high"] - r["hl_estimate"]]],
                        fmt="D", color="black", capsize=4, ms=6, zorder=5)
            p_txt = "p$_{Holm}$<0.001" if r["p_holm"] < 0.001 else f"p$_{{Holm}}$={r['p_holm']:.3f}"
            ax.text(k, hi_q + 1.1 * pad, f"HL={r['hl_estimate']:+.3g}\n{p_txt}, r={r['rank_biserial_r']:+.2f}",
                    ha="center", va="bottom", fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel(f"Paired difference in {label.split('(')[0].strip().lower()}\n(later - earlier)")
        ax.set_title("Player-level paired differences (diamond = Hodges-Lehmann, 95% bootstrap CI)", fontsize=10)

    fig.suptitle("Do players rush into blunders and freeze afterwards? Paired Wilcoxon tests on player-level medians",
                 fontsize=13, y=0.995)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------------------
# 4. Main
# --------------------------------------------------------------------------------------
def main(input_path: Path = DEFAULT_INPUT, n_boot: int = N_BOOT_DEFAULT,
         table_out: Path = TABLE_OUT, fig_out: Path = FIG_OUT) -> pd.DataFrame:
    """Load -> audit -> player-level (primary) tests -> move-level sensitivity tests -> Holm -> save CSV + figure."""
    df = load_data(input_path)
    audit_data(df)

    # Rows with a null in any analysed column cannot be paired; they are dropped inside paired_wilcoxon().
    players = build_player_table(df)
    rows: list[dict] = []

    # PRIMARY: one row per player (median of each stage across that player's blunder windows)
    rows += run_family(players, "player", "overall", "all players", n_boot)
    # SENSITIVITY: drop players whose median rests on very few windows
    rows += run_family(players[players["n_windows"] >= MIN_WINDOWS_SENS], "player", "min_windows",
                       f">= {MIN_WINDOWS_SENS} windows", n_boot)
    # SENSITIVITY: keep only windows that share no move with another window (no observation used twice)
    disjoint = flag_disjoint_windows(df)
    rows += run_family(build_player_table(df[disjoint]), "player", "disjoint_windows", "windows sharing no move", n_boot)
    rows += run_family(df[disjoint], "move", "disjoint_windows", "windows sharing no move", n_boot)
    # SENSITIVITY: move-level (one row per blunder window), overall + stratified
    rows += run_family(df, "move", "overall", "all windows", n_boot)
    for tier in TIER_ORDER:
        rows += run_family(df[df["rating_tier"] == tier], "move", "rating_tier", tier, n_boot)
    for flag in (False, True):
        rows += run_family(df[df["is_zeitnot_30s"] == flag], "move", "is_zeitnot_30s", str(flag), n_boot)

    results = add_holm(pd.DataFrame(rows))
    table_out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(table_out, index=False, float_format="%.6g")
    plot_shift(players, results, fig_out)

    # ---- console summary of the primary tests -------------------------------------------
    show = results[(results["analysis_level"] == "player") & (results["stratifier"] == "overall")]
    print("PRIMARY (player-level) results")
    print(show[["metric", "comparison", "n_pairs", "n_nonzero", "median_earlier", "median_later", "hl_estimate",
                "hl_ci_low", "hl_ci_high", "p_value", "p_holm", "rank_biserial_r"]].to_string(index=False, float_format="%.4g"))
    flagged = results[results["note"].astype(bool)]
    if len(flagged):
        print(f"\n{len(flagged)} tests carry a note (errors / warnings / small n) - see the 'note' column.")
    print(f"\nSaved: {table_out}\nSaved: {fig_out}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="path to paired_blunder_times.parquet")
    ap.add_argument("--n-boot", type=int, default=N_BOOT_DEFAULT, help="bootstrap replicates for the HL CI")
    ap.add_argument("--table-out", type=Path, default=TABLE_OUT)
    ap.add_argument("--fig-out", type=Path, default=FIG_OUT)
    args = ap.parse_args()
    main(args.input, args.n_boot, args.table_out, args.fig_out)
