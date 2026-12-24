#!/usr/bin/env python3
"""
Phase 5 - Task #23 (Python): Archetype Resilience Profiling Under Zeitnot (RQ4).

Inner-joins data/processed/player_archetypes.parquet back onto
data/processed/moves_nulls_handled.parquet for unbiased external validation
(win_prob_loss and is_blunder were excluded from clustering), profiles each
archetype across Normal (> 30s) vs. Zeitnot (<= 30s) moves, and tests group
differences with non-parametric Kruskal-Wallis tests.

Outputs:
  - reports/tables/archetype_resilience_profile.csv
  - reports/figures/fig_archetype_resilience.png

Run from repo root:
    python -m src.phase5_clustering_py.02_archetype_resilience
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MOVES = PROJECT_ROOT / "data" / "processed" / "moves_nulls_handled.parquet"
DEFAULT_ARCHETYPES = PROJECT_ROOT / "data" / "processed" / "player_archetypes.parquet"
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"
DEFAULT_OUT_CSV = PROJECT_ROOT / "reports" / "tables" / "archetype_resilience_profile.csv"
DEFAULT_OUT_FIG = PROJECT_ROOT / "reports" / "figures" / "fig_archetype_resilience.png"

ZEITNOT_SEC_CUTOFF = 30.0

ARCHETYPE_ORDER = [
    "Intuitive Blitzers",
    "Steady Calculators",
    "Time-Trouble Addicts",
]

ARCHETYPE_PALETTE = {
    "Intuitive Blitzers": "#1b9e77",
    "Steady Calculators": "#386cb0",
    "Time-Trouble Addicts": "#d95f02",
}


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


def attach_outcomes(moves: pd.DataFrame, k: float, blunder_cutoff: float) -> pd.DataFrame:
    """Compute win_prob_loss (delta_WP), is_blunder, and is_zeitnot_30s."""
    df = moves.copy()
    if "win_prob_loss" not in df.columns:
        wp_b = 1.0 / (1.0 + np.exp(-k * df["eval_before_cp_self"].to_numpy(dtype="float64")))
        wp_a = 1.0 / (1.0 + np.exp(-k * df["eval_after_cp_self"].to_numpy(dtype="float64")))
        df["win_prob_loss"] = np.maximum(0.0, wp_b - wp_a)
    if "is_blunder" not in df.columns:
        df["is_blunder"] = (df["win_prob_loss"] >= blunder_cutoff).astype("int64")
    else:
        df["is_blunder"] = df["is_blunder"].astype("int64")
    df["is_zeitnot_30s"] = (df["clock_prev_sec"].astype("float64") <= ZEITNOT_SEC_CUTOFF).astype("int64")
    df["has_increment"] = (df["increment_eff_sec"].astype("float64") > 0).astype("int64")
    return df


def build_player_resilience_table(joined: pd.DataFrame) -> pd.DataFrame:
    """Aggregate move outcomes to one row per focal player to avoid pseudoreplication."""
    rows = []
    for pid, g in joined.groupby("focal_player_id", sort=True):
        zn = g.loc[g["is_zeitnot_30s"] == 1]
        nm = g.loc[g["is_zeitnot_30s"] == 0]
        dwp_norm = float(nm["win_prob_loss"].mean()) if len(nm) else np.nan
        dwp_zeit = float(zn["win_prob_loss"].mean()) if len(zn) else np.nan
        b_norm = float(nm["is_blunder"].mean()) if len(nm) else np.nan
        b_zeit = float(zn["is_blunder"].mean()) if len(zn) else np.nan
        rows.append(
            {
                "focal_player_id": pid,
                "cluster_kmeans": int(g["cluster_kmeans"].iloc[0]),
                "archetype_name": str(g["archetype_name"].iloc[0]),
                "n_games": int(g["game_id"].nunique()),
                "n_moves": int(len(g)),
                "n_moves_zeitnot": int(len(zn)),
                "mean_rating": float(g["player_rating"].mean()),
                "pct_blitz": float((g["perf_type"] == "blitz").mean()),
                "pct_increment": float(g["has_increment"].mean()),
                "pct_moves_zeitnot": float(len(zn) / len(g)),
                "mean_delta_wp_overall": float(g["win_prob_loss"].mean()),
                "mean_delta_wp_normal": dwp_norm,
                "mean_delta_wp_zeitnot": dwp_zeit,
                "delta_wp_degradation": dwp_zeit - dwp_norm if np.isfinite(dwp_zeit) else np.nan,
                "blunder_rate_overall": float(g["is_blunder"].mean()),
                "blunder_rate_normal": b_norm,
                "blunder_rate_zeitnot": b_zeit,
                "blunder_degradation_delta": b_zeit - b_norm if np.isfinite(b_zeit) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def summarize_archetypes_and_tests(
    joined: pd.DataFrame, player_df: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    """Compute archetype summary rows + player-level Kruskal-Wallis H and p-values."""
    archetype_order = [
        name for name in ARCHETYPE_ORDER if name in set(player_df["archetype_name"])
    ] or sorted(player_df["archetype_name"].unique())

    summary_rows = []
    for name in archetype_order:
        p_sub = player_df.loc[player_df["archetype_name"] == name]
        m_sub = joined.loc[joined["archetype_name"] == name]
        m_nm = m_sub.loc[m_sub["is_zeitnot_30s"] == 0]
        m_zn = m_sub.loc[m_sub["is_zeitnot_30s"] == 1]

        pooled_b_norm = float(m_nm["is_blunder"].mean())
        pooled_b_zeit = float(m_zn["is_blunder"].mean())
        pooled_dwp_norm = float(m_nm["win_prob_loss"].mean())
        pooled_dwp_zeit = float(m_zn["win_prob_loss"].mean())

        summary_rows.append(
            {
                "row_type": "archetype_summary",
                "archetype_name": name,
                "n_players": int(len(p_sub)),
                "n_players_with_zeitnot": int(p_sub["blunder_rate_zeitnot"].notna().sum()),
                "n_games": int(m_sub["game_id"].nunique()),
                "n_moves": int(len(m_sub)),
                "mean_rating": round(float(p_sub["mean_rating"].mean()), 1),
                "pct_blitz": round(float(p_sub["pct_blitz"].mean()), 4),
                "pct_increment_moves": round(float(m_sub["has_increment"].mean()), 4),
                "pct_moves_zeitnot": round(float(p_sub["pct_moves_zeitnot"].mean()), 4),
                "mean_delta_wp_overall": round(float(p_sub["mean_delta_wp_overall"].mean()), 5),
                "mean_delta_wp_normal": round(float(p_sub["mean_delta_wp_normal"].mean()), 5),
                "mean_delta_wp_zeitnot": round(float(p_sub["mean_delta_wp_zeitnot"].mean()), 5),
                "delta_wp_degradation": round(float(p_sub["delta_wp_degradation"].mean()), 5),
                "blunder_rate_overall": round(float(p_sub["blunder_rate_overall"].mean()), 5),
                "blunder_rate_normal": round(float(p_sub["blunder_rate_normal"].mean()), 5),
                "blunder_rate_zeitnot": round(float(p_sub["blunder_rate_zeitnot"].mean()), 5),
                "blunder_degradation_delta": round(
                    float(p_sub["blunder_degradation_delta"].mean()), 5
                ),
                "pooled_pct_zeitnot": round(float(m_sub["is_zeitnot_30s"].mean()), 4),
                "pooled_delta_wp_normal": round(pooled_dwp_norm, 5),
                "pooled_delta_wp_zeitnot": round(pooled_dwp_zeit, 5),
                "pooled_blunder_normal": round(pooled_b_norm, 5),
                "pooled_blunder_zeitnot": round(pooled_b_zeit, 5),
                "pooled_blunder_degradation": round(pooled_b_zeit - pooled_b_norm, 5),
            }
        )

    # Non-parametric Kruskal-Wallis tests across archetypes (player-level unit)
    kw_cols = [
        "mean_rating",
        "pct_blitz",
        "pct_moves_zeitnot",
        "mean_delta_wp_overall",
        "mean_delta_wp_normal",
        "mean_delta_wp_zeitnot",
        "delta_wp_degradation",
        "blunder_rate_overall",
        "blunder_rate_normal",
        "blunder_rate_zeitnot",
        "blunder_degradation_delta",
    ]
    kw_results: dict[str, tuple[float, float]] = {}
    h_row: dict[str, object] = {
        "row_type": "kruskal_wallis_H",
        "archetype_name": "Kruskal-Wallis H (player-level)",
    }
    p_row: dict[str, object] = {
        "row_type": "kruskal_wallis_p",
        "archetype_name": "Kruskal-Wallis p-value (player-level)",
    }
    for col in kw_cols:
        groups = [
            player_df.loc[player_df["archetype_name"] == name, col].dropna().to_numpy()
            for name in archetype_order
        ]
        stat_h, p_val = stats.kruskal(*groups)
        kw_results[col] = (float(stat_h), float(p_val))
        h_row[col] = round(float(stat_h), 4)
        p_row[col] = float(f"{p_val:.4e}")

    out_df = pd.DataFrame(summary_rows + [h_row, p_row])
    return out_df, kw_results


def plot_resilience(
    player_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    kw_results: dict[str, tuple[float, float]],
    out_path: Path,
) -> None:
    """Render 2-panel resilience comparison figure."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.02)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.2, 1.0]})

    arch_rows = summary_df.loc[summary_df["row_type"] == "archetype_summary"].reset_index(drop=True)
    names = arch_rows["archetype_name"].tolist()
    short_labels = [
        f"{n}\n(n={int(r['n_players'])}, Elo {r['mean_rating']:.0f})"
        for n, (_, r) in zip(names, arch_rows.iterrows())
    ]
    x = np.arange(len(names))

    # Panel A: Player-level Normal vs. Zeitnot blunder rates with 95% CI & degradation delta
    ax0 = axes[0]
    width = 0.34
    norm_means, norm_ci, zeit_means, zeit_ci, deltas = [], [], [], [], []
    for name in names:
        sub = player_df.loc[player_df["archetype_name"] == name]
        nm = sub["blunder_rate_normal"].dropna() * 100.0
        zn = sub["blunder_rate_zeitnot"].dropna() * 100.0
        dl = sub["blunder_degradation_delta"].dropna() * 100.0
        norm_means.append(float(nm.mean()))
        norm_ci.append(float(1.96 * nm.std(ddof=1) / np.sqrt(len(nm))))
        zeit_means.append(float(zn.mean()))
        zeit_ci.append(float(1.96 * zn.std(ddof=1) / np.sqrt(len(zn))))
        deltas.append(float(dl.mean()))

    bars_norm = ax0.bar(
        x - width / 2,
        norm_means,
        width=width,
        yerr=norm_ci,
        capsize=4,
        color="#6c8ebf",
        edgecolor="#2b4c7e",
        linewidth=0.9,
        label="Normal Time (clock > 30s)",
        zorder=3,
    )
    bars_zeit = ax0.bar(
        x + width / 2,
        zeit_means,
        width=width,
        yerr=zeit_ci,
        capsize=4,
        color="#d95f02",
        edgecolor="#8c3b00",
        linewidth=0.9,
        label="Zeitnot (clock ≤ 30s)",
        zorder=3,
    )

    y_top = max(m + c for m, c in zip(zeit_means, zeit_ci))
    ax0.set_ylim(0, y_top * 1.48)

    for i in range(len(names)):
        ax0.text(
            x[i] - width / 2,
            norm_means[i] + norm_ci[i] + 0.14,
            f"{norm_means[i]:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color="#2b4c7e",
            fontweight="bold",
        )
        ax0.text(
            x[i] + width / 2,
            zeit_means[i] + zeit_ci[i] + 0.14,
            f"{zeit_means[i]:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color="#8c3b00",
            fontweight="bold",
        )
        badge_y = max(norm_means[i] + norm_ci[i], zeit_means[i] + zeit_ci[i]) + 0.62
        ax0.text(
            x[i],
            badge_y,
            f"Δ = {deltas[i]:+.2f} pp",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "#fff7e6",
                "edgecolor": "#d95f02",
                "alpha": 0.95,
            },
        )

    h_del, p_del = kw_results["blunder_degradation_delta"]
    h_zt, p_zt = kw_results["blunder_rate_zeitnot"]
    ax0.text(
        0.02,
        0.96,
        f"Kruskal–Wallis (player-level):\n"
        f"Degradation Δ: H = {h_del:.2f}, p = {p_del:.3f}\n"
        f"Zeitnot blunder: H = {h_zt:.2f}, p = {p_zt:.3f}",
        transform=ax0.transAxes,
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.93},
    )

    ax0.set_xticks(x)
    ax0.set_xticklabels(short_labels, fontsize=9.2)
    ax0.set_ylabel("Player-Mean Blunder Rate (%, ΔWP ≥ 0.20)")
    ax0.set_title("A. Blunder Rate Shift: Normal Time vs. Zeitnot (Mean ± 95% CI)", fontweight="bold", pad=10)
    ax0.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.8)

    # Panel B: Zeitnot exposure (% of moves played <= 30s) + increment cushion note
    ax1 = axes[1]
    pz_means, pz_ci, inc_shares = [], [], []
    for name, (_, r) in zip(names, arch_rows.iterrows()):
        sub = player_df.loc[player_df["archetype_name"] == name, "pct_moves_zeitnot"] * 100.0
        pz_means.append(float(sub.mean()))
        pz_ci.append(float(1.96 * sub.std(ddof=1) / np.sqrt(len(sub))))
        inc_shares.append(float(r["pct_increment_moves"]) * 100.0)

    colors = [ARCHETYPE_PALETTE.get(n, "#4c72b0") for n in names]
    ax1.bar(
        x,
        pz_means,
        width=0.52,
        yerr=pz_ci,
        capsize=5,
        color=colors,
        edgecolor="#333333",
        linewidth=0.9,
        alpha=0.88,
        zorder=3,
    )
    z_top = max(m + c for m, c in zip(pz_means, pz_ci))
    ax1.set_ylim(0, z_top * 1.30)

    for i in range(len(names)):
        ax1.text(
            x[i],
            pz_means[i] + pz_ci[i] + 0.35,
            f"{pz_means[i]:.1f}%\n({inc_shares[i]:.1f}% inc. moves)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#222222",
        )

    h_pz, p_pz = kw_results["pct_moves_zeitnot"]
    h_rt, p_rt = kw_results["mean_rating"]
    ax1.text(
        0.02,
        0.96,
        f"Kruskal–Wallis (player-level):\n"
        f"% Zeitnot moves: H = {h_pz:.2f}, p = {p_pz:.1e}\n"
        f"Mean rating: H = {h_rt:.2f}, p = {p_rt:.4f}",
        transform=ax1.transAxes,
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.93},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=9.2)
    ax1.set_ylabel("Share of Moves Played in Zeitnot (%, clock ≤ 30s)")
    ax1.set_title("B. Zeitnot Exposure & Clock Increment Context by Archetype", fontweight="bold", pad=10)

    fig.suptitle(
        "External Validation: Behavioral Pacing Archetype Resilience Under Severe Time Pressure (RQ4)",
        fontsize=13.2,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moves", type=Path, default=DEFAULT_MOVES)
    parser.add_argument("--archetypes", type=Path, default=DEFAULT_ARCHETYPES)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--out-fig", type=Path, default=DEFAULT_OUT_FIG)
    args = parser.parse_args()

    k, blunder_cutoff = load_math_constants(args.config)
    moves = pd.read_parquet(args.moves, engine="pyarrow")
    archetypes = pd.read_parquet(args.archetypes, engine="pyarrow")

    moves = attach_outcomes(moves, k=k, blunder_cutoff=blunder_cutoff)
    joined = moves.merge(
        archetypes[["focal_player_id", "cluster_kmeans", "archetype_name"]],
        on="focal_player_id",
        how="inner",
        validate="many_to_one",
    )
    if joined["focal_player_id"].nunique() != len(archetypes):
        raise ValueError("Archetype join lost players")

    player_df = build_player_resilience_table(joined)
    summary_df, kw_results = summarize_archetypes_and_tests(joined, player_df)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(args.out_csv, index=False)
    plot_resilience(player_df, summary_df, kw_results, args.out_fig)

    print(
        f"Joined moves: {len(joined):,} across {joined['game_id'].nunique():,} games "
        f"and {joined['focal_player_id'].nunique()} players"
    )
    cols_show = [
        "archetype_name",
        "n_players",
        "mean_rating",
        "pct_moves_zeitnot",
        "blunder_rate_normal",
        "blunder_rate_zeitnot",
        "blunder_degradation_delta",
        "pooled_blunder_zeitnot",
    ]
    print(summary_df.loc[summary_df["row_type"] == "archetype_summary", cols_show].to_string(index=False))
    print("\nKruskal-Wallis tests (player-level):")
    for metric in ["blunder_degradation_delta", "blunder_rate_zeitnot", "pct_moves_zeitnot", "mean_rating"]:
        h_val, p_val = kw_results[metric]
        print(f"  {metric:26s}: H = {h_val:.4f}, p = {p_val:.4e}")
    print(f"Saved: {args.out_csv}")
    print(f"Saved: {args.out_fig}")


if __name__ == "__main__":
    main()
