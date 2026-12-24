#!/usr/bin/env python3
"""
Phase 5 - Task #22 (Python): 40-Move Pacing Matrix, PCA & K-Means/GMM Archetypes (RQ4).

Constructs normalized 40-move player time-allocation curves directly from
data/processed/moves_nulls_handled.parquet, applies PCA dimensionality reduction
(retaining >= 80% cumulative variance), sweeps K = 2..6 with K-Means and GMM,
and labels the resulting behavioral pacing archetypes.

Outputs:
  - data/processed/player_archetypes.parquet
  - reports/tables/clustering_model_selection.csv
  - reports/figures/fig_archetype_pacing_curves.png

Run from repo root:
    python -m src.phase5_clustering_py.01_pacing_archetypes
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "moves_nulls_handled.parquet"
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"
DEFAULT_OUT_PARQUET = PROJECT_ROOT / "data" / "processed" / "player_archetypes.parquet"
DEFAULT_OUT_CSV = PROJECT_ROOT / "reports" / "tables" / "clustering_model_selection.csv"
DEFAULT_OUT_FIG = PROJECT_ROOT / "reports" / "figures" / "fig_archetype_pacing_curves.png"

MIN_MOVE = 2
MAX_MOVE = 40
MIN_NON_BERSERK_GAMES = 10
PCA_VAR_THRESHOLD = 0.80
SCREE_ELBOW_PCS = 3
K_RANGE = range(2, 7)
SELECTED_K = 3

ARCHETYPE_LABELS_K3 = {
    0: "Intuitive Blitzers",
    1: "Steady Calculators",
    2: "Time-Trouble Addicts",
}

ARCHETYPE_PALETTE = {
    "Intuitive Blitzers": "#1b9e77",
    "Steady Calculators": "#386cb0",
    "Time-Trouble Addicts": "#d95f02",
}


def load_random_seed(config_path: Path) -> int:
    """Read cross_validation.random_seed from config/config.yaml (default 2010)."""
    seed = 2010
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        seed = int(cfg.get("cross_validation", {}).get("random_seed", seed))
    return seed


def build_pacing_matrix(
    df: pd.DataFrame,
    min_games: int = MIN_NON_BERSERK_GAMES,
    min_move: int = MIN_MOVE,
    max_move: int = MAX_MOVE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Build (N_players x 39) normalized time_share matrix and player metadata."""
    non_berserk = df.loc[~df["is_berserk"].astype(bool)].copy()
    games_per_player = non_berserk.groupby("focal_player_id")["game_id"].nunique()
    eligible_players = sorted(games_per_player[games_per_player >= min_games].index)

    non_berserk = non_berserk.loc[non_berserk["focal_player_id"].isin(eligible_players)].copy()
    non_berserk["move_number"] = (non_berserk["ply"].astype("int64") + 1) // 2
    non_berserk["time_share"] = (
        non_berserk["time_spent_sec"].astype("float64")
        / non_berserk["initial_time_sec"].astype("float64")
    )

    window = non_berserk.loc[non_berserk["move_number"].between(min_move, max_move)]
    move_cols = list(range(min_move, max_move + 1))

    raw_matrix = (
        window.pivot_table(
            index="focal_player_id",
            columns="move_number",
            values="time_share",
            aggfunc="mean",
        )
        .reindex(index=eligible_players, columns=move_cols)
    )

    n_missing_cells = int(raw_matrix.isna().sum().sum())
    total_cells = int(raw_matrix.size)
    move40_cov = float(raw_matrix[max_move].notna().mean())

    imputer = SimpleImputer(strategy="median")
    imputed_vals = imputer.fit_transform(raw_matrix.to_numpy(dtype="float64"))
    imputed_matrix = pd.DataFrame(
        imputed_vals,
        index=raw_matrix.index,
        columns=[f"m{m:02d}_time_share" for m in move_cols],
    )

    # Player-level descriptive metadata (strictly excluding outcome variables delta_WP / is_blunder)
    meta = (
        non_berserk.groupby("focal_player_id")
        .agg(
            n_games_non_berserk=("game_id", "nunique"),
            n_moves_non_berserk=("ply", "size"),
            mean_rating=("player_rating", "mean"),
            rating_tier=("rating_tier", lambda s: s.mode().iloc[0]),
            pct_blitz=("perf_type", lambda s: float((s == "blitz").mean())),
            pct_increment=("increment_eff_sec", lambda s: float((s > 0).mean())),
        )
        .reindex(eligible_players)
    )
    meta["cum_time_share_m02_40"] = imputed_matrix.sum(axis=1)
    meta["open_time_share_m02_10"] = imputed_matrix.iloc[:, 0:9].mean(axis=1)
    meta["early_mid_time_share_m11_20"] = imputed_matrix.iloc[:, 9:19].mean(axis=1)
    meta["late_mid_time_share_m21_30"] = imputed_matrix.iloc[:, 19:29].mean(axis=1)
    meta["endgame_time_share_m31_40"] = imputed_matrix.iloc[:, 29:39].mean(axis=1)

    cov_info = {
        "n_players": float(len(eligible_players)),
        "n_slots": float(len(move_cols)),
        "missing_cells_before_impute": float(n_missing_cells),
        "missing_pct_before_impute": float(100.0 * n_missing_cells / total_cells),
        "move40_player_coverage_pct": float(100.0 * move40_cov),
    }
    return raw_matrix, imputed_matrix, meta, cov_info


def canonicalize_labels(labels: np.ndarray, cum_spend: np.ndarray) -> np.ndarray:
    """Relabel cluster IDs in strictly increasing order of mean 40-move clock spend."""
    order = (
        pd.DataFrame({"c": labels, "spend": cum_spend})
        .groupby("c")["spend"]
        .mean()
        .sort_values()
        .index.tolist()
    )
    remap = {old: new for new, old in enumerate(order)}
    return np.array([remap[c] for c in labels], dtype="int64")


def fit_pca_and_sweep(
    imputed_matrix: pd.DataFrame,
    cum_spend: np.ndarray,
    seed: int,
    selected_k: int = SELECTED_K,
) -> tuple[PCA, np.ndarray, int, pd.DataFrame, dict[str, np.ndarray]]:
    """Standardize pacing matrix, fit PCA (>=80% variance), and sweep K=2..6 K-Means/GMM."""
    X_std = StandardScaler().fit_transform(imputed_matrix.to_numpy(dtype="float64"))
    pca = PCA(random_state=seed)
    Z_all = pca.fit_transform(X_std)

    cum_var = np.cumsum(pca.explained_variance_ratio_)
    d80 = int(np.searchsorted(cum_var, PCA_VAR_THRESHOLD) + 1)
    Z_d80 = Z_all[:, :d80]
    Z_elbow = Z_all[:, :SCREE_ELBOW_PCS]

    selection_rows = []
    chosen_artifacts: dict[str, np.ndarray] = {}

    for k in K_RANGE:
        km_d80 = KMeans(n_clusters=k, n_init=50, random_state=seed).fit(Z_d80)
        km_labels = canonicalize_labels(km_d80.labels_, cum_spend)

        km_elbow = KMeans(n_clusters=k, n_init=50, random_state=seed).fit(Z_elbow)
        km_elbow_labels = canonicalize_labels(km_elbow.labels_, cum_spend)

        # Companion GMM on the 80%-variance embedding (spherical avoids 16D parameter explosion
        # on N=262) AND on the 3D scree-elbow embedding (diag covariance).
        gmm_d80 = GaussianMixture(
            n_components=k, covariance_type="spherical", n_init=20, random_state=seed
        ).fit(Z_d80)
        gmm_d80_labels = canonicalize_labels(gmm_d80.predict(Z_d80), cum_spend)

        gmm_elbow = GaussianMixture(
            n_components=k, covariance_type="diag", n_init=20, random_state=seed
        ).fit(Z_elbow)
        gmm_elbow_labels = canonicalize_labels(gmm_elbow.predict(Z_elbow), cum_spend)

        counts = pd.Series(km_labels).value_counts().sort_index()
        selection_rows.append(
            {
                "k": k,
                "pca_d_80pct": d80,
                "pca_var_80pct": round(float(cum_var[d80 - 1]), 4),
                "kmeans_inertia_d80": round(float(km_d80.inertia_), 2),
                "kmeans_silhouette_d80": round(float(silhouette_score(Z_d80, km_labels)), 4),
                "kmeans_silhouette_scree3d": round(
                    float(silhouette_score(Z_elbow, km_elbow_labels)), 4
                ),
                "gmm_bic_d80_spherical": round(float(gmm_d80.bic(Z_d80)), 2),
                "gmm_bic_scree3d_diag": round(float(gmm_elbow.bic(Z_elbow)), 2),
                "ari_kmeans_vs_gmm_d80": round(
                    float(adjusted_rand_score(km_labels, gmm_d80_labels)), 4
                ),
                "ari_kmeans_vs_gmm_scree3d": round(
                    float(adjusted_rand_score(km_elbow_labels, gmm_elbow_labels)), 4
                ),
                "ari_kmeans_d80_vs_scree3d": round(
                    float(adjusted_rand_score(km_labels, km_elbow_labels)), 4
                ),
                "min_cluster_size": int(counts.min()),
                "cluster_sizes": "/".join(str(int(v)) for v in counts.values),
                "selected": bool(k == selected_k),
            }
        )

        if k == selected_k:
            # Align GMM probabilities to canonical label order
            raw_gmm_pred = gmm_elbow.predict(Z_elbow)
            order = (
                pd.DataFrame({"c": raw_gmm_pred, "spend": cum_spend})
                .groupby("c")["spend"]
                .mean()
                .sort_values()
                .index.tolist()
            )
            proba_aligned = gmm_elbow.predict_proba(Z_elbow)[:, order]
            chosen_artifacts = {
                "cluster_kmeans": km_labels,
                "cluster_gmm": gmm_elbow_labels,
                "cluster_gmm_d80": gmm_d80_labels,
                "gmm_max_prob": proba_aligned.max(axis=1),
                "km_centroids_2d": km_d80.cluster_centers_[:, :2],
                "km_centroid_order": np.array(
                    pd.DataFrame({"c": km_d80.labels_, "spend": cum_spend})
                    .groupby("c")["spend"]
                    .mean()
                    .sort_values()
                    .index.tolist(),
                    dtype="int64",
                ),
            }

    return pca, Z_all, d80, pd.DataFrame(selection_rows), chosen_artifacts


def plot_pacing_archetypes(
    archetypes_df: pd.DataFrame,
    imputed_matrix: pd.DataFrame,
    pca: PCA,
    selection_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render 2-panel figure: (A) PC1-PC2 cluster scatter; (B) 40-move pacing curves."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.02)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.0, 1.25]})

    evr = pca.explained_variance_ratio_
    sel_row = selection_df.loc[selection_df["selected"]].iloc[0]
    ordered_names = [ARCHETYPE_LABELS_K3[i] for i in sorted(ARCHETYPE_LABELS_K3)]

    # Panel A: 2D PCA cluster scatter
    ax0 = axes[0]
    for name in ordered_names:
        sub = archetypes_df.loc[archetypes_df["archetype_name"] == name]
        color = ARCHETYPE_PALETTE[name]
        ax0.scatter(
            sub["PC1"],
            sub["PC2"],
            s=42,
            alpha=0.72,
            color=color,
            edgecolors="white",
            linewidths=0.5,
            label=f"{name} (n={len(sub)})",
        )
        cx, cy = sub["PC1"].mean(), sub["PC2"].mean()
        ax0.scatter(
            [cx],
            [cy],
            s=170,
            marker="X",
            color=color,
            edgecolors="black",
            linewidths=1.2,
            zorder=5,
        )

    ax0.axhline(0, color="#888888", lw=0.8, ls="--", alpha=0.6)
    ax0.axvline(0, color="#888888", lw=0.8, ls="--", alpha=0.6)
    ax0.set_xlabel(f"PC1 — Overall Time Investment ({evr[0] * 100:.1f}% var.)")
    ax0.set_ylabel(f"PC2 — Early vs. Late Allocation ({evr[1] * 100:.1f}% var.)")
    ax0.set_title("A. Player Pacing Archetypes in PCA Space (K = 3)", fontweight="bold", pad=10)
    ax0.text(
        0.02,
        0.03,
        f"PCA d={int(sel_row['pca_d_80pct'])} ({sel_row['pca_var_80pct']*100:.1f}% var.) | "
        f"Sil={sel_row['kmeans_silhouette_d80']:.3f} | "
        f"GMM ARI={sel_row['ari_kmeans_vs_gmm_scree3d']:.2f} (3D) / {sel_row['ari_kmeans_vs_gmm_d80']:.2f} (16D)",
        transform=ax0.transAxes,
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92},
    )

    # Panel B: Mean +/- 95% CI 40-move normalized time-allocation curves
    ax1 = axes[1]
    moves = np.arange(MIN_MOVE, MAX_MOVE + 1)

    # Subtle phase background bands
    phase_bands = [
        (2, 10, "Opening", "#f7f7f7"),
        (10, 20, "Early Mid", "#eef3f8"),
        (20, 30, "Late Mid", "#f7f7f7"),
        (30, 40, "Endgame", "#eef3f8"),
    ]
    for x0, x1, _, fc in phase_bands:
        ax1.axvspan(x0, x1, color=fc, alpha=0.55, zorder=0)

    max_y = 0.0
    for name in ordered_names:
        mask = (archetypes_df["archetype_name"] == name).to_numpy()
        sub_mat = imputed_matrix.loc[mask].to_numpy(dtype="float64") * 100.0  # % of initial clock
        mean_curve = sub_mat.mean(axis=0)
        se_curve = sub_mat.std(axis=0, ddof=1) / np.sqrt(sub_mat.shape[0])
        ci95 = 1.96 * se_curve
        max_y = max(max_y, float((mean_curve + ci95).max()))

        color = ARCHETYPE_PALETTE[name]
        cum_pct = float(archetypes_df.loc[mask, "cum_time_share_m02_40"].mean() * 100.0)
        ax1.plot(
            moves,
            mean_curve,
            lw=2.4,
            color=color,
            label=f"{name} ({cum_pct:.0f}% clock used by M40)",
            zorder=3,
        )
        ax1.fill_between(
            moves,
            np.maximum(0.0, mean_curve - ci95),
            mean_curve + ci95,
            color=color,
            alpha=0.18,
            zorder=2,
        )

    ax1.set_xlim(MIN_MOVE, MAX_MOVE)
    ax1.set_ylim(0, max_y * 1.18)
    for x0, x1, plabel, _ in phase_bands:
        ax1.text(
            0.5 * (x0 + x1),
            max_y * 1.12,
            plabel,
            ha="center",
            va="top",
            fontsize=8.5,
            color="#555555",
            fontweight="bold",
        )

    ax1.set_xlabel("Move Number (Moves 2–40, Non-Berserk Games)")
    ax1.set_ylabel("Mean Thinking Time (% of Initial Clock per Move)")
    ax1.set_title(
        "B. 40-Move Normalized Time-Allocation Curves (Mean ± 95% CI)",
        fontweight="bold",
        pad=10,
    )

    # Single shared legend at top center so panels stay uncluttered
    handles, labels = ax1.get_legend_handles_labels()
    # Add sample sizes to legend labels
    rich_labels = []
    for name, lbl in zip(ordered_names, labels):
        n_p = int((archetypes_df["archetype_name"] == name).sum())
        rich_labels.append(lbl.replace(" (", f" [n={n_p}] ("))

    fig.suptitle(
        "Behavioral Pacing Archetypes Discovered from 40-Move Time-Allocation Curves (N = 262 Players)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.legend(
        handles,
        rich_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=9.3,
    )

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.87])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-parquet", type=Path, default=DEFAULT_OUT_PARQUET)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--out-fig", type=Path, default=DEFAULT_OUT_FIG)
    parser.add_argument("--min-games", type=int, default=MIN_NON_BERSERK_GAMES)
    parser.add_argument("--k", type=int, default=SELECTED_K)
    args = parser.parse_args()

    seed = load_random_seed(args.config)
    df = pd.read_parquet(args.input, engine="pyarrow")
    if df.isna().any().any():
        raise ValueError(f"Expected zero nulls in {args.input}")

    _, imputed_matrix, meta, cov_info = build_pacing_matrix(df, min_games=args.min_games)
    assert not imputed_matrix.isna().any().any(), "Imputed pacing matrix still contains NaNs"

    pca, Z_all, d80, selection_df, chosen = fit_pca_and_sweep(
        imputed_matrix=imputed_matrix,
        cum_spend=meta["cum_time_share_m02_40"].to_numpy(dtype="float64"),
        seed=seed,
        selected_k=args.k,
    )

    pc_cols = [f"PC{i + 1}" for i in range(d80)]
    pc_df = pd.DataFrame(Z_all[:, :d80], index=imputed_matrix.index, columns=pc_cols)

    archetypes_df = meta.join(pc_df)
    archetypes_df["cluster_kmeans"] = chosen["cluster_kmeans"]
    archetypes_df["cluster_gmm"] = chosen["cluster_gmm"]
    archetypes_df["cluster_gmm_d80"] = chosen["cluster_gmm_d80"]
    archetypes_df["gmm_max_prob"] = chosen["gmm_max_prob"]

    if args.k == 3:
        archetypes_df["archetype_name"] = archetypes_df["cluster_kmeans"].map(ARCHETYPE_LABELS_K3)
    else:
        archetypes_df["archetype_name"] = [f"Archetype {c + 1}" for c in chosen["cluster_kmeans"]]

    archetypes_df = archetypes_df.join(imputed_matrix).reset_index()

    args.out_parquet.parent.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    archetypes_df.to_parquet(args.out_parquet, engine="pyarrow", index=False)
    selection_df.to_csv(args.out_csv, index=False)

    plot_pacing_archetypes(archetypes_df, imputed_matrix, pca, selection_df, args.out_fig)

    print(
        f"Pacing matrix: {int(cov_info['n_players'])} players x {int(cov_info['n_slots'])} slots "
        f"| pre-impute missing={int(cov_info['missing_cells_before_impute'])} "
        f"({cov_info['missing_pct_before_impute']:.2f}%) | M40 coverage={cov_info['move40_player_coverage_pct']:.1f}%"
    )
    print(
        f"PCA: d={d80} (>=80% var = {np.cumsum(pca.explained_variance_ratio_)[d80-1]*100:.2f}%) "
        f"| PC1={pca.explained_variance_ratio_[0]*100:.1f}%, PC2={pca.explained_variance_ratio_[1]*100:.1f}%, "
        f"PC3={pca.explained_variance_ratio_[2]*100:.1f}%"
    )
    print("Cluster distribution (K=3):")
    summary = archetypes_df.groupby("archetype_name", sort=False).agg(
        n_players=("focal_player_id", "size"),
        mean_rating=("mean_rating", "mean"),
        cum40_pct=("cum_time_share_m02_40", lambda s: s.mean() * 100.0),
        open_pct=("open_time_share_m02_10", lambda s: s.mean() * 100.0),
        mid1_pct=("early_mid_time_share_m11_20", lambda s: s.mean() * 100.0),
        mid2_pct=("late_mid_time_share_m21_30", lambda s: s.mean() * 100.0),
        end_pct=("endgame_time_share_m31_40", lambda s: s.mean() * 100.0),
    )
    print(summary.round(2).to_string())
    print(f"Saved: {args.out_parquet}")
    print(f"Saved: {args.out_csv}")
    print(f"Saved: {args.out_fig}")


if __name__ == "__main__":
    main()
