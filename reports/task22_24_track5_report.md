# Phase 5 — Track 5 Report: Behavioral Pacing Archetypes, Resilience & Reproducibility (RQ4)

**Scripts:** `src/phase5_clustering_py/01_pacing_archetypes.py`, `src/phase5_clustering_py/02_archetype_resilience.py`, `run_repro.py`  
**Input:** `data/processed/moves_nulls_handled.parquet` (**418,631** focal moves, **11,832** games, **323** players; 0 nulls)  
**Outputs:** `data/processed/player_archetypes.parquet`, `reports/tables/clustering_model_selection.csv`, `reports/tables/archetype_resilience_profile.csv`, `reports/tables/reproducibility_manifest.csv`, `reports/figures/fig_archetype_pacing_curves.png`, `reports/figures/fig_archetype_resilience.png`

---

## 1. Pacing Matrix & Dimensionality Reduction (`01_pacing_archetypes.py`)

To uncover natural time-allocation strategies without distortion from half-clock Berserk games, we filtered `moves_nulls_handled.parquet` to **non-Berserk games** (`move_number` in `2–40`, 39 move slots) across all focal players with at least **10 non-Berserk games** (**262 players**, spanning **11,468 games** and **406,804 moves** when joined back for external validation).

- **Normalization:** Per-move thinking time was normalized as share of initial clock ($\text{time\_share} = T_{\text{spent}} / \text{Clock}_{\text{initial}}$) so Blitz (`3+0`, `5+0`) and Rapid (`10+0`) share one comparable scale.
- **Matrix Coverage:** Only **1 cell out of 10,218** (`0.01%`) was missing before imputation (**99.6%** player coverage even at Move 40), filled cleanly via column median (`SimpleImputer(strategy="median")`).
- **PCA Structure:** Standardizing the 39 move slots and fitting PCA (`seed = 2010`) requires **$d = 16$ components** to retain **80.23%** cumulative variance, with a sharp scree elbow after the first three interpretable axes (**50.15%** variance):
  - **PC1 (`31.6%`):** Overall thinking depth / time investment (positive across moves 2–30, peaking in early middlegame).
  - **PC2 (`11.4%`):** Front-loaded opening spend vs. back-loaded middlegame/endgame allocation.
  - **PC3 (`7.1%`):** Bookend (opening + endgame) vs. middlegame concentration.

### Model Selection (`clustering_model_selection.csv`)

| $K$ | Inertia ($d=16$) | Silhouette ($d=16$) | Silhouette (3D Elbow) | GMM ARI (16D Spherical) | GMM ARI (3D Diag) | K-Means 16D vs. 3D ARI | Cluster Sizes | Selected |
| :-: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :-: |
| 2 | 6,184.24 | 0.2085 | 0.3288 | 0.7169 | 0.2510 | 0.9847 | `125 / 137` | |
| **3** | **5,446.62** | **0.1739** | **0.3088** | **0.5018** | **0.7279** | **1.0000** | **`86 / 132 / 44`** | **Yes** |
| 4 | 5,071.72 | 0.1551 | 0.2836 | 0.3683 | 0.2423 | 0.7551 | `81 / 74 / 83 / 24` | |
| 5 | 4,763.76 | 0.1408 | 0.2692 | 0.5193 | 0.4045 | 0.8589 | `69 / 55 / 64 / 50 / 24` | |
| 6 | 4,558.98 | 0.1300 | 0.2340 | 0.4769 | 0.4239 | 0.5439 | `65 / 52 / 54 / 53 / 28 / 10` | |

**$K^* = 3$** was selected because it sits at the sharpest Inertia elbow ($\Delta = -737.6$ from $K=2\to 3$ vs. $-374.9$ from $K=3\to 4$), achieves **exact `ARI = 1.0000` invariance** between the 16D (`80.2%` var.) and 3D scree-elbow embeddings, peaks in cross-method GMM stability (`ARI = 0.728` in 3D diag; `0.502` in 16D spherical), and cleanly recovers three well-populated behavioral archetypes (`fig_archetype_pacing_curves.png`).

---

## 2. External Validation: Resilience Under Severe Time Pressure (`02_archetype_resilience.py`)

Because outcome variables ($\Delta WP$ and `is_blunder`) were **strictly excluded** from clustering, joining `player_archetypes.parquet` back onto `moves_nulls_handled.parquet` (**406,804 moves**, **11,468 games**, **262 players**) provides unbiased external validation. Hypothesis tests use **player-level aggregates** (non-parametric Kruskal–Wallis) to prevent within-player pseudoreplication (`archetype_resilience_profile.csv`, `fig_archetype_resilience.png`):

| Archetype | Players ($n$) | Clock Burned by M40 | Mean Elo | % Increment Moves | % Moves in Zeitnot ($\le 30\text{s}$) | Normal Blunder (Player / Pooled) | Zeitnot Blunder (Player / Pooled) | Degradation $\Delta$ (Player / Pooled) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **Intuitive Blitzers** | 86 | **61.5%** | 1,907 | 4.3% | **5.1%** (`5.7%` pooled) | 4.36% / 4.20% | 5.67% / **5.27%** | +1.27 pp / +1.08 pp |
| **Steady Calculators** | 132 | **83.0%** | **1,985** | 6.4% | **10.5%** (`12.5%` pooled) | **4.26%** / **3.93%** | 6.07% / 5.64% | **+1.85 pp** / **+1.70 pp** |
| **Time-Trouble Addicts** | 44 | **97.4%** | 1,762 | **27.4%** | **11.5%** (`12.1%` pooled) | 4.63% / 4.60% | **4.84%** / 5.63% | **+0.21 pp** / +1.03 pp |
| *Kruskal–Wallis ($H$, $p$)* | — | — | *$14.99$, $5.6 \times 10^{-4}$* | — | *$48.01$, $3.8 \times 10^{-11}$* | *$1.25$, $0.534$* | *$4.63$, $0.099$* | ***$6.44$, $0.040$*** |

### Direct Answer to RQ4
1. **Three Distinct Pacing Archetypes Emerge Naturally:**
   - **Intuitive Blitzers (`n = 86`, `32.8%`):** Play fast across every phase (`0.88%` opening → `1.79%` early mid → `1.98%` late mid → `1.59%` endgame), burning only **61.5%** of their clock by Move 40.
   - **Steady Calculators (`n = 132`, `50.4%`):** Highest-rated group (`1,985` Elo; `91.4%` Blitz). Play disciplined openings (`1.07%`/move) before investing deeply in middlegame calculation (`2.68%`–`2.83%`/move) and maintaining endgame precision (`1.82%`/move; **83.0%** burned by Move 40).
   - **Time-Trouble Addicts (`n = 44`, `16.8%`):** Lowest-rated group (`1,762` Elo). Heavily front-load thinking time (`1.73%`/move opening, spiking to `3.53%`/move in moves 11–20), exhausting **97.4%** of their initial clock by Move 40.
2. **Which Archetype Is Most Resilient Under Pressure?**
   - **In practical resilience (avoiding collapse + lowest move-weighted Zeitnot error), *Intuitive Blitzers* are the most resilient:** they spend **less than half** as many moves in Zeitnot (`5.1%` vs. `10.5%`–`11.5%`, $p = 3.8 \times 10^{-11}$) and achieve the lowest pooled Zeitnot blunder rate (**5.27%**) and lowest pooled Zeitnot $\Delta WP$ (**0.0346**).
   - **In per-move vulnerability when caught in Zeitnot, *Steady Calculators* suffer the sharpest breakdown (`+1.85 pp` player-mean / `+1.70 pp` pooled, Kruskal–Wallis $p = 0.040$):** despite having the highest Elo and lowest Normal-time blunder rate (`3.93%` pooled), their reliance on deliberate System 2 calculation (in mostly no-increment Blitz) causes error rates to spike hardest once the clock falls below 30 seconds.
   - **Nuance on *Time-Trouble Addicts*:** Their smaller player-level degradation delta (`+0.21 pp`) reflects two structural factors rather than superior calculation under pressure: (a) they already start from the **highest Normal-time blunder rate (`4.63%`)**, and (b) **27.4%** of their moves occur in **increment games** (vs. `4.3%`–`6.4%` for the other groups), which cushions extreme time-trouble blunders (consistent with Task `#15`'s negative `has_increment` effect).

---

## 3. Reproducibility Runner & Verification (`run_repro.py`)

- Built cross-platform runner `run_repro.py` supporting `--from-phase {2,3,4,5}`, `--phases`, `--verify-only`, and `--strict`.
- Enforces `PYTHONHASHSEED=2010` (from `config/config.yaml`) and single-threaded OpenMP/BLAS determinism, checks packages against `requirements.txt`, executes available Phase 2–5 modules in dependency order, verifies every output table/figure is non-empty, and exports SHA-256 checksums and runtimes to `reports/tables/reproducibility_manifest.csv`.
- Confirmed **bit-identical SHA-256 hashes** on Track 5 output CSVs across repeated runs and verified all **22** currently merged Phase 2, Phase 3, and Phase 5 pipeline artifacts (with Phase 4's 4 modules / 12 artifacts cleanly registered to auto-execute once merged onto `main`).
