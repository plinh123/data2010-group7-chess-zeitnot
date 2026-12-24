# Phase 4 (Track 4) Report — Tasks #18 to #21: Leakage-Free Supervised ML & Exact TreeSHAP Explainability

**Project:** DATA2010 Group 7 — *Modeling Human Decision Breakdown Under Time Pressure in Chess*  
**Input Dataset:** `data/processed/moves_nulls_handled.parquet` (`418,631` focal moves | `11,832` games | `323` players | `0` nulls | `17,919` blunders = `4.2804%`)  
**Seed & CV Protocol:** `random_seed = 2010` (`config/config.yaml`), strict 5-fold player-grouped CV (`focal_player_id`), inner player-grouped holdout for early stopping & Platt calibration.

---

## 1. Executive Summary

1. **Zero-Leakage Validation (Task #18):** Every Track 4 model is validated across 5 player-grouped folds (`GroupKFold` for RQ1, `StratifiedGroupKFold` for RQ2) with programmatic assertions verifying **0 player, 0 game, and 0 session overlap** between train and validation folds. Three explicit anti-leakage feature contracts (`Set A = 26`, `Set B1 Rhythm-Only = 28`, `Set B2 Full Pre-Move = 36`) enforce timing boundaries and forbid all post-move columns.
2. **RQ1 Continuous Move-Error Regression (Task #19):** Non-linear gradient boosted trees more than double the explanatory power of linear regression on continuous win-probability loss ($\Delta WP$). **XGBoost** achieves 5-fold OOF **RMSE = 0.07902** ($\pm 0.00079$), **MAE = 0.04118**, **$R^2 = 0.0968$** (vs. Ridge $R^2 = 0.0414$, Dummy $R^2 = 0.0000$), cutting high-error tail MAE ($\Delta WP \ge 0.10$) by **12.35%** (`0.1989 -> 0.1743`).
3. **RQ2 Pre-Move Blunder Early-Warning Ablation (Task #20):**
   - **Strict Rhythm-Only (`Set B1`, 28 features — zero chessboard eval, zero complexity, zero Elo, zero current think time):** `XGBoost (native logloss)` reaches OOF **PR-AUC = 0.0677** (**1.58× lift** over `0.0428` base rate), **ROC-AUC = 0.6564**, and ultra-sharp calibration (**Brier = 0.04047**, **ECE = 0.0010**). Flagging the top 10% riskiest moves captures **18.08%** of blunders (`1.81×` lift) purely from clock and recent thinking rhythm.
   - **Full Pre-Move Context (`Set B2`, 36 features — adding pre-move eval, complexity, Elo, prior blunders; still zero current think time):** `XGBoost (native logloss)` jumps to OOF **PR-AUC = 0.1626** (**3.80× lift**), **ROC-AUC = 0.8191**, **Brier = 0.03812**, **ECE = 0.0014**. At a 10% alert rate, precision reaches **16.93%** (**3.96× lift**) capturing **39.56%** of all blunders; at a 20% alert rate it captures **61.25%** (`3.06×` lift). Linear Logistic Regression trails heavily (`PR-AUC = 0.0996`, `ROC-AUC = 0.7252`) because blunder vulnerability peaks non-linearly in balanced/contested positions (`eval ≈ 0 cp`).
4. **Exact TreeSHAP & Empirical Panic Clock Discovery (Task #21):**
   - Exact C++ TreeSHAP (`N = 50,000` stratified moves, max additivity error `< 9e-6`) + 1-knot piecewise-linear changepoint regression discovers a **proportional relative-clock panic law (~10%–12% of initial clock)** rather than a single universal cutoff across all formats:
     - **Overall pooled panic knot $c^*$:** **`23.0s`** (`95% CI [22s, 23s]`, `12.0%` of initial clock) for both RQ1 ($\Delta WP$, slope steepens **24.7×** below $c^*$) and RQ2 Full (`is_blunder` log-odds, slope steepens **11.3×** below $c^*$).
     - **Proportional scaling across time controls (RQ2 Full):** `3+0` (`180s`) → **`23.0s`** (`12%`); `3+2` → **`24.0s`** (`13%`); `5+0` (`300s`) → **`36.0s`** (`12%`); `10+0` (`600s`) → **`60.0s`** (`10%`).
     - **Skill gradient:** `1300–1599` players hit their panic inflection earlier (**`27.0s`** `[25–29s]`) than `2200+` players (**`22.0–23.0s`**).
   - **Exact TreeSHAP Pairwise Interaction (`N = 8,000`):** Under Zeitnot (`< 30s`), high tactical complexity (`> 35` legal moves) actively **amplifies** time-pressure error (`+0.00184 ΔWP`, peaking at `+0.0029` in `0–10s × 36–44` legal moves), whereas simple/forced positions (`<= 20` legal moves) **buffer** error (`-0.00177 ΔWP`, `-0.0027` in `0–10s × 0–15` legal moves).

---

## 2. Task #18 — Leakage-Free CV Harness & Feature Contracts (`cv_utils.py`)

- **Script:** `src/phase4_ml_py/cv_utils.py`
- **Output:** `reports/tables/ml_feature_schema.csv` (`39` documented features across all contracts)
- **Causal Lag Engineering (strictly pre-move per `game_id × focal_player_id`):**
  - `cum_time_spent_sec` = cumulative own thinking time strictly **before** move $t$.
  - `prior_blunders_in_game` = cumulative own blunders strictly **before** move $t$.
  - `time_spent_lag1..3`, `burn_rate_lag1..3`, `rolling_mean_time_3`, `rolling_std_time_3`, `rolling_mean_time_5`, `rolling_mean_burn_3`, `time_trend_lag1_vs_roll3` (strictly `shift(1..5)`).
- **CV Fold Verification (5-Fold `StratifiedGroupKFold`, `0` player/game/session overlap):**
  - Fold 1: `82,427` moves (`64` players, `4.301%` blunders)
  - Fold 2: `90,574` moves (`66` players, `4.320%` blunders)
  - Fold 3: `83,723` moves (`64` players, `4.349%` blunders)
  - Fold 4: `84,940` moves (`64` players, `4.321%` blunders)
  - Fold 5: `76,967` moves (`65` players, `4.093%` blunders)

---

## 3. Task #19 — RQ1 Continuous Move-Error Regression (`01_rq1_regression.py`)

- **Script:** `src/phase4_ml_py/01_rq1_regression.py`
- **Feature Contract:** Set A (`26` features: `24` numeric + `perf_type`, `time_of_day`).
- **Outputs:** `reports/tables/rq1_regression_cv_metrics.csv`, `reports/figures/fig_rq1_model_comparison.png`, `reports/figures/fig_rq1_time_complexity_surface.png`, `outputs/models/xgb_rq1_reg.joblib`.

### 3.1 Overall 5-Fold Player-Grouped OOF Performance ($N = 418{,}631$)

| Model | OOF RMSE | Fold RMSE SD | OOF MAE | OOF $R^2$ | High-Error Tail MAE ($\Delta WP \ge 0.10$) | RMSE Gain vs. Dummy | Median Best Trees |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dummy_Mean` | `0.083149` | `0.001014` | `0.045041` | `-0.0000` | `0.198868` | `0.00%` | — |
| `Ridge` | `0.081410` | `0.000987` | `0.043815` | `0.0414` | `0.189494` | `+2.09%` | — |
| `LightGBM` | `0.079096` | `0.000841` | `0.041279` | `0.0951` | `0.175643` | `+4.87%` | `81` |
| **`XGBoost`** | **`0.079023`** | **`0.000787`** | **`0.041179`** | **`0.0968`** | **`0.174300`** | **`+4.96%`** | **`116`** |

### 3.2 XGBoost Subgroup OOF Performance

| Subgroup | Moves | OOF RMSE | OOF MAE | OOF $R^2$ | Tail MAE ($\Delta WP \ge 0.10$) | RMSE Gain vs. Dummy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1300-1599` | `76,425` | `0.092221` | `0.049658` | `0.1014` | `0.178010` | `+5.54%` |
| `1600-1899` | `87,428` | `0.083825` | `0.044215` | `0.0859` | `0.174894` | `+4.44%` |
| `1900-2199` | `94,453` | `0.077979` | `0.040108` | `0.0903` | `0.175874` | `+4.62%` |
| `2200+` | `160,325` | `0.069552` | `0.036112` | `0.0957` | `0.170205` | `+5.13%` |
| `Blitz` | `364,725` | `0.079140` | `0.041208` | `0.0975` | `0.174226` | `+5.00%` |
| `Rapid` | `53,906` | `0.078226` | `0.040982` | `0.0918` | `0.174808` | `+4.70%` |

- **2D Partial Dependence Surface Insight (`fig_rq1_time_complexity_surface.png`):** Under abundant clock (`> 150s`) and low branching (`< 25` legal moves), predicted mean $\Delta WP$ stays below `0.030`; under acute Zeitnot (`< 30s`) combined with high branching (`45–55` legal moves), predicted error triples above `0.095–0.100`. Panel B confirms the Phase 3 *Cognitive Freeze* pattern: long deliberations (`15–25s`) under depleted clocks (`< 40s`) coincide with the highest predicted error (`> 0.090`).

---

## 4. Task #20 — RQ2 Pre-Move Blunder Early-Warning (`02_rq2_classification.py`)

- **Script:** `src/phase4_ml_py/02_rq2_classification.py`
- **Target:** `is_blunder = 1` if $\Delta WP \ge 0.20$ (`17,919 / 418,631 = 4.2804%`).
- **Outputs:** `reports/tables/rq2_classification_cv_metrics.csv`, `reports/tables/rq2_threshold_tradeoff.csv`, `reports/figures/fig_rq2_pr_roc_calibration.png`, `outputs/models/xgb_rq2_rhythm.joblib`, `outputs/models/xgb_rq2_full.joblib`.

### 4.1 5-Fold StratifiedGroupKFold Ablation: Set B1 (Rhythm-Only) vs. Set B2 (Full Pre-Move)

| Feature Set | Model | OOF PR-AUC | PR-AUC Lift | OOF ROC-AUC | Brier Score | Log-Loss | ECE (10-bin) | Recall @ Top-10% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Set_B1_Rhythm` (28) | `Dummy_Prior` | `0.04220` | `0.99×` | `0.4951` | `0.04097` | `0.17676` | `0.0008` | `9.30%` |
| `Set_B1_Rhythm` (28) | `Logistic_Balanced_Cal` | `0.06293` | `1.47×` | `0.6345` | `0.04078` | `0.17227` | `0.0045` | `17.03%` |
| `Set_B1_Rhythm` (28) | `LightGBM_Balanced_Cal` | `0.06266` | `1.46×` | `0.6389` | `0.04057` | `0.17076` | `0.0015` | `16.60%` |
| `Set_B1_Rhythm` (28) | `XGBoost_Weighted_Cal` | `0.06656` | `1.56×` | `0.6527` | `0.04049` | `0.16944` | `0.0015` | `17.79%` |
| **`Set_B1_Rhythm` (28)** | **`XGBoost_LogLoss`** | **`0.06765`** | **`1.58×`** | **`0.6564`** | **`0.04047`** | **`0.16919`** | **`0.0010`** | **`18.08%`** |
| `Set_B2_Full` (36) | `Logistic_Balanced_Cal` | `0.09962` | `2.33×` | `0.7252` | `0.03993` | `0.16386` | `0.0043` | `27.54%` |
| `Set_B2_Full` (36) | `LightGBM_Balanced_Cal` | `0.12380` | `2.89×` | `0.7906` | `0.03897` | `0.15322` | `0.0027` | `32.65%` |
| `Set_B2_Full` (36) | `XGBoost_Weighted_Cal` | `0.16037` | `3.75×` | `0.8183` | `0.03815` | `0.14692` | `0.0006` | `39.21%` |
| **`Set_B2_Full` (36)** | **`XGBoost_LogLoss`** | **`0.16259`** | **`3.80×`** | **`0.8191`** | **`0.03812`** | **`0.14689`** | **`0.0014`** | **`39.56%`** |

### 4.2 Early-Warning Alert Threshold Trade-Offs (Winning `XGBoost_LogLoss` Models)

| Operating Policy | Set B1 Precision | Set B1 Recall | Set B1 Lift | Set B2 Precision | Set B2 Recall | Set B2 Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Top 1% Alerts | `8.91%` | `2.08%` | `2.08×` | **`27.97%`** | `6.54%` | **`6.53×`** |
| Top 5% Alerts | `8.18%` | `9.56%` | `1.91×` | **`20.88%`** | `24.39%` | **`4.88×`** |
| Top 10% Alerts | `7.74%` | `18.08%` | `1.81×` | **`16.93%`** | **`39.56%`** | **`3.96×`** |
| Top 15% Alerts | `7.49%` | `26.23%` | `1.75×` | `14.76%` | **`51.71%`** | `3.45×` |
| Top 20% Alerts | `7.23%` | `33.80%` | `1.69×` | `13.11%` | **`61.25%`** | `3.06×` |
| F1-Optimal | `7.09%` (`24.3%` alerts) | `40.23%` | `1.66×` | `17.83%` (`8.6%` alerts) | `35.65%` | `4.16×` |

- **Why native `XGBoost_LogLoss` outperforms class-weighted XGBoost:** With `17,919` positive blunders, unweighted log-loss splits directly optimize conditional probability accuracy without distorting leaf gradients, delivering both higher PR-AUC (`0.1626` vs. `0.1604`) and near-perfect out-of-the-box calibration (`ECE = 0.0014`).

---

## 5. Task #21 — Exact TreeSHAP & Critical Panic Clock Thresholds (`03_shap_panic_threshold.py`)

- **Script:** `src/phase4_ml_py/03_shap_panic_threshold.py`
- **Method:** Exact Lundberg et al. (2020) TreeSHAP via native XGBoost C++ `pred_contribs=True` on `N = 50,000` stratified moves (exact additivity verified to `< 9e-6`) plus exact pairwise TreeSHAP interactions (`pred_interactions=True`) on `N = 8,000` moves.
- **Outputs:** `reports/tables/shap_global_importance.csv`, `reports/tables/panic_clock_thresholds.csv`, `reports/figures/fig_shap_summary_rq1_rq2.png`, `reports/figures/fig_shap_panic_clock_curve.png`, `reports/figures/fig_shap_interaction_clock_complexity.png`.

### 5.1 Top 6 Global TreeSHAP Drivers

| Rank | RQ1 $\Delta WP$ (Set A) — mean `|SHAP|` | RQ2 Blunder Rhythm-Only (Set B1) — mean `|SHAP|` | RQ2 Blunder Full (Set B2) — mean `|SHAP|` |
| :---: | :--- | :--- | :--- |
| 1 | `eval_before_cp` (`0.00973`, `22.8%`) | `ply` (`0.2017`, `17.5%`) | `eval_before_cp` (`0.8126`, `28.7%`) |
| 2 | `burn_rate` (`0.00588`, `13.8%`, $r = +0.93$) | `cum_time_spent_sec` (`0.1669`, `14.5%`) | `prior_blunders_in_game` (`0.3175`, `11.2%`, $r = +0.85$) |
| 3 | `player_rating` (`0.00550`, `12.9%`, $r = -0.94$) | `opp_prev_time_spent_sec` (`0.0969`, `8.4%`, $r = +0.96$) | `wp_before` (`0.2508`, `8.9%`) |
| 4 | `time_spent_sec` (`0.00457`, `10.7%`, $r = +0.87$) | `rolling_mean_time_5` (`0.0961`, `8.4%`, $r = +0.94$) | `ply` (`0.2421`, `8.6%`, $r = +0.85$) |
| 5 | `wp_before` (`0.00356`, `8.3%`) | `rolling_mean_burn_3` (`0.0943`, `8.2%`, $r = +0.97$) | `player_rating` (`0.2255`, `8.0%`, $r = -0.94$) |
| 6 | `legal_moves_count` (`0.00321`, `7.5%`, $r = +0.95$) | `move_number` (`0.0770`, `6.7%`) | `legal_moves_count` (`0.1570`, `5.6%`, $r = +0.95$) |

- **Behavioral takeaway from Set B1 & Set B2:** Even **before** a move is played, a player's **recent burn-rate momentum** (`rolling_mean_burn_3`, rank #7 in Set B2 / #5 in Set B1, Spearman $r = +0.95$), **opponent's prior think time** (`opp_prev_time_spent_sec`, $r = +0.96$ — signaling sharp mutual tension), and **prior blunders in the same game** (rank #2 in Set B2, $r = +0.85$ — cascading in-game tilt!) are strong pre-move blunder signals.

### 5.2 Empirical Critical Panic Clock Thresholds (Combined Clock SHAP $\phi_{\text{clock\_prev}} + \phi_{\text{clock\_frac}}$)

| Stratum | RQ1 Panic Knot $c^*$ (95% CI) | RQ1 Clock % | RQ1 Slope Ratio | RQ2 Full Panic Knot $c^*$ (95% CI) | RQ2 Full Clock % | RQ2 Slope Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall** | **`23.0s`** `[22–23s]` | `12.0%` | `24.7×` | **`23.0s`** `[23–23s]` | `12.0%` | `11.3×` |
| `TC 3+0` (`180s`) | `23.0s` `[22–24s]` | `12.0%` | `25.8×` | **`23.0s`** `[22–23s]` | `12.0%` | `10.4×` |
| `TC 3+2` (`180s+2s`) | `24.0s` `[20–27s]` | `14.0%` | `20.8×` | **`24.0s`** `[22–25s]` | `13.0%` | `12.0×` |
| `TC 5+0` (`300s`) | `32.0s` `[28–40s]` | `10.0%` | `33.3×` | **`36.0s`** `[35–38s]` | `12.0%` | `27.5×` |
| `TC 10+0` (`600s`) | `20.0s` `[14–30s]` | `6.0%` | `281.7×` | **`60.0s`** `[39–68s]` | `5.0–10.0%` | `64.9×` |
| `No Increment` | `23.0s` `[22–24s]` | `12.0%` | `24.9×` | `23.0s` `[23–23s]` | `12.0%` | `11.2×` |
| `With Increment` | `25.0s` `[22–28s]` | `12.0%` | `20.6×` | `25.0s` `[23–26s]` | `12.0%` | `12.9×` |
| `Elo 1300-1599` | **`27.0s`** `[23–29s]` | `14.0%` | `11.6×` | **`27.0s`** `[25–29s]` | `12.0%` | `13.0×` |
| `Elo 1600-1899` | `24.0s` `[23–26s]` | `14.0%` | `21.3×` | `23.0s` `[23–24s]` | `12.0%` | `12.3×` |
| `Elo 1900-2199` | `22.0s` `[13–24s]` | `10.0%` | `27.0×` | `23.0s` `[22–24s]` | `12.0%` | `10.6×` |
| `Elo 2200+` | **`22.0s`** `[18–23s]` | `12.0%` | `27.0×` | **`23.0s`** `[22–23s]` | `12.0%` | `10.2×` |

- **Piecewise Fit Quality:** Adding a single panic changepoint $c^*$ explains `95.4%` (`RQ1`) and `95.5%` (`RQ2 Full`) of binned SHAP variance, cutting SSE by **88.5%** (`RQ1`) and **78.8%** (`RQ2 Full`) relative to a single linear trend!
- **Increment Cushion:** Below `15s`, increment games suffer a visibly smaller acute clock penalty (`mean SHAP = +0.208` log-odds / `+0.0079 ΔWP`) than sudden-death no-increment games (`+0.263` log-odds / `+0.0104 ΔWP`), corroborating Phase 3 MixedLM & Cox survival results.
