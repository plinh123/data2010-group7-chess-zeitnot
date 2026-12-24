<div class="title-block">
  <div class="course-line">DATA2010: Data Science Programming — Final Project Report</div>
  <h1 class="report-title">Modeling Human Decision Breakdown Under Time Pressure in Chess</h1>
  <div class="authors"><strong>Group 7:</strong> Do Phuong Linh (Leader), Nguyen Ha My, Tran Tuan Phong, Le Cong Duy, Lam Minh Tuan</div>
  <div class="meta-line">Repository: <a href="https://github.com/plinh123/data2010-group7-chess-zeitnot">github.com/plinh123/data2010-group7-chess-zeitnot</a> &nbsp;|&nbsp; Seed: <code>2010</code> &nbsp;|&nbsp; December 2026</div>
</div>

**Abstract.** Human decision-making degrades non-linearly when time becomes scarce, forcing a shift from deliberate calculation (*System 2*) to rapid pattern intuition (*System 1*). Using **418,631** Stockfish-evaluated chess moves across **11,832** Blitz and Rapid games played by **323** stratified Lichess players, we integrate hierarchical statistical inference, leakage-free gradient boosted machines, exact TreeSHAP explainability, and unsupervised pacing clustering to answer four research questions (RQ1–RQ4). We show that severe time trouble (*Zeitnot*, $\le 30\text{s}$) multiplies catastrophic blunder odds by **5.60$\times$** on equal boards; that pre-move gradient boosted models achieve **0.819** ROC-AUC (**3.80$\times$** PR-AUC lift; ECE $= 0.0014$); that exact TreeSHAP changepoints uncover a proportional **10–12% relative-clock panic law** ($c^* = 23\text{s}$ in 3+0, $36\text{s}$ in 5+0, $60\text{s}$ in 10+0); and that players separate into three pacing archetypes where *Intuitive Blitzers* are most practically resilient while *Steady Calculators* suffer the sharpest Zeitnot collapse ($+1.85$ pp, $p = 0.040$).

## 1. Introduction, Dataset, and Mathematical Formulation

### 1.1 Motivation and Project Objectives
High-stakes human decisions—from emergency triage to algorithmic trading—frequently occur under acute time constraints. Dual-process cognitive theory (Kahneman, 2011) characterizes this transition as a forced collapse from slow, rule-based deliberation (*System 2*) to fast, heuristic intuition (*System 1*), constrained by bounded rationality (Simon, 1955). Online chess provides an ideal natural laboratory: every move carries an exact clock timestamp, an exact branching complexity (`legal_moves_count`), and an objective ground-truth quality metric via Stockfish evaluations. Rather than predicting match winners, we model *when and why players crack under pressure* across four linked questions:

1. **RQ1 (Time Scarcity $\times$ Complexity Trade-Off):** How do remaining clock, thinking duration, and tactical complexity interact to determine continuous decision error ($\Delta WP$)?
2. **RQ2 (Early-Warning Blunder Prediction & Panic Threshold):** Can a pre-move classifier forecast an imminent blunder ($\Delta WP \ge 0.20$) from recent thinking rhythm alone vs. full pre-move context, and at what exact clock threshold does panic begin?
3. **RQ3 (Cognitive Fatigue, Defensive Asymmetry & Timing Shift):** Do consecutive games or prior loss streaks elevate blunder risk? Are players more vulnerable when playing Black or defending under Zeitnot, and how does pacing shift immediately around a blunder?
4. **RQ4 (Behavioral Pacing Archetypes):** What natural time-allocation archetypes emerge from players' 40-move pacing curves, and which archetype is most resilient under time pressure?

### 1.2 Dataset Origin, Deterministic Cleaning, and Limitations
We collected game streams from the Lichess Public REST API (`evals=true`, `clocks=true`) via stratified snowball sampling (`seed_players.py`, `fetch_lichess.py`) targeting 90 players per Elo bracket across four skill tiers (`1300-1599`, `1600-1899`, `1900-2199`, `2200+`). Raw NDJSON streams were parsed ply-by-ply with `python-chess` (`parse_moves.py`), grouped into chronological sessions via a 30-minute inactivity threshold (`build_sessions.py`), loaded into a 3NF SQLite relational database (`Players`, `Sessions`, `Games`, `Move_Decisions`), and exported to `raw_moves.parquet` (**874,258** plies, **12,039** games).

In Phase 2 (`01_audit_clean.py`, `02_handle_nulls.py`), we executed an audited, deterministic pure-Python cleaning pipeline (replacing an initial R/MICE draft once missingness diagnostics confirmed zero stochastic missingness): (i) repaired 3,458 mis-flagged focal rows (96 games); (ii) dropped 7 aborted games (`total_plies < 10`), 200 incomplete ply sequences, 23,664 opening ply 1–2 rows (before clocks start), and non-focal rows after self-joining opponent clocks; (iii) flagged 2,536 Berserk half-clock player-games ($I_{\text{eff}}=0$) and clamped 95 lag-induced negative thinking times to $0\text{s}$; and (iv) deterministically resolved all residual nulls (645 terminal `#` checkmates $\to +10{,}000\text{ cp}$, 280 sub-second clock burn rates via a $0.5\text{s}$ floor, 25,577 draw `winner` fields $\to$ `draw`, and 5,933 ply-3 `opp_prev_time_spent_sec` entries $\to 0\text{s}$ + flag). The final master panel (`data/processed/moves_nulls_handled.parquet`, Table 1) holds **418,631** moves, **11,832** games, **323** players, **0** nulls, and **17,919** blunders (**4.28%**).

**Dataset Limitations.** (1) Blitz comprises 87.1% of moves vs. 12.9% Rapid, so every model controls for format and runs stratified checks. (2) Thinking time is observational rather than randomized, introducing position-difficulty confounding diagnosed in RQ1 and RQ3. (3) Lichess cloud Stockfish evaluations vary slightly in depth across games.

### 1.3 Mathematical Formulation of Decision Error and Pacing
White-perspective Stockfish scores are mapped to mover-perspective centipawns ($c_{\text{self}} = c_{\text{white}}$ for White, $-c_{\text{white}}$ for Black; forced mates `#n` $\to \pm 10{,}000\text{ cp}$) and converted to Win Probability via Lichess's logistic transform ($k = 0.00368208$):

$$
\begin{aligned}
WP(c) &= \frac{1}{1 + \exp(-0.00368208\,c)}, & \Delta WP_t &= \max\!\big(0,\; WP_{\text{before},t} - WP_{\text{after},t}\big), \\
Y_{\text{blunder},t} &= \mathbb{I}(\Delta WP_t \ge 0.20), & T_{\text{spent},t} &= \max\!\big(0,\; \text{Clock}_{t-1} - \text{Clock}_t + I_{\text{eff}}\big), \\
R_{\text{burn},t} &= \frac{T_{\text{spent},t}}{\max(\text{Clock}_{t-1},\, 0.5)}, & F_{\text{clock},t} &= \frac{\text{Clock}_{t-1}}{\text{Clock}_{\text{init}}}.
\end{aligned}
$$

Board posture before move $t$ is classified from $c_{\text{before,self}}$ as *Defending* ($\le -100\text{ cp}$), *Equal* ($[-100, +100]\text{ cp}$), or *Initiative* ($\ge +100\text{ cp}$). Severe time trouble (*Zeitnot*) is defined primarily as $\text{Clock}_{t-1} \le 30\text{s}$ (41,789 moves, 9.98%), with relative $\le 15\%$ clock sensitivity ($F_{\text{clock},t} \le 0.15$).

<div class="table-caption"><strong>Table 1:</strong> Analytic Dataset Baseline Stratified by Skill Tier, Format, and Time Pressure ($N = 418,631$).</div>

| Skill Tier | Players | Moves | Mean $\Delta WP$ | Blunder % | Stratum | Games | Moves | Mean $\Delta WP$ | Blunder % |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 1300–1599 | 77 | 76,425 | 0.0447 | 5.77% | Overall | 11,832 | 418,631 | 0.0366 | 4.28% |
| 1600–1899 | 83 | 87,428 | 0.0394 | 4.63% | Normal ($>30\text{s}$) | 11,832 | 376,842 | 0.0365 | 4.14% |
| 1900–2199 | 79 | 94,453 | 0.0358 | 4.11% | Zeitnot ($\le 30\text{s}$) | 3,577 | 41,789 | 0.0370 | 5.58% |
| 2200+ | 84 | 160,325 | 0.0316 | 3.48% | Blitz / Rapid | 10,247 / 1,585 | 87.1% / 12.9% | 0.0366 / 0.0361 | 4.28% / 4.26% |

## 2. RQ1: Time Scarcity, Deliberation, and Complexity Trade-Off

### 2.1 Introduction and Approach
Understanding how remaining clock, deliberation duration, and tactical branching jointly determine error magnitude ($\Delta WP$) requires both parametric interaction testing (accounting for repeated moves within players and games) and non-linear supervised modeling:

- **Hierarchical Linear Mixed-Effects (Model 1A, `src/phase3_inference_py/01_mixed_effects.py`):** Fits a REML random-intercept model grouped by `focal_player_id` (plus a `game_id` nested robustness check) interacting standardized log-clock ($z_{\log C}$), log-thinking time ($z_{\log T}$), and legal moves ($z_L$), with controls $\mathbf{X}_{ij}$ (Elo, rating diff, format, increment, Berserk; all VIF $< 5$, max VIF $= 1.567$):

$$
\begin{aligned}
\Delta WP_{ij} &= \beta_0 + \beta_1 z_{\log C} + \beta_2 z_{\log T} + \beta_3 z_L + \beta_4(z_{\log C} z_{\log T}) + \beta_5(z_{\log C} z_L) \\
&\quad + \beta_6(z_{\log T} z_L) + \beta_7(z_{\log C} z_{\log T} z_L) + \boldsymbol{\gamma}^\top \mathbf{X}_{ij} + u_j + \varepsilon_{ij}, \quad u_j \sim \mathcal{N}(0, \tau^2).
\end{aligned}
$$

- **Leakage-Free Regression (`cv_utils.py`, `01_rq1_regression.py`):** Benchmarks `DummyRegressor`, `Ridge`, `LightGBM`, and `XGBoost` (`tree_method="hist"`, `seed=2010`) on Feature Set A (26 explanatory features, programmatically verified for 0 post-move leakage) under 5-fold player-grouped `GroupKFold` (0 player/game/session overlap) with inner player-grouped holdouts for early stopping, evaluated by RMSE, MAE, $R^2$, High-Error Tail MAE ($\Delta WP \ge 0.10$), Monte-Carlo 2D PDP ($N=3{,}500$), and exact C++ TreeSHAP interactions ($N=8{,}000$).

### 2.2 Reproducible Analysis and Quantitative Results
```python
# Reproduce RQ1 MixedLM 1A + 5-fold player-grouped XGBoost regression (seed=2010):
# python -m src.phase3_inference_py.01_mixed_effects
# python -m src.phase4_ml_py.01_rq1_regression
formula_1a = (
    "win_prob_loss ~ z_log_clock_prev * z_log_time_spent * z_legal_moves "
    "+ z_player_rating + rating_diff + C(perf_type) + has_increment + is_berserk_int"
)
folds = GroupKFold(n_splits=5).split(df, groups=df["focal_player_id"])  # 0 overlap
```

Unconditional variance decomposition yields player ICC $= 0.73\%$ and game ICC $= 2.84\%$, confirming $\approx 4\times$ stronger game-level clustering. All 10 mixed-effects models converged cleanly. In Table 2, lower remaining clock raises error ($\hat{\beta}_{\log C} = -0.00879$, $z = -46.4$), tactical branching raises error ($\hat{\beta}_L = +0.00777$, $z = +53.5$), and their negative interaction ($\hat{\beta}_{C\times L} = -0.00189$, $z = -13.3$, $p = 2.2\times 10^{-40}$) proves **time scarcity disproportionately magnifies errors in complex positions**, alongside a significant 3-way interaction ($\hat{\beta}_{C\times T\times L} = -0.00068$, $p = 2.3\times 10^{-8}$) and protective increment ($\hat{\beta}_{\text{inc}} = -0.00525$).

<div class="table-caption"><strong>Table 2:</strong> RQ1 Results — MixedLM 1A Key Interactions (Left) and 5-Fold Player-Grouped ML Benchmarks (Right).</div>

| MixedLM 1A Term | $\hat{\beta}$ | $z$ | $p$ | ML Model (Set A) | OOF RMSE | OOF $R^2$ | Tail MAE | $\Delta$RMSE |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| $z_{\log(\text{clock})}$ | $-0.00879$ | $-46.4$ | $<10^{-300}$ | Dummy (Mean) | 0.08315 | 0.0000 | 0.1989 | 0.00% |
| $z_{\log(\text{time spent})}$ | $+0.01329$ | $+91.6$ | $<10^{-300}$ | Ridge (Linear) | 0.08141 | 0.0414 | 0.1895 | +2.09% |
| $z_{\text{legal moves}}$ | $+0.00777$ | $+53.5$ | $<10^{-300}$ | LightGBM | 0.07910 | 0.0951 | 0.1756 | +4.87% |
| $z_{\log C} \times z_L$ | $-0.00189$ | $-13.3$ | $2.2\times 10^{-40}$ | **XGBoost** | **0.07902** | **0.0968** | **0.1743** | **+4.96%** |
| $z_{\log C} \times z_{\log T} \times z_L$ | $-0.00068$ | $-5.6$ | $2.3\times 10^{-8}$ | *MixedLM Fit* | *Marg. $R^2$* | *4.08%* | *Max VIF* | *1.57* |

In supervised prediction, **XGBoost** beats all baselines across all four Elo tiers and formats: OOF RMSE $= 0.07902$ ($\pm 0.00079$), MAE $= 0.04118$, and $R^2 = 0.0968$—explaining **2.34$\times$ more variance than Ridge** ($R^2 = 0.0414$) and cutting Tail MAE ($\Delta WP \ge 0.10$) by **12.35%** ($0.1989 \to 0.1743$). Figure 1 shows predicted $\Delta WP$ remaining below $0.030$ on simple boards with $>150\text{s}$ left, yet tripling past $0.095$ when $<30\text{s}$ meets $45$–$55$ legal moves. Exact TreeSHAP interactions ($N=8{,}000$, Figure A1c) confirm a sign flip under $<30\text{s}$: high complexity ($>35$ legal moves) adds $+0.00184\;\Delta WP$ penalty while simple boards ($\le 20$ moves) buffer error by $-0.00177\;\Delta WP$.

<figure class="fig-single">
  <img src="reports/figures/fig_rq1_time_complexity_surface.png" style="max-height: 4.8cm;" alt="RQ1 2D PDP Surfaces">
  <figcaption><strong>Figure 1:</strong> RQ1 XGBoost 2D Partial Dependence surfaces ($N=3{,}500$ stratified moves): (A) acute non-linear error surge where low clock ($<30\text{s}$) meets high branching complexity; (B) deliberation surface illustrating position-difficulty confounding and extreme error when burning $>10\text{s}$ under low clocks.</figcaption>
</figure>

### 2.3 Discussion and Limitations (RQ1)
The positive thinking-time slope ($\hat{\beta}_{\log T} = +0.01329$ and Figure 1B) does *not* mean deliberation causes error; it reflects **position-difficulty confounding (Cognitive Freeze)**—players spend longest on hidden tactical traps where blunder risk is inherently high, yet fail when the clock truncates calculation. Furthermore, XGBoost's 2.34$\times$ $R^2$ advantage over Ridge proves breakdown follows sharp non-linear thresholds, directly motivating RQ2.

## 3. RQ2: Pre-Move Blunder Early-Warning & Critical Panic Clock

### 3.1 Introduction and Anti-Leakage Ablation Approach
Actionable real-time coaching requires predicting $Y_{\text{blunder},t}$ **strictly before** move $t$ is played (`02_rq2_classification.py`, 5-fold `StratifiedGroupKFold`, base rate $= 4.28\%$, 0 player/game/session overlap):

- **Set B1 (Strict Rhythm-Only, 28 features):** Pre-move clock ($\text{Clock}_{t-1}, F_{\text{clock},t}$), strictly causal lagged think times and burn rates (`lag 1..3`, 3-/5-move rolling means/SDs, trend), cumulative pre-move time, opponent's previous think time, time control, and session fatigue. Excludes *all* board evaluations, legal moves, Elo, and current move duration.
- **Set B2 (Full Pre-Move Context, 36 features):** Adds pre-move `eval_before_cp`, $WP_{\text{before}}$, `is_defending`, `legal_moves_count`, `is_black`, Elo ratings, and strictly pre-move `prior_blunders_in_game`—still zero current-move duration or post-move leakage.

We benchmark `DummyClassifier`, balanced `LogisticRegression`, balanced `LightGBM`, weighted `XGBoost` (recalibrated via inside-fold monotonic 1D Platt scaling on inner holdout logits), and native unweighted `XGBoost` (`binary:logistic`), prioritizing **PR-AUC**, ROC-AUC, Brier Score, 10-bin ECE, and Top-10% alert lift. To discover the **Critical Panic Clock Threshold** ($c^*$) without assuming an arbitrary 30s cutoff (`03_shap_panic_threshold.py`), we compute exact Lundberg et al. (2020) TreeSHAP attributions via XGBoost C++ `pred_contribs=True` on $N=50{,}000$ stratified moves (additivity error $< 9\times 10^{-6}$), combine $\phi_{\text{clock}}(i) = \phi_{\text{clock\_prev}}(i) + \phi_{\text{clock\_frac}}(i)$, and fit a weighted 1-knot piecewise changepoint regression (Muggeo, 2003; 200 bootstrap resamples):

$$
\hat{\phi}_{\text{clock}}(c) = \beta_0 + \beta_1 \min(c - c^*,\, 0) + \beta_2 \max(c - c^*,\, 0), \qquad \text{s.t. } \beta_1 < \beta_2 \le 0.
$$

### 3.2 Reproducible Analysis: Ablation Performance and Empirical Panic Law
```python
# Reproduce RQ2 Set B1 vs B2 ablation + exact C++ TreeSHAP panic threshold (seed=2010):
# python -m src.phase4_ml_py.02_rq2_classification
# python -m src.phase4_ml_py.03_shap_panic_threshold
shap_vals = booster.predict(xgb.DMatrix(X_proc), pred_contribs=True)[:, :-1]
phi_clock = shap_vals[:, idx("clock_prev_sec")] + shap_vals[:, idx("clock_frac_before")]
```

Table 3 and Figure 2 show two decisive findings. First, **without seeing the board** (Set B1 Rhythm-Only), native `XGBoost_LogLoss` reaches PR-AUC $= 0.0677$ (**1.58$\times$** lift), ROC-AUC $= 0.6564$, and ECE $= 0.0010$ (18.1% recall at 10% alerts). Second, adding pre-move context (Set B2) lifts `XGBoost_LogLoss` to **PR-AUC $= 0.1626$** (**3.80$\times$** lift), **ROC-AUC $= 0.8191$**, Brier $= 0.03812$, and ECE $= 0.0014$—catching **39.56%** of blunders at 10% alerts (16.93% precision, 3.96$\times$ lift) and **61.25%** at 20% alerts (3.06$\times$ lift).

<div class="table-caption"><strong>Table 3:</strong> RQ2 5-Fold StratifiedGroupKFold Ablation (Left) and Empirical TreeSHAP Panic Thresholds (Right).</div>

| Set | Model | PR-AUC | ROC | Brier | Rec@10% | Stratum (RQ2 Full) | $c^*$ (95% CI) | Clk% | Ratio |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| B1 | Dummy Prior | 0.0422 | 0.495 | 0.0410 | 9.3% | **Overall Pooled** | **23s [23–23]** | 12% | 11.3$\times$ |
| B1 | LogReg Cal | 0.0629 | 0.635 | 0.0408 | 17.0% | TC 3+0 (180s) | 23s [22–23] | 12% | 10.3$\times$ |
| B1 | **XGB LogLoss** | **0.0677** | **0.656** | **0.0405** | **18.1%** | TC 3+2 (180s+2s) | 24s [22–25] | 13% | 12.0$\times$ |
| B2 | LogReg Cal | 0.0996 | 0.725 | 0.0399 | 27.5% | TC 5+0 (300s) | **36s** [35–38] | 12% | 27.5$\times$ |
| B2 | LightGBM Cal | 0.1238 | 0.791 | 0.0390 | 32.6% | TC 10+0 (600s) | **60s** [39–68] | 10% | 64.9$\times$ |
| B2 | **XGB LogLoss** | **0.1626** | **0.819** | **0.0381** | **39.6%** | Elo 1300 / 2200+ | 27s / 23s | 12% / 12% | 13.0$\times$ / 10.2$\times$ |

<figure class="fig-single">
  <img src="reports/figures/fig_rq2_pr_roc_calibration.png" style="max-height: 4.1cm;" alt="RQ2 PR ROC Calibration">
  <figcaption><strong>Figure 2:</strong> RQ2 Pre-Move Blunder Early-Warning: (A) Precision–Recall vs. 4.28% base rate; (B) ROC curves (XGBoost Set B2 0.819 vs. Logistic 0.725); (C) 12-bin calibration reliability curves (ECE $= 0.0010$–$0.0014$).</figcaption>
</figure>

<figure class="fig-single">
  <img src="reports/figures/fig_shap_panic_clock_curve.png" style="max-height: 5.6cm;" alt="TreeSHAP Panic Clock Curves">
  <figcaption><strong>Figure 3:</strong> Empirical Critical Panic Clock Discovery (Exact TreeSHAP, $N=50{,}000$): (A–B) Overall 1-knot changepoint at $c^* = 23\text{s}$ (12% clock, cutting binned SSE by 88.5%/78.8% vs. linear); (C) proportional scaling across formats ($23\text{s}$ in 3+0, $36\text{s}$ in 5+0, $60\text{s}$ in 10+0); (D) earlier panic onset in 1300–1599 ($27\text{s}$) vs. 2200+ ($23\text{s}$).</figcaption>
</figure>

### 3.3 Discussion and Limitations (RQ2)
Set B2 beats linear Logistic Regression dramatically (PR-AUC 0.1626 vs. 0.0996) because blunder risk peaks non-linearly on *balanced boards* ($c \approx 0\text{ cp}$), compounded by cascading `prior_blunders_in_game` (SHAP rank #2, Spearman $r=+0.85$) and `rolling_mean_burn_3` momentum (rank #7, $r=+0.95$). Crucially, Figure 3C proves panic is **not a universal 30-second rule**, but a **proportional 10–12% relative-clock law** ($23\text{s}$ in 3+0, $36\text{s}$ in 5+0, $60\text{s}$ in 10+0), while 1300–1599 amateurs crack 4 seconds earlier than 2200+ masters. Because Set B2 uses Stockfish `eval_before_cp` (unavailable to humans live), Set B1 provides the engine-free deployable floor while Set B2 serves coaching/broadcast analytics.

## 4. RQ3: Cognitive Fatigue (Tilt), Defensive Asymmetry & Blunder Timing

### 4.1 Introduction and Triangulated Inference Approach
To separate acute time pressure, across-game fatigue, and micro-level pacing reactions around a mistake, Phase 3 triangulates three complementary statistical frameworks:

1. **Defensive Asymmetry & Binary Sensitivity (Task #15, `01_mixed_effects.py`):** Fits REML MixedLM (Model 1B) interacting $\text{Zeitnot} \times \text{Posture}$ and $\text{Zeitnot} \times \text{Black}$ with `consecutive_game_count` and `prior_loss_streak`. Because $\Delta WP$ residuals are right-skewed (skew $= 4.64$, kurtosis $= 30.6$, Figure A1d), we validate binary $Y_{\text{blunder}}$ via Exchangeable Binomial GEE (Model 1C, Liang & Zeger, 1986) and player-clustered Logit at $\le 30\text{s}$ and $\le 15\%$ clock:

$$
\begin{aligned}
\operatorname{logit}\!\big(P(Y_{\text{blunder},ij}=1)\big) &= \alpha_0 + \alpha_1 Z_{ij} + \boldsymbol{\alpha}_2^\top \mathbf{P}_{ij} + \boldsymbol{\alpha}_3^\top (Z_{ij}\mathbf{P}_{ij}) \\
&\quad + \alpha_4 B_{ij} + \alpha_5 (Z_{ij} B_{ij}) + \alpha_6 G_{ij} + \alpha_7 L_{ij} + \boldsymbol{\delta}^\top \mathbf{C}_{ij}.
\end{aligned}
$$

2. **Counting-Process Cox Proportional Hazards (Task #16, `02_cox_survival.py`):** Models plies until each game's *first blunder* (8,354 events across 11,832 games; 266,570 intervals) via Kaplan–Meier log-rank tests and stratified time-varying Cox PH (`strata=perf_type`) with custom Lin–Wei player-clustered sandwich SEs and Schoenfeld/$\times\log(\text{ply})$ PH checks:

$$
h_i\big(t \mid \mathbf{X}_i(t)\big) = h_0(t)\exp\!\Big(\beta_1 \text{ConsecGames}_i + \beta_2 \text{LossStreak}_i + \beta_3 z_L(t) + \beta_4 z_{\log C}(t) + \beta_5 \text{Defend}_i(t) + \dots\Big).
$$

3. **Paired Pre-/Post-Blunder Timing (Task #17, `03_paired_wilcoxon.py`):** Extracts matched triplets $(t_{k-1}, t_k, t_{k+1})$ across 17,027 blunder windows (321 players) and runs two-sided Wilcoxon Signed-Rank tests with Holm–Bonferroni correction, rank-biserial $r_b$, and Hodges–Lehmann bootstrap 95% CIs at the *player median level* to avoid pseudoreplication.

### 4.2 Reproducible Analysis and Quantitative Results
```python
# Reproduce RQ3 MixedLM/GEE/Logit, Time-Varying Cox PH, and Paired Wilcoxon:
# python -m src.phase3_inference_py.00_prep_inference_panels
# python -m src.phase3_inference_py.01_mixed_effects
# python -m src.phase3_inference_py.02_cox_survival
# python -m src.phase3_inference_py.03_paired_wilcoxon
ctv.fit(panel, id_col="game_id", start_col="ply_start", stop_col="ply_stop",
        event_col="event", strata=["perf_type"])  # + Lin-Wei player-clustered SE
```

Table 4 and Figure 4 synthesize all three Phase 3 analyses:

- **Severe Zeitnot & Defensive Asymmetry:** Dropping below $30\text{s}$ on an *equal* board doubles $\Delta WP$ ($+0.0324$, $p = 1.2\times 10^{-225}$) and multiplies blunder odds by **$\text{OR} = 5.60$** (95% CI $[5.00, 6.27]$; $\text{OR} = 5.19$ at $\le 15\%$ clock). Playing Black adds a modest baseline penalty (GEE $\text{OR} = 1.11$, Cox $\text{HR} = 1.097$), yet under Zeitnot both colors collapse equally ($\text{Zeitnot} \times \text{Black}$ $\text{OR} = 0.90$, $p = 0.053$). Already-defending boards ($\le -100\text{ cp}$) show a *smaller* absolute blunder surge (interaction $\text{OR} = 0.21$, Cox $\text{HR} = 0.708$), while Berserk raises blunder odds **31%** ($\text{OR} = 1.31$).
- **Session Fatigue vs. Acute Tilt:** Prior loss streaks raise blunder risk (**+5.0% odds/loss** in clustered Logit, $\text{OR} = 1.050$, $p = 0.010$; game-grouped MixedLM $\hat{\beta} = +0.00127$, $p = 0.00033$; Cox $\text{HR} = 1.036$). Conversely, raw `consecutive_game_count` is slightly *protective* (Cox $\text{HR} = 0.988$, $p = 0.005$; KM median rises 44 $\to$ 46 $\to$ 50 plies, $p = 5.1\times 10^{-12}$). Complexity ($\text{HR} = 1.225$) and Elo ($\text{HR} = 0.749$) dominate hazard (C-index $= 0.617$).
- **Pause-Before-Blunder Timing Shift:** Across 321 players, movers spend **+1.0s longer** ($3\text{s} \to 4\text{s}$, $r_b = +0.783$, $p_{\text{Holm}} = 4.0\times 10^{-27}$) and burn **+1.19 pp more clock** ($r_b = +0.843$, $p_{\text{Holm}} = 7.2\times 10^{-38}$) on the blunder move, then snap back **$-1.0\text{s}$ faster** afterward ($r_b = -0.742$, $p_{\text{Holm}} = 1.4\times 10^{-23}$). Under Zeitnot ($\le 30\text{s}$), the pause vanishes ($p = 0.557$) and post-blunder moves rush sharply ($r_b = -0.271$, $p = 3.3\times 10^{-20}$).

<div class="table-caption"><strong>Table 4:</strong> RQ3 Triangulated Inference Summary — MixedLM/GEE/Logit (#15), Cox PH (#16), and Wilcoxon (#17).</div>

| RQ3 Predictor (Task #15 / #16) | GEE OR | Cox HR | $p$-value | Wilcoxon Pairing (Task #17) | HL $\Delta$ | $r_b$ | $p_{\text{Holm}}$ |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| Zeitnot ($\le 30\text{s}$, Equal board) | **5.60** | — | $<10^{-196}$ | Time: Pre $\to$ Blunder (Player) | **+1.0s** | **+0.783** | $4.0\times 10^{-27}$ |
| Zeitnot $\times$ Defending | 0.21 | 0.708$^\dagger$ | $<10^{-47}$ | Time: Blunder $\to$ Post (Player) | **$-1.0\text{s}$** | **$-0.742$** | $1.4\times 10^{-23}$ |
| Playing Black (Normal / Cox) | 1.11 | 1.097 | $<10^{-3}$ | Time: Pre $\to$ Post (Player) | 0.0s | +0.084 | 0.304 |
| Prior Loss Streak (+1 loss) | 1.050$^*$ | 1.036 | 0.010 / 0.059 | Burn Rate: Pre $\to$ Blunder | **+1.19 pp** | **+0.843** | $7.2\times 10^{-38}$ |
| Consecutive Games (+1 game) | 0.986$^*$ | 0.988 | 0.009 / 0.005 | Burn Rate: Pre $\to$ Post | +0.46 pp | +0.457 | $3.3\times 10^{-12}$ |
| Legal Moves (+1 SD) / Berserk | 1.12 / 1.31 | **1.225** / 1.03 | $<10^{-58}$ | Zeitnot: Blunder $\to$ Post (Move) | $-0.5\text{s}$ | $-0.271$ | $3.3\times 10^{-20}$ |

<div class="table-note">$^*$Player-clustered Logit OR (GEE OR = 1.021 / 0.990). $^\dagger$Main Cox HR for <code>is_defending</code> ($p = 2.1\times 10^{-15}$); Cox C-index $= 0.617$.</div>

<figure class="fig-pair">
  <div class="subfig-row">
    <div class="subfig">
      <img src="reports/figures/fig_defensive_asymmetry_zeitnot.png" style="max-height: 4.1cm;" alt="Defensive Asymmetry">
      <div class="subcap">(a) Marginal error &amp; blunder risk by posture/color (Task #15).</div>
    </div>
    <div class="subfig">
      <img src="reports/figures/fig_blunder_timing_shift.png" style="max-height: 4.1cm;" alt="Blunder Timing Shift">
      <div class="subcap">(b) Paired pre-/blunder/post-blunder timing shift (Task #17).</div>
    </div>
  </div>
  <figcaption><strong>Figure 4:</strong> RQ3 Behavioral Breakdown — (a) Zeitnot spikes blunder risk sharply on equal boards regardless of color while defending boards experience floor compression; (b) players pause longer on blunder moves before snapping back faster immediately afterward.</figcaption>
</figure>

### 4.3 Discussion and Limitations (RQ3)
Three mechanisms explain these patterns. First, **win-probability floor compression** resolves the defensive-asymmetry paradox: a player already at $\le -100\text{ cp}$ begins at $WP_{\text{before}} \le 0.409$, leaving less probability mass to drop $\ge 0.20$ in one move than on knife-edge equal boards ($WP \approx 0.50$). Second, the split between `prior_loss_streak` (+5% blunder odds/loss) and `consecutive_game_count` (HR $= 0.988$) exposes **survivor/warm-up selection**: well-performing players stay in longer sessions, whereas consecutive losses isolate genuine emotional tilt. Third, Task #17's Pause-Before-Blunder corroborates RQ1's Cognitive Freeze, while post-blunder rushing under Zeitnot captures acute panic spiraling.

## 5. RQ4: Unsupervised Behavioral Pacing Archetypes & Resilience

### 5.1 Introduction and Clustering / Validation Approach
In Track 5 (`01_pacing_archetypes.py`, `02_archetype_resilience.py`), we construct each player's 39-move normalized time-allocation curve ($m \in \{2,\dots,40\}$) from *non-Berserk* games across all players with $\ge 10$ qualifying games ($N = 262$ players; joined back to 11,468 games and 406,804 moves for validation):

$$
\bar{s}_{i,m} = \operatorname{mean}_{g \in \mathcal{G}_i}\!\left(\frac{T_{\text{spent},i,g,m}}{\text{Clock}_{\text{init},g}}\right), \qquad i \in \{1,\dots,262\},\; m \in \{2,\dots,40\}.
$$

Only 1 of 10,218 cells (0.01%) was missing (column median imputed). After z-standardization, PCA retains $d = 16$ components (80.23% variance; 3D scree elbow 50.15%: PC1 31.6% depth, PC2 11.4% front- vs. back-loading, PC3 7.1% bookend vs. middlegame). We sweep K-Means ($K \in \{2,\dots,6\}$, `seed=2010`), validate against GMM via Adjusted Rand Index (ARI), and **strictly exclude $\Delta WP$ and $Y_{\text{blunder}}$ from clustering** to enable unbiased player-level Kruskal–Wallis validation.

### 5.2 Reproducible Analysis: Three Archetypes and Zeitnot Resilience
```python
# Reproduce RQ4 PCA + K-Means/GMM pacing archetypes & unbiased external validation:
# python -m src.phase5_clustering_py.01_pacing_archetypes
# python -m src.phase5_clustering_py.02_archetype_resilience
pcs = PCA(random_state=2010).fit_transform(StandardScaler().fit_transform(pacing_mat))
labels = KMeans(n_clusters=3, n_init=50, random_state=2010).fit_predict(pcs[:, :16])
```

$K^* = 3$ sits at the sharpest inertia elbow ($\Delta = -737.6$ vs. $-374.9$), achieves **exact $\text{ARI} = 1.0000$ invariance** between 16D and 3D PCA, peaks in K-Means vs. GMM agreement ($\text{ARI} = 0.728$ in 3D diag; $0.502$ in 16D spherical), and reveals three crisp behavioral archetypes (Table 5, Figure 5).

<div class="table-caption"><strong>Table 5:</strong> RQ4 External Validation of the Three Pacing Archetypes ($262$ Players, $406{,}804$ Joined Moves).</div>

| Archetype | $n$ | Clock M40 | Mean Elo | % Inc. | % Zeitnot | Normal Bl. | Zeitnot Bl. (Pooled) | Degrad. $\Delta$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Intuitive Blitzers** | 86 | 61.5% | 1906 | 4.3% | **5.1%** | 4.36% | 5.67% (**5.27%**) | +1.27 pp |
| **Steady Calculators** | 132 | 83.0% | **1985** | 6.4% | 10.5% | **4.26%** | 6.07% (5.64%) | **+1.85 pp** |
| **Time-Trouble Addicts** | 44 | 97.4% | 1762 | **27.4%** | 11.5% | 4.63% | 4.84% (5.63%) | +0.21 pp |
| *Kruskal–Wallis $H$ ($p$)* | — | — | 15.0 (.0006) | — | **48.0 ($<10^{-10}$)** | 1.25 (.534) | 4.63 (.099) | **6.44 (.040)** |

<figure class="fig-pair">
  <div class="subfig-row">
    <div class="subfig">
      <img src="reports/figures/fig_archetype_pacing_curves.png" style="max-height: 4.0cm;" alt="Pacing Curves">
      <div class="subcap">(a) PCA cluster separation &amp; 40-move pacing curves.</div>
    </div>
    <div class="subfig">
      <img src="reports/figures/fig_archetype_resilience.png" style="max-height: 4.0cm;" alt="Archetype Resilience">
      <div class="subcap">(b) Normal vs. Zeitnot blunder degradation by archetype.</div>
    </div>
  </div>
  <figcaption><strong>Figure 5:</strong> RQ4 Behavioral Pacing Archetypes ($K^*=3$, $N=262$ players): (a) Intuitive Blitzers conserve 38.5% of their clock through Move 40 while Time-Trouble Addicts front-load middlegame calculation; (b) Steady Calculators suffer the sharpest drop under $\le 30\text{s}$ ($p = 0.040$).</figcaption>
</figure>

### 5.3 Discussion and Limitations (RQ4)
**Intuitive Blitzers** ($n=86$, 61.5% clock spent by Move 40) are the **most practically resilient**: they spend less than half as many moves in Zeitnot (5.1% vs. 10.5–11.5%, $p = 3.8\times 10^{-11}$) and achieve the lowest pooled Zeitnot blunder rate (5.27%). Conversely, **Steady Calculators** ($n=132$, highest Elo at 1985, best Normal-time play) suffer the **sharpest Zeitnot collapse** ($+1.85$ pp player / $+1.70$ pp pooled, $p = 0.040$), confirming Kahneman's System 2 fragility under sudden-death time scarcity. **Time-Trouble Addicts** ($n=44$, Elo 1762) exhibit a smaller delta ($+0.21$ pp) only because they start from the highest Normal blunder rate (4.63%) and play **27.4%** of moves with increment. Limiting clustering to $\ge 10$ non-Berserk games excluded 61 lower-activity players, a mild sample-size trade-off.

## 6. Conclusion, Synthesis, and Future Extensions

Synthesizing all five tracks yields a unified empirical model of bounded rationality under time pressure:

1. **Non-Linear Time–Complexity Collapse (RQ1):** Time scarcity and tactical branching interact synergistically ($\hat{\beta}_{C\times L} = -0.00189, p = 2.2\times 10^{-40}$; exact TreeSHAP interaction $+0.00184$ vs. $-0.00177\;\Delta WP$), enabling XGBoost to more than double linear $R^2$ (0.0968 vs. 0.0414).
2. **Proportional Panic Law & Early Warning (RQ2):** Panic scales proportionally at **10–12% remaining clock** ($23\text{s}$ in 3+0, $36\text{s}$ in 5+0, $60\text{s}$ in 10+0), while pre-move XGBoost achieves 0.819 ROC-AUC (3.80$\times$ PR-AUC lift; 1.58$\times$ from rhythm alone), flagging 39.6% of blunders in just 10% of moves.
3. **Floor Compression, Acute Tilt & Cognitive Freeze (RQ3):** Zeitnot multiplies blunder odds 5.60$\times$ on equal boards symmetrically across colors, prior loss streaks add +5% blunder odds/loss while session length reflects survivor warm-up, and players pause +1.0s longer on blunder moves before rushing afterward.
4. **System 2 Fragility vs. Pacing Resilience (RQ4):** Three robust archetypes emerge ($K^*=3$, $\text{ARI}=1.000$); *Intuitive Blitzers* stay resilient by conserving clock, while high-Elo *Steady Calculators* crash hardest when forced into Zeitnot.

**Practical Impact & Extensions.** Coaching apps can deploy calibrated Set B1/B2 risk alerts near a player's 12% clock threshold, especially after a prior in-game blunder. Future work can incorporate opening-book novelty depth and instrumental-variable designs (e.g., tournament Berserk incentives) to isolate causal thinking-time returns free from position-difficulty confounding.

## 7. Data Science Lifecycle Reflection and Reproducibility

Our project followed the Data Science Life Cycle iteratively across five linked phases:

- **Problem Framing $\to$ Acquisition:** Stratified Lichess API snowball sampling with HTTP 429 exponential backoff and idempotent NDJSON resume ensured balanced skill coverage without multi-gigabyte dumps.
- **Auditing $\to$ Pure-Python Deterministic Cleaning:** Auditing exposed 96 mis-labeled focal games, 2,536 Berserk half-clock games ($I_{\text{eff}}=0$), and zero stochastic missingness—allowing us to drop R/MICE in favor of one unified, zero-null Python dataset (`moves_nulls_handled.parquet`).
- **Modeling $\to$ Diagnostics-Driven Refinements:** Skewed MixedLM residuals prompted GEE/Logit validation; Cox Schoenfeld violations prompted $\times\log(\text{ply})$ sensitivity models; Windows Python 3.13 `shap` hangs prompted native C++ TreeSHAP (`pred_contribs=True`, exact to $<9\times 10^{-6}$, 20$\times$ faster).
- **One-Line Reproducibility:** All settings live in `config/config.yaml` (`random_seed: 2010`). Running one command verifies/regenerates all pipeline artifacts (37/37 manifest artifacts) and dynamically rebuilds `report.md` and `docs/DATA2010_Group7_Final_Report.pdf` directly from the 17 live CSVs:

```bash
python run_repro.py --from-phase 2 --with-report   # Full pipeline + report.md + PDF
python generate_report.py                          # Live-CSV report.md + PDF rebuild
```

<!-- PAGEBREAK -->

## Team Contribution Statement

Group 7 collaborated via a shared GitHub repository (`plinh123/data2010-group7-chess-zeitnot`), a milestone tracker, and strict Parquet/YAML interfaces so Tracks 3, 4, and 5 could run in parallel on the identical cleaned panel (`data/processed/moves_nulls_handled.parquet`). Table 6 documents each member's roles and deliverables.

<div class="table-caption"><strong>Table 6:</strong> Group 7 Roles, Track Ownership, Code Deliverables, and Report Responsibilities.</div>

| Member | Role / GitHub | Primary Code Deliverables & Report Responsibilities |
| :--- | :--- | :--- |
| **Do Phuong Linh** | Team Leader (`@plinh123`) | Led project framing, repository/config setup, Phase 1 Lichess API ingestion & 3NF SQLite/session architecture (`phase1_ingestion_py/`), Phase 2 math formulation & deterministic null handling (`02_handle_nulls.py`), Track 3 Task #15 hierarchical mixed-effects/GEE/Logit (`01_mixed_effects.py`), Track 5 PCA/K-Means/GMM pacing archetypes & resilience (`phase5_clustering_py/`), end-to-end reproducibility runner (`run_repro.py`), slides, and final report integration. |
| **Nguyen Ha My** | Statistical Inference (`@Moriarty2011`) | Co-authored Phase 2 missingness audit (`null_handling_audit.csv`), co-built Track 3 analytical panels (`00_prep_inference_panels.py`), led Task #16 Cox Proportional Hazards survival analysis (`02_cox_survival.py`: Kaplan–Meier, time-varying & game-level Cox PH, Schoenfeld diagnostics, forest & survival figures), and authored RQ3 survival narrative. |
| **Tran Tuan Phong** | Cleaning & Non-Parametric Tests (`@tpdangcap`) | Co-authored Phase 2 filtering, Stockfish regex parsing, Berserk/lag clock cleaning (`01_audit_clean.py`), co-built Track 3 analytical panels, led Task #17 paired pre-/post-blunder Wilcoxon Signed-Rank testing (`03_paired_wilcoxon.py`: player/move/disjoint sensitivity, Holm–Bonferroni, Hodges–Lehmann CIs, timing-shift figure), and authored RQ3 timing-shift narrative. |
| **Le Cong Duy** | Supervised ML Co-Lead (`@Dayellowthing`) | Co-authored Phase 2 cleaning & audit rules (`01_audit_clean.py`), co-led Track 4 supervised ML architecture: Task #18 leakage-free player-grouped CV harness & feature contracts (`cv_utils.py`), Task #19 RQ1 continuous regression benchmark (`01_rq1_regression.py`: Dummy, Ridge, LightGBM, XGBoost, subgroup diagnostics, 2D PDP surfaces), and RQ1 ML interpretation. |
| **Lam Minh Tuan** | ML & Explainability Co-Lead (`@pery1812`) | Supported Track 3 panel preparation and survival checks, co-led Track 4 RQ2 early-warning blunder classification (`02_rq2_classification.py`: Set B1 rhythm-only vs. Set B2 full pre-move ablation, Platt calibration, threshold trade-offs), Task #21 exact TreeSHAP explainability & critical panic clock discovery (`03_shap_panic_threshold.py`), and RQ2 interpretation. |

### Collaboration Workflow and Team Issue Audit
- **Integration & Quality Assurance:** Every track consumed the identical deterministic `moves_nulls_handled.parquet` snapshot and shared `random_seed = 2010` in `config/config.yaml`. Merges were validated against `run_repro.py --verify-only` and `generate_report.py` so all pipeline artifacts and report metrics stayed synchronized and conflict-free.
- **Schedule & Technical Adjustments:** During the final week, Track 4 integration faced Windows Python 3.13 `shap` compatibility hangs and Overleaf compile timeouts. The team coordinated proactively to adopt native C++ TreeSHAP (`pred_contribs=True`), unify all deliverables on `main`, and build a zero-TeX, one-line reproducible `report.md` $\to$ PDF workflow. All five members contributed meaningfully to code, analysis, and final report preparation, with no unresolved team contribution issues to report.

<!-- PAGEBREAK -->

## Individual Reflections

### Do Phuong Linh — *Team Leader - Ingestion Architecture, Mixed-Effects (Task #15), Track 5 & Reproducibility* (152 words)

Leading Group 7 taught me that rigorous data science depends far more on disciplined pipeline design than on fitting complex models. Early in the project, we initially planned an R/MICE cleaning workflow alongside Python ML. Auditing the Lichess dataset revealed that every apparent missing value had a deterministic domain cause—terminal checkmates (`#`), sub-second clock floors, draws, and ply-3 opening clock starts—allowing us to unify the entire repository in pure Python with zero stochastic imputation noise. Implementing the hierarchical mixed-effects models (Task #15) and the unsupervised pacing archetypes (Track 5) also challenged my assumptions: rather than already-losing positions suffering the largest Zeitnot collapse, equal boards showed the steepest blunder spike (OR = 5.60) due to win-probability floor compression, while highest-rated Steady Calculators degraded fastest once forced below 30 seconds. Building `run_repro.py` with SHA-256 verification gave our team confidence that every number and figure in this report is deterministically reproducible with a single command.

### Nguyen Ha My — *Statistical Inference Lead - Null Audit & Cox Survival Analysis (Task #16)* (159 words)

Working on Track 2 missingness diagnostics and leading Task #16 (Cox Proportional Hazards survival analysis) deepened my appreciation for time-to-event modeling in behavioral data. Structuring 11,832 games into a 266,570-row counting-process panel up to each player's first blunder required careful censoring rules and strict alignment of time-varying covariates (pre-move clock, legal moves, and defensive posture). One of my biggest surprises was how strongly observational selection shapes session-fatigue metrics: Kaplan-Meier curves showed median survival rising from 44 plies in Game 1 to 50 plies in Games 4+, with a slight negative hazard ratio (HR = 0.988), suggesting that tilt-prone players quit early while focused players continue. Checking Schoenfeld residuals also proved essential: detecting non-proportionality in rating and defensive posture led us to fit time-interaction sensitivity models, confirming that board complexity (HR = 1.225) and skill remain robust drivers of blunder timing. Collaborating through clean Parquet interfaces and GitHub PRs kept Track 3 tightly synced with the rest of the pipeline.

### Tran Tuan Phong — *Data Cleaning & Non-Parametric Inference Lead - Phase 2 Cleaning & Paired Wilcoxon (Task #17)* (137 words)

My primary focus spanned Phase 2 Stockfish evaluation parsing, thinking-time cleaning (`01_audit_clean.py`), and Task #17's paired Wilcoxon Signed-Rank analysis of pre- versus post-blunder pacing. Cleaning Lichess clock logs exposed subtle edge cases—such as 2,536 Berserk half-clock games with zeroed increments and 95 negative thinking durations caused by network lag compensation—that would have silently corrupted downstream burn-rate features if left unchecked. In Task #17, pairing 17,027 blunder windows across 321 players revealed a striking behavioral pattern we termed the Cognitive Freeze: under normal time, players actually spend +1.0 second longer (rank-biserial r = +0.783) on the blunder move itself before snapping back faster on the following move, whereas under acute Zeitnot that pause vanishes and post-blunder moves accelerate sharply. Running player-level, disjoint-window, and Holm-Bonferroni sensitivity checks taught me how to defend behavioral findings against pseudoreplication and multiple-testing bias.

### Le Cong Duy — *Supervised ML Co-Lead - Phase 2 Cleaning, CV Harness (Task #18) & RQ1 Regression (Task #19)* (128 words)

Contributing to Phase 2 cleaning and co-leading Track 4's leakage-free validation harness (`cv_utils.py`) and RQ1 continuous regression benchmark (`01_rq1_regression.py`) gave me hands-on experience designing production-grade tabular ML evaluations. In chess move data, naive random splits leak both player style and game trajectory across folds; enforcing strict 5-fold player-grouped GroupKFold with programmatic zero-overlap checks across players, games, and sessions—plus inner player-grouped holdouts for early stopping—ensured honest out-of-fold metrics. Comparing Dummy, Ridge, LightGBM, and XGBoost on 418,631 moves demonstrated why non-linear tree interactions matter in human decision modeling: XGBoost more than doubled linear Ridge's explained variance (R² = 0.0968 vs. 0.0414) and reduced high-error tail MAE by 12.35%. Visualizing the 2D partial dependence surfaces and TreeSHAP interaction matrices helped bridge black-box ML predictions with the statistical interactions from Track 3.

### Lam Minh Tuan — *Supervised ML & Explainability Co-Lead - RQ2 Early-Warning (Task #20) & TreeSHAP (Task #21)* (132 words)

Co-leading Task #20 (pre-move blunder early-warning) and Task #21 (TreeSHAP panic clock discovery) taught me how critical strict temporal feature boundaries and calibration are under severe class imbalance (4.28% blunders). Designing the Set B1 (strict rhythm-only) versus Set B2 (full pre-move context) ablation confirmed that pure thinking rhythm already lifts blunder detection 1.58× above baseline, while adding pre-move board context pushes XGBoost to 0.819 ROC-AUC and 3.80× PR-AUC lift with near-perfect calibration (ECE = 0.0014). Equally rewarding was discovering that native C++ TreeSHAP combined with 1-knot piecewise changepoint regression uncovered a proportional 10–12% relative-clock panic threshold (23s in 3+0, 36s in 5+0, 60s in 10+0) rather than a single fixed 30-second rule. This project showed me how explainable ML can turn predictive models into concrete scientific insights about human cognition under pressure.


<!-- PAGEBREAK -->

## References

<div class="references">
<p>Bates, D., Mächler, M., Bolker, B., &amp; Walker, S. (2015). Fitting linear mixed-effects models using lme4. <em>Journal of Statistical Software</em>, 67(1), 1–48.</p>
<p>Chassy, P., &amp; Gobet, F. (2011). Measuring chess experts' single-use sequence knowledge: An archival study of departure from 'theoretical' openings. <em>PLoS ONE</em>, 6(11), e26692.</p>
<p>Chen, T., &amp; Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In <em>Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining</em> (pp. 785–794).</p>
<p>Cox, D. R. (1972). Regression models and life-tables. <em>Journal of the Royal Statistical Society: Series B</em>, 34(2), 187–202.</p>
<p>Davidson-Pilon, C. (2019). <em>lifelines</em>: Survival analysis in Python. <em>Journal of Open Source Software</em>, 4(40), 1317.</p>
<p>Glickman, M. E. (1995). The Glicko system. <em>Boston University Technical Report</em>.</p>
<p>Holm, S. (1979). A simple sequentially rejective multiple test procedure. <em>Scandinavian Journal of Statistics</em>, 6(2), 65–70.</p>
<p>Hubert, L., &amp; Arabie, P. (1985). Comparing partitions. <em>Journal of Classification</em>, 2(1), 193–218.</p>
<p>Kahneman, D. (2011). <em>Thinking, Fast and Slow</em>. Farrar, Straus and Giroux.</p>
<p>Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., &amp; Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In <em>Advances in Neural Information Processing Systems</em> (Vol. 30, pp. 3146–3154).</p>
<p>Liang, K.-Y., &amp; Zeger, S. L. (1986). Longitudinal data analysis using generalized linear models. <em>Biometrika</em>, 73(1), 13–22.</p>
<p>Lichess.org. (2023). <em>Lichess Accuracy &amp; Win Probability Formula</em> and <em>Public REST API Documentation</em>. https://lichess.org/api</p>
<p>Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., &amp; Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. <em>Nature Machine Intelligence</em>, 2(1), 56–67.</p>
<p>McIlroy-Young, R., Sen, S., Kleinberg, J., &amp; Anderson, A. (2020). Aligning superhuman AI with human behavior: Chess as a model system. In <em>Proceedings of the 26th ACM SIGKDD Conference</em> (pp. 1677–1687).</p>
<p>Muggeo, V. M. R. (2003). Estimating regression models with unknown break-points. <em>Statistics in Medicine</em>, 22(19), 3055–3071.</p>
<p>Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In <em>Advances in Large Margin Classifiers</em> (pp. 61–74). MIT Press.</p>
<p>Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. <em>Journal of Computational and Applied Mathematics</em>, 20, 53–65.</p>
<p>Seabold, S., &amp; Perktold, J. (2010). <em>statsmodels</em>: Econometric and statistical modeling with Python. In <em>Proceedings of the 9th Python in Science Conference</em> (pp. 92–96).</p>
<p>Simon, H. A. (1955). A behavioral model of rational choice. <em>The Quarterly Journal of Economics</em>, 69(1), 99–118.</p>
<p>Wilcoxon, F. (1945). Individual comparisons by ranking methods. <em>Biometrics Bulletin</em>, 1(6), 80–83.</p>
</div>

<!-- PAGEBREAK -->

## Appendix: Supplementary Diagnostics and Cleaning Audit

<div class="table-caption"><strong>Table A1:</strong> Phase 2 Deterministic Cleaning &amp; Null-Handling Audit (<code>cleaning_audit.csv</code>, <code>null_handling_audit.csv</code>).</div>

| Pipeline Stage / Null Column | Count Affected | Remaining Nulls | Deterministic Rule Applied |
| :--- | ---: | ---: | :--- |
| Raw Lichess Parquet $\to$ Clean Panel | 874,258 $\to$ 418,631 | 0 | Drop $<10$ plies (7 g), incomplete seq (200 g), ply 1–2, non-focal |
| Focal Flag Repair / Berserk / Lag | 3,458 / 2,536 / 95 | 0 | Re-align 96 games; Berserk $I_{\text{eff}}=0$; clamp negative lag to 0s |
| `eval_after` (Terminal Mates) | 645 rows | 0 | `move_san` ending in `#` $\to$ `#0`, $+10{,}000\text{ cp}$ ($+1{,}000$ clipped) |
| `burn_rate` (Sub-Second Clock) | 280 rows | 0 | Apply $0.5\text{s}$ denominator floor: $T_{\text{spent}} / \max(\text{Clock}_{t-1}, 0.5)$ |
| `winner` / `opp_prev_time` | 25,577 / 5,933 | 0 | Draws $\to$ `draw`; ply-3 White turn $\to 0.0\text{s}$ + missingness indicator flag |

<figure class="fig-grid4">
  <div class="subfig-row">
    <div class="subfig">
      <img src="reports/figures/fig_cox_forest_hr.png" style="max-height: 6.2cm;" alt="Cox PH Forest">
      <div class="subcap">(a) Task #16 Cox PH Hazard Ratios (player-clustered 95% CI).</div>
    </div>
    <div class="subfig">
      <img src="reports/figures/fig_shap_summary_rq1_rq2.png" style="max-height: 6.2cm;" alt="TreeSHAP Summary">
      <div class="subcap">(b) Task #21 Exact TreeSHAP beeswarm (RQ1 &amp; RQ2 Full).</div>
    </div>
  </div>
  <div class="subfig-row" style="margin-top: 6pt;">
    <div class="subfig">
      <img src="reports/figures/fig_shap_interaction_clock_complexity.png" style="max-height: 6.2cm;" alt="Clock x Complexity Interaction">
      <div class="subcap">(c) Task #21 Exact TreeSHAP Clock &times; Complexity interaction.</div>
    </div>
    <div class="subfig">
      <img src="reports/figures/fig_mixed_effects_qq.png" style="max-height: 6.2cm;" alt="MixedLM Residual QQ">
      <div class="subcap">(d) Task #15 MixedLM residual Q–Q justifying GEE/Logit.</div>
    </div>
  </div>
  <figcaption><strong>Figure A1:</strong> Supplementary validation diagnostics across Phase 3 (Cox PH &amp; MixedLM Q–Q) and Phase 4 (Exact TreeSHAP beeswarm &amp; pairwise interaction matrix).</figcaption>
</figure>
