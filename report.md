<div class="title-block">
  <div class="course-line">DATA2010: Data Science Programming (Final Project Report)</div>
  <h1 class="report-title">Modeling Human Decision Breakdown Under Time Pressure in Chess</h1>
  <div class="authors"><strong>Group 7:</strong> Do Phuong Linh (Leader), Nguyen Ha My, Tran Tuan Phong, Le Cong Duy, Lam Minh Tuan</div>
  <div class="meta-line">Repository: <a href="https://github.com/plinh123/data2010-group7-chess-zeitnot">github.com/plinh123/data2010-group7-chess-zeitnot</a> &nbsp;|&nbsp; December 2026</div>
</div>

**Abstract.** Human decision-making degrades non-linearly when time becomes scarce, forcing a shift from deliberate calculation (System 2) to rapid pattern intuition (System 1). Using **418,631** Stockfish-evaluated chess moves across **323** stratified Lichess players, we integrate hierarchical statistical inference, leakage-free gradient boosted machines, exact TreeSHAP explainability, and unsupervised pacing clustering to answer four research questions (RQ1 to RQ4). We show that severe time trouble (Zeitnot, $\le 30\text{s}$) multiplies catastrophic blunder odds by **5.60$\times$** on equal boards; that pre-move gradient boosted models achieve **0.819** ROC-AUC (**3.80$\times$** PR-AUC lift); that exact TreeSHAP changepoints uncover a proportional **10-12%** relative-clock panic law (**23s** in 3+0, **36s** in 5+0, **60s** in 10+0); and that players separate into three pacing archetypes where Intuitive Blitzers stay most resilient while Steady Calculators suffer the sharpest Zeitnot collapse (**+1.85 pp**).

## 1. Introduction, Dataset, and Mathematical Formulation

### 1.1 Motivation and Project Objectives
High-stakes human decisions, from emergency triage to algorithmic trading, frequently occur under acute time constraints. Dual-process cognitive theory (Kahneman, 2011) characterizes this transition as a forced collapse from slow, rule-based deliberation (System 2) to fast, heuristic intuition (System 1), constrained by bounded rationality (Simon, 1955). Online chess provides an ideal natural laboratory: every move carries an exact clock timestamp, an exact branching complexity (`legal_moves_count`), and an objective ground-truth quality metric via Stockfish evaluations. Rather than predicting match winners, we model when and why players crack under pressure across four linked questions:

1. RQ1 (Time Scarcity $\times$ Complexity Trade-Off): How do remaining clock, thinking duration, and tactical complexity interact to determine continuous decision error ($\Delta WP$)?
2. RQ2 (Early-Warning Blunder Prediction & Panic Threshold): Can a pre-move classifier forecast an imminent blunder ($\Delta WP \ge 0.20$) from recent thinking rhythm alone vs. full pre-move context, and at what exact clock threshold does panic begin?
3. RQ3 (Cognitive Fatigue, Defensive Asymmetry & Timing Shift): Do consecutive games or prior loss streaks elevate blunder risk? Are players more vulnerable when playing Black or defending under Zeitnot, and how does pacing shift immediately around a blunder?
4. RQ4 (Behavioral Pacing Archetypes): What natural time-allocation archetypes emerge from players' 40-move pacing curves, and which archetype is most resilient under time pressure?

### 1.2 Dataset Origin, Deterministic Cleaning, and Limitations
We collected Blitz and Rapid game streams from the Lichess Public REST API (`evals=true`, `clocks=true`) via stratified snowball sampling (`seed_players.py`, `fetch_lichess.py`) across four Elo skill brackets (`1300-1599`, `1600-1899`, `1900-2199`, `2200+`). Raw NDJSON streams were parsed ply-by-ply with `python-chess` (`parse_moves.py`), grouped into chronological sessions using a 30-minute inactivity gap (`build_sessions.py`), stored in a normalized SQLite database, and exported to `raw_moves.parquet`.

In Phase 2 (`01_audit_clean.py`, `02_handle_nulls.py`), we replaced our initial R/MICE draft with a deterministic pure-Python cleaning pipeline after auditing confirmed that every missing field had a domain cause rather than random missingness. Specifically, we repaired mis-flagged focal rows, removed aborted games, incomplete sequences, opening plies before clocks start, and non-focal rows after self-joining opponent clocks, adjusted Berserk half-clock games ($I_{\text{eff}}=0$) and negative lag artifacts, and deterministically resolved terminal checkmates, sub-second burn rates, draw winners, and opening opponent-time fields (full row-by-row audit in Table A2). The final zero-null master panel (`data/processed/moves_nulls_handled.parquet`, Table 1) holds **418,631** focal moves across **11,832** games and **323** players, with a **4.28%** overall blunder rate.

Dataset Limitations: (1) Blitz accounts for **87.1%** of moves vs. **12.9%** Rapid, so every model controls for format and runs stratified checks. (2) Thinking time is observational rather than randomized, introducing position-difficulty confounding diagnosed in RQ1 and RQ3. (3) Lichess cloud Stockfish evaluations vary slightly in search depth across games.

### 1.3 Mathematical Formulation of Decision Error and Pacing
White-perspective Stockfish scores are mapped to mover-perspective centipawns ($c_{\text{self}} = c_{\text{white}}$ for White, $-c_{\text{white}}$ for Black; forced mates `#n` mapped to $\pm 10{,}000\text{ cp}$) and converted to Win Probability via Lichess's logistic transform:

$$
\begin{aligned}
WP(c) &= \frac{1}{1 + \exp(-0.00368208\,c)}, & \Delta WP_t &= \max\!\big(0,\; WP_{\text{before},t} - WP_{\text{after},t}\big), \\
Y_{\text{blunder},t} &= \mathbb{I}(\Delta WP_t \ge 0.20), & T_{\text{spent},t} &= \max\!\big(0,\; \text{Clock}_{t-1} - \text{Clock}_t + I_{\text{eff}}\big), \\
R_{\text{burn},t} &= \frac{T_{\text{spent},t}}{\max(\text{Clock}_{t-1},\, 0.5)}, & F_{\text{clock},t} &= \frac{\text{Clock}_{t-1}}{\text{Clock}_{\text{init}}}.
\end{aligned}
$$

Board posture before move $t$ is classified from $c_{\text{before,self}}$ as Defending ($\le -100\text{ cp}$), Equal ($[-100, +100]\text{ cp}$), or Initiative ($\ge +100\text{ cp}$). Severe time trouble (Zeitnot) is defined primarily as $\text{Clock}_{t-1} \le 30\text{s}$ (**9.98%** of moves, Table 1), alongside a relative $\le 15\%$ clock sensitivity check.

<div class="table-caption"><strong>Table 1:</strong> Analytic Dataset Baseline Stratified by Skill Tier, Format, and Time Pressure ($N = 418,631$).</div>

| Skill Tier | Players | Moves | Mean $\Delta WP$ | Blunder % | Stratum | Games | Moves | Mean $\Delta WP$ | Blunder % |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 1300-1599 | 77 | 76,425 | 0.0447 | 5.77% | Overall | 11,832 | 418,631 | 0.0366 | 4.28% |
| 1600-1899 | 83 | 87,428 | 0.0394 | 4.63% | Normal ($>30\text{s}$) | 11,832 | 376,842 | 0.0365 | 4.14% |
| 1900-2199 | 79 | 94,453 | 0.0358 | 4.11% | Zeitnot ($\le 30\text{s}$) | 3,577 | 41,789 | 0.0370 | 5.58% |
| 2200+ | 84 | 160,325 | 0.0316 | 3.48% | Blitz / Rapid | 10,247 / 1,585 | 87.1% / 12.9% | 0.0366 / 0.0361 | 4.28% / 4.26% |

## 2. RQ1: Time Scarcity, Deliberation, and Complexity Trade-Off

### 2.1 Introduction and Approach
Understanding how remaining clock, deliberation duration, and tactical branching jointly determine error magnitude ($\Delta WP$) requires both parametric interaction testing (accounting for repeated moves within players and games) and non-linear supervised modeling:

- Hierarchical Linear Mixed-Effects (Model 1A, `src/phase3_inference_py/01_mixed_effects.py`): Fits a REML random-intercept model grouped by `focal_player_id` (with a `game_id` nested check) interacting standardized log-clock ($z_{\log C}$), log-thinking time ($z_{\log T}$), and legal moves ($z_L$), controlling for Elo, rating difference, format, increment, and Berserk status (all VIF $< 5$, Table 2):

$$
\begin{aligned}
\Delta WP_{ij} &= \beta_0 + \beta_1 z_{\log C} + \beta_2 z_{\log T} + \beta_3 z_L + \beta_4(z_{\log C} z_{\log T}) + \beta_5(z_{\log C} z_L) \\
&\quad + \beta_6(z_{\log T} z_L) + \beta_7(z_{\log C} z_{\log T} z_L) + \boldsymbol{\gamma}^\top \mathbf{X}_{ij} + u_j + \varepsilon_{ij}, \quad u_j \sim \mathcal{N}(0, \tau^2).
\end{aligned}
$$

- Leakage-Free Regression (`cv_utils.py`, `01_rq1_regression.py`): Benchmarks `DummyRegressor`, `Ridge`, `LightGBM`, and `XGBoost` on Feature Set A (verified free of post-move leakage) under 5-fold player-grouped `GroupKFold` with zero player, game, or session overlap and inner holdouts for early stopping. Models are compared on out-of-fold RMSE, $R^2$, and High-Error Tail MAE ($\Delta WP \ge 0.10$), then interpreted with 2D partial dependence surfaces and exact C++ TreeSHAP interactions.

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

Variance decomposition confirms roughly **4$\times$** stronger clustering at the game level than the player level, validating our dual-grouping checks, and all mixed-effects models converged cleanly. As detailed in Table 2, scarce clock and high tactical branching both elevate error, and their strongly significant negative interaction confirms that time pressure disproportionately amplifies mistakes in complex positions, whereas clock increment consistently buffers error.

<div class="table-caption"><strong>Table 2:</strong> RQ1 Results: MixedLM 1A Key Interactions (Left) and 5-Fold Player-Grouped ML Benchmarks (Right).</div>

| MixedLM 1A Term | $\hat{\beta}$ | $z$ | $p$ | ML Model (Set A) | OOF RMSE | OOF $R^2$ | Tail MAE | $\Delta$RMSE |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| $z_{\log(\text{clock})}$ | $-0.00879$ | $-46.4$ | $<10^{-300}$ | Dummy (Mean) | 0.08315 | 0.0000 | 0.1989 | 0.00% |
| $z_{\log(\text{time spent})}$ | $+0.01329$ | $+91.6$ | $<10^{-300}$ | Ridge (Linear) | 0.08141 | 0.0414 | 0.1895 | +2.09% |
| $z_{\text{legal moves}}$ | $+0.00777$ | $+53.5$ | $<10^{-300}$ | LightGBM | 0.07910 | 0.0951 | 0.1756 | +4.87% |
| $z_{\log C} \times z_L$ | $-0.00189$ | $-13.3$ | $2.2\times 10^{-40}$ | XGBoost | **0.07902** | **0.0968** | **0.1743** | **+4.96%** |
| $z_{\log C} \times z_{\log T} \times z_L$ | $-0.00068$ | $-5.6$ | $2.3\times 10^{-8}$ | MixedLM Fit | Marg. $R^2$ | 4.08% | Max VIF | 1.57 |

In supervised prediction, XGBoost outperforms all baselines across every Elo tier and time control (Table 2), explaining **2.34$\times$** more variance than linear Ridge ($R^2$ = **0.0968**) and cutting high-error Tail MAE by **12.35%**. Figure 1 shows predicted error remaining low on simple boards with abundant clock, yet tripling past **0.095** when low clock collides with dense tactical branching. Exact TreeSHAP interactions (Figure A1c) confirm a clean sign flip under Zeitnot: high-complexity boards incur a sharp interaction penalty, while simple positions remain buffered against time scarcity.

<figure class="fig-single">
  <img src="reports/figures/fig_rq1_time_complexity_surface.png" style="width: 100%; max-height: 7.4cm;" alt="RQ1 2D PDP Surfaces">
  <figcaption><strong>Figure 1:</strong> RQ1 XGBoost 2D Partial Dependence surfaces ($N=3{,}500$ stratified moves): (A) acute non-linear error surge where low clock ($<30\text{s}$) meets high branching complexity; (B) deliberation surface illustrating position-difficulty confounding and extreme error when burning $>10\text{s}$ under low clocks.</figcaption>
</figure>

### 2.3 Discussion and Limitations (RQ1)
The positive thinking-time slope (Table 2 and Figure 1B) does not mean deliberation causes error. Instead, it reflects position-difficulty confounding (Cognitive Freeze), because players spend longest on hidden tactical traps where blunder risk is inherently high, yet fail when the clock truncates calculation. Furthermore, XGBoost's **2.34$\times$** $R^2$ advantage over Ridge proves breakdown follows sharp non-linear thresholds, directly motivating RQ2.

## 3. RQ2: Pre-Move Blunder Early-Warning & Critical Panic Clock

### 3.1 Introduction and Anti-Leakage Ablation Approach
Actionable real-time coaching requires predicting $Y_{\text{blunder},t}$ strictly before move $t$ is played (`02_rq2_classification.py`) under 5-fold player-grouped `StratifiedGroupKFold` with zero overlap across players, games, or sessions:

- Set B1 (Strict Rhythm-Only): Uses only pre-move clock, strictly causal lagged thinking times and rolling burn-rate trends, cumulative pre-move time, opponent's previous think time, time control, and session fatigue. Excludes all board evaluations, legal moves, Elo, and current move duration.
- Set B2 (Full Pre-Move Context): Adds pre-move board evaluation, defensive posture, legal move count, piece color, Elo ratings, and strictly prior in-game blunders, still with zero current-move or post-move leakage.

We benchmark `DummyClassifier`, balanced `LogisticRegression`, balanced `LightGBM`, Platt-recalibrated weighted `XGBoost`, and native unweighted `XGBoost` (`binary:logistic`), prioritizing PR-AUC, ROC-AUC, calibration (ECE), and top-alert recall. To discover the Critical Panic Clock Threshold ($c^*$) without imposing a 30s cutoff (`03_shap_panic_threshold.py`), we compute exact TreeSHAP attributions (Lundberg et al., 2020) via XGBoost C++ `pred_contribs=True`, combine both clock features ($\phi_{\text{clock}} = \phi_{\text{clock\_prev}} + \phi_{\text{clock\_frac}}$), and fit a weighted 1-knot piecewise changepoint regression (Muggeo, 2003) with bootstrap confidence intervals:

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

Table 3 and Figure 2 reveal two decisive insights. First, even without seeing the chessboard (Set B1), native `XGBoost_LogLoss` lifts blunder detection **1.58$\times$** over baseline from pure thinking rhythm alone. Second, adding pre-move board context (Set B2) lifts XGBoost to **0.819** ROC-AUC and **3.80$\times$** PR-AUC lift with near-perfect probability calibration (ECE = **0.0014**), capturing **39.6%** of all blunders in the top 10% alerts and **61.2%** at 20% alerts (full model comparison in Table 3).

<div class="table-caption"><strong>Table 3:</strong> RQ2 5-Fold StratifiedGroupKFold Ablation (Left) and Empirical TreeSHAP Panic Thresholds (Right).</div>

| Set | Model | PR-AUC | ROC | Brier | Rec@10% | Stratum (RQ2 Full) | $c^*$ (95% CI) | Clk% | Ratio |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| B1 | Dummy Prior | 0.0422 | 0.495 | 0.0410 | 9.3% | Overall Pooled | **23s** [23-23] | 12% | 11.3$\times$ |
| B1 | LogReg Cal | 0.0629 | 0.635 | 0.0408 | 17.0% | TC 3+0 (180s) | 23s [22-23] | 12% | 10.3$\times$ |
| B1 | XGB LogLoss | **0.0677** | **0.656** | **0.0405** | **18.1%** | TC 3+2 (180s+2s) | 24s [22-25] | 13% | 12.0$\times$ |
| B2 | LogReg Cal | 0.0996 | 0.725 | 0.0399 | 27.5% | TC 5+0 (300s) | **36s** [35-38] | 12% | 27.5$\times$ |
| B2 | LightGBM Cal | 0.1238 | 0.791 | 0.0390 | 32.6% | TC 10+0 (600s) | **60s** [39-68] | 10% | 64.9$\times$ |
| B2 | XGB LogLoss | **0.1626** | **0.819** | **0.0381** | **39.6%** | Elo 1300 / 2200+ | 27s / 23s | 12% / 12% | 13.0$\times$ / 10.2$\times$ |

<figure class="fig-single">
  <img src="reports/figures/fig_rq2_pr_roc_calibration.png" style="width: 100%; max-height: 6.2cm;" alt="RQ2 PR ROC Calibration">
  <figcaption><strong>Figure 2:</strong> RQ2 Pre-Move Blunder Early-Warning: (A) Precision-Recall vs. 4.28% base rate; (B) ROC curves (XGBoost Set B2 0.819 vs. Logistic 0.725); (C) 12-bin calibration reliability curves (ECE $= 0.0010$ to $0.0014$).</figcaption>
</figure>

<figure class="fig-single">
  <img src="reports/figures/fig_shap_panic_clock_curve.png" style="max-height: 9.2cm;" alt="TreeSHAP Panic Clock Curves">
  <figcaption><strong>Figure 3:</strong> Empirical Critical Panic Clock Discovery (Exact TreeSHAP, $N=50{,}000$): (A-B) Overall 1-knot changepoint at $c^* = 23\text{s}$ (12% clock, cutting binned SSE by 88.5%/78.8% vs. linear); (C) proportional scaling across formats ($23\text{s}$ in 3+0, $36\text{s}$ in 5+0, $60\text{s}$ in 10+0); (D) earlier panic onset in 1300-1599 ($27\text{s}$) vs. 2200+ ($23\text{s}$).</figcaption>
</figure>

### 3.3 Discussion and Limitations (RQ2)
Set B2 beats linear Logistic Regression sharply (Table 3) because blunder risk peaks non-linearly on balanced boards, compounded by cascading `prior_blunders_in_game` and recent burn-rate momentum (Figure A1d). Crucially, Figure 3C proves panic is not a fixed 30-second rule, but a proportional **10-12%** relative-clock law (**23s** in 3+0, **36s** in 5+0, **60s** in 10+0), while lower-rated amateurs crack **4 seconds** earlier than masters. Because Set B2 uses Stockfish evaluation (unavailable during live play), Set B1 provides the engine-free deployable floor while Set B2 powers post-game coaching and broadcast analytics.

## 4. RQ3: Cognitive Fatigue (Tilt), Defensive Asymmetry & Blunder Timing

### 4.1 Introduction and Triangulated Inference Approach
To separate acute time pressure, across-game fatigue, and micro-level pacing reactions around a mistake, Phase 3 triangulates three complementary statistical frameworks:

1. Defensive Asymmetry & Binary Sensitivity (Task #15, `01_mixed_effects.py`): Fits REML MixedLM (Model 1B) interacting $\text{Zeitnot} \times \text{Posture}$ and $\text{Zeitnot} \times \text{Black}$ alongside session length and prior loss streaks. Because continuous $\Delta WP$ residuals are right-skewed (Figure A1b), we validate binary $Y_{\text{blunder}}$ via Exchangeable Binomial GEE (Model 1C, Liang & Zeger, 1986) and player-clustered Logit under both absolute ($\le 30\text{s}$) and relative ($\le 15\%$) thresholds:

$$
\begin{aligned}
\operatorname{logit}\!\big(P(Y_{\text{blunder},ij}=1)\big) &= \alpha_0 + \alpha_1 Z_{ij} + \boldsymbol{\alpha}_2^\top \mathbf{P}_{ij} + \boldsymbol{\alpha}_3^\top (Z_{ij}\mathbf{P}_{ij}) \\
&\quad + \alpha_4 B_{ij} + \alpha_5 (Z_{ij} B_{ij}) + \alpha_6 G_{ij} + \alpha_7 L_{ij} + \boldsymbol{\delta}^\top \mathbf{C}_{ij}.
\end{aligned}
$$

2. Counting-Process Cox Proportional Hazards (Task #16, `02_cox_survival.py`): Models plies elapsed until each game's first blunder via Kaplan-Meier curves and stratified time-varying Cox PH (`strata=perf_type`) with player-clustered sandwich standard errors and Schoenfeld proportional-hazards checks:

$$
h_i\big(t \mid \mathbf{X}_i(t)\big) = h_0(t)\exp\!\Big(\beta_1 \text{ConsecGames}_i + \beta_2 \text{LossStreak}_i + \beta_3 z_L(t) + \beta_4 z_{\log C}(t) + \beta_5 \text{Defend}_i(t) + \dots\Big).
$$

3. Paired Pre-/Post-Blunder Timing (Task #17, `03_paired_wilcoxon.py`): Extracts matched triplets $(t_{k-1}, t_k, t_{k+1})$ around blunders and runs two-sided Wilcoxon Signed-Rank tests with Holm-Bonferroni correction, rank-biserial effect sizes, and Hodges-Lehmann confidence intervals at the player median level to avoid pseudoreplication.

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

Table 4, Figure 4, and Figure 5 synthesize all three Phase 3 analyses:

- Severe Zeitnot & Defensive Asymmetry: Dropping below $30\text{s}$ on an equal board doubles expected error and multiplies blunder odds **5.60$\times$** (confirmed under the relative $15\%$ cutoff). Playing Black carries a modest baseline penalty, yet under Zeitnot both colors collapse identically. Already-defending boards experience a smaller absolute blunder jump, whereas voluntarily choosing Berserk raises blunder odds by **31%** (Table 4).
- Session Fatigue vs. Acute Tilt: Prior loss streaks elevate blunder odds by **+5.0%** per consecutive loss, isolating genuine emotional tilt. Conversely, longer sessions exhibit longer median survival (rising from **44** plies in Game 1 to **50** in Games 4+), while board complexity and player Elo remain the strongest drivers of first-blunder timing (Table 4, Figure A1a).
- Pause-Before-Blunder Timing Shift: Under normal time, players spend **+1.0s** longer (and burn a larger clock share) on the blunder move itself before snapping back **$-1.0\text{s}$** faster on the following move. Under acute Zeitnot ($\le 30\text{s}$), that pre-blunder pause disappears and post-blunder moves accelerate sharply (Figure 5).

<div class="table-caption"><strong>Table 4:</strong> RQ3 Triangulated Inference Summary: MixedLM/GEE/Logit (#15), Cox PH (#16), and Wilcoxon (#17).</div>

| RQ3 Predictor (Task #15 / #16) | GEE OR | Cox HR | $p$-value | Wilcoxon Pairing (Task #17) | HL $\Delta$ | $r_b$ | $p_{\text{Holm}}$ |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| Zeitnot ($\le 30\text{s}$, Equal board) | **5.60** | - | $<10^{-196}$ | Time: Pre $\to$ Blunder (Player) | **+1.0s** | **+0.783** | $4.0\times 10^{-27}$ |
| Zeitnot $\times$ Defending | 0.21 | 0.708$^\dagger$ | $<10^{-47}$ | Time: Blunder $\to$ Post (Player) | **$-1.0\text{s}$** | **$-0.742$** | $1.4\times 10^{-23}$ |
| Playing Black (Normal / Cox) | 1.11 | 1.097 | $<10^{-3}$ | Time: Pre $\to$ Post (Player) | 0.0s | +0.084 | 0.304 |
| Prior Loss Streak (+1 loss) | 1.050$^*$ | 1.036 | 0.010 / 0.059 | Burn Rate: Pre $\to$ Blunder | **+1.19 pp** | **+0.843** | $7.2\times 10^{-38}$ |
| Consecutive Games (+1 game) | 0.986$^*$ | 0.988 | 0.009 / 0.005 | Burn Rate: Pre $\to$ Post | +0.46 pp | +0.457 | $3.3\times 10^{-12}$ |
| Legal Moves (+1 SD) / Berserk | 1.12 / 1.31 | **1.225** / 1.03 | $<10^{-58}$ | Zeitnot: Blunder $\to$ Post (Move) | $-0.5\text{s}$ | $-0.271$ | $3.3\times 10^{-20}$ |

<div class="table-note">$^*$Player-clustered Logit OR (GEE OR = 1.021 / 0.990). $^\dagger$Main Cox HR for <code>is_defending</code> ($p = 2.1\times 10^{-15}$); Cox C-index $= 0.617$.</div>

<figure class="fig-single">
  <img src="reports/figures/fig_defensive_asymmetry_zeitnot.png" style="max-height: 8.6cm;" alt="Defensive Asymmetry">
  <figcaption><strong>Figure 4:</strong> RQ3 Defensive Asymmetry (Task #15): Zeitnot spikes continuous error and blunder risk sharply on equal boards regardless of piece color, while already-defending boards experience win-probability floor compression.</figcaption>
</figure>

<figure class="fig-single">
  <img src="reports/figures/fig_blunder_timing_shift.png" style="max-height: 8.6cm;" alt="Blunder Timing Shift">
  <figcaption><strong>Figure 5:</strong> RQ3 Paired Pre-/Blunder/Post-Blunder Timing Shift (Task #17, $N=321$ players): players pause $+1.0\text{s}$ longer and burn $+1.19$ pp more clock on the blunder move before snapping back faster immediately afterward.</figcaption>
</figure>

### 4.3 Discussion and Limitations (RQ3)
Three behavioral mechanisms explain these results. First, win-probability floor compression resolves the defensive-asymmetry paradox: a player already far behind starts low on the logistic curve, leaving far less probability mass to lose in one move than on knife-edge equal boards. Second, the split between prior loss streaks (**+5%** blunder odds per loss) and session length exposes survivor and warm-up selection: focused players stay in longer sessions, whereas consecutive losses capture acute emotional tilt. Third, Task #17's pause-before-blunder directly corroborates RQ1's Cognitive Freeze, while post-blunder rushing under Zeitnot reveals panic spiraling once a mistake occurs.

## 5. RQ4: Unsupervised Behavioral Pacing Archetypes & Resilience

### 5.1 Introduction and Clustering / Validation Approach
In Track 5 (`01_pacing_archetypes.py`, `02_archetype_resilience.py`), we construct each player's 40-move normalized time-allocation curve from non-Berserk games across all players with at least 10 qualifying games (**262** players joined back to **406,804** moves for validation):

$$
\bar{s}_{i,m} = \operatorname{mean}_{g \in \mathcal{G}_i}\!\left(\frac{T_{\text{spent},i,g,m}}{\text{Clock}_{\text{init},g}}\right), \qquad i \in \{1,\dots,262\},\; m \in \{2,\dots,40\}.
$$

After standardizing the pacing matrix and applying PCA to separate overall investment from early- versus late-game allocation, we sweep K-Means across candidate cluster counts, verify structural stability against Gaussian Mixture Models via Adjusted Rand Index (ARI), and strictly exclude $\Delta WP$ and $Y_{\text{blunder}}$ from clustering to guarantee unbiased Kruskal-Wallis validation.

### 5.2 Reproducible Analysis: Three Archetypes and Zeitnot Resilience
```python
# Reproduce RQ4 PCA + K-Means/GMM pacing archetypes & unbiased external validation:
# python -m src.phase5_clustering_py.01_pacing_archetypes
# python -m src.phase5_clustering_py.02_archetype_resilience
pcs = PCA(random_state=2010).fit_transform(StandardScaler().fit_transform(pacing_mat))
labels = KMeans(n_clusters=3, n_init=50, random_state=2010).fit_predict(pcs[:, :16])
```

$K^*$ = **3** sits cleanly at the inertia elbow, achieves exact invariance across PCA dimensions (ARI = **1.000**), peaks in K-Means versus GMM agreement, and reveals three clear behavioral archetypes (Table 5, Figures 6 and 7).

<div class="table-caption"><strong>Table 5:</strong> RQ4 External Validation of the Three Pacing Archetypes ($262$ Players, $406{,}804$ Joined Moves).</div>

| Archetype | $n$ | Clock M40 | Mean Elo | % Inc. | % Zeitnot | Normal Bl. | Zeitnot Bl. (Pooled) | Degrad. $\Delta$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Intuitive Blitzers | 86 | 61.5% | 1906 | 4.3% | **5.1%** | 4.36% | 5.67% (**5.27%**) | +1.27 pp |
| Steady Calculators | 132 | 83.0% | **1985** | 6.4% | 10.5% | **4.26%** | 6.07% (5.64%) | **+1.85 pp** |
| Time-Trouble Addicts | 44 | 97.4% | 1762 | **27.4%** | 11.5% | 4.63% | 4.84% (5.63%) | +0.21 pp |
| Kruskal-Wallis $H$ ($p$) | - | - | 15.0 (.0006) | - | **48.0 ($<10^{-10}$)** | 1.25 (.534) | 4.63 (.099) | **6.44 (.040)** |

<figure class="fig-single">
  <img src="reports/figures/fig_archetype_pacing_curves.png" style="width: 100%; max-height: 7.4cm;" alt="Pacing Curves">
  <figcaption><strong>Figure 6:</strong> RQ4 Behavioral Pacing Archetypes ($K^*=3$, $N=262$ players): PCA cluster separation and 40-move normalized time-allocation curves showing Intuitive Blitzers conserving 38.5% of their clock through Move 40 while Time-Trouble Addicts front-load middlegame calculation.</figcaption>
</figure>

<figure class="fig-single">
  <img src="reports/figures/fig_archetype_resilience.png" style="width: 100%; max-height: 7.4cm;" alt="Archetype Resilience">
  <figcaption><strong>Figure 7:</strong> RQ4 External Validation of Zeitnot Resilience: Normal vs. Zeitnot blunder degradation by archetype, showing Steady Calculators suffering the sharpest drop under $\le 30\text{s}$ ($p = 0.040$).</figcaption>
</figure>

### 5.3 Discussion and Limitations (RQ4)
Intuitive Blitzers (**61.5%** of clock spent by Move 40) emerge as the most practically resilient group: they spend less than half as many moves in Zeitnot (**5.1%**) and achieve the lowest pooled Zeitnot blunder rate (**5.27%**). Conversely, Steady Calculators hold the highest average Elo and cleanest normal-time play, yet suffer the sharpest relative breakdown under Zeitnot (**+1.85 pp**, $p = 0.040$), vividly confirming System 2 fragility when deliberation is cut short. Time-Trouble Addicts show a smaller degradation jump only because they start from the worst normal-time accuracy and rely heavily on increment games (**27.4%** of moves; full metrics in Table 5). Requiring at least 10 qualifying games excluded lower-activity players, a modest coverage trade-off for stable pacing curves.

## 6. Conclusion, Synthesis, and Future Extensions

Synthesizing all five tracks yields a unified empirical model of bounded rationality under time pressure:

1. Non-Linear Time-Complexity Collapse (RQ1): Time scarcity and tactical branching amplify one another sharply, enabling gradient boosted trees to more than double linear $R^2$ (**2.34$\times$** gain).
2. Proportional Panic Law & Early Warning (RQ2): Human panic scales proportionally at **10-12%** remaining clock (**23s** in 3+0, **36s** in 5+0, **60s** in 10+0), while pre-move XGBoost achieves **0.819** ROC-AUC (**3.80$\times$** PR-AUC lift), catching **39.6%** of blunders in the top 10% alerts.
3. Floor Compression, Acute Tilt & Cognitive Freeze (RQ3): Zeitnot multiplies blunder odds **5.60$\times$** on equal boards symmetrically across colors, consecutive losses add **+5%** blunder odds per loss while session length reflects warm-up selection, and players pause **+1.0s** longer on blunder moves before rushing afterward.
4. System 2 Fragility vs. Pacing Resilience (RQ4): Three robust archetypes emerge; Intuitive Blitzers stay resilient by conserving clock, while high-Elo Steady Calculators crash hardest when forced into Zeitnot (**+1.85 pp**).

Practical Impact & Extensions: Coaching platforms can deploy calibrated pre-move alerts near a player's **12%** clock threshold, especially after a prior in-game blunder. Future work can incorporate opening-book novelty depth and instrumental-variable designs (such as tournament Berserk incentives) to isolate causal thinking-time returns free from position-difficulty confounding.

## 7. Data Science Lifecycle Reflection and Reproducibility

Our project followed the Data Science Life Cycle iteratively across five linked phases:

- Problem Framing $\to$ Acquisition: Stratified Lichess API snowball sampling with exponential backoff and idempotent NDJSON resume ensured balanced skill coverage without multi-gigabyte dumps.
- Auditing $\to$ Pure-Python Deterministic Cleaning: Auditing exposed mis-labeled focal games, Berserk half-clock rules, and zero stochastic missingness, allowing us to replace R/MICE with one unified, zero-null Python dataset (`moves_nulls_handled.parquet`).
- Modeling $\to$ Diagnostics-Driven Refinements: Skewed MixedLM residuals prompted GEE/Logit validation; Cox proportional-hazards checks prompted time-interaction sensitivity models; Windows `shap` compatibility hangs prompted exact native C++ TreeSHAP (`pred_contribs=True`).
- One-Line Reproducibility: All shared settings live in `config/config.yaml`. Running one command verifies and regenerates all **37/37** tracked pipeline artifacts and dynamically rebuilds `report.md` and `docs/DATA2010_Group7_Final_Report.pdf` directly from live CSV outputs:

```bash
python run_repro.py --from-phase 2 --with-report   # Full pipeline + report.md + PDF
python generate_report.py                          # Live-CSV report.md + PDF rebuild
```

<!-- PAGEBREAK -->

## Team Contribution Statement

Group 7 collaborated via a shared GitHub repository (`plinh123/data2010-group7-chess-zeitnot`), our shared [DATA2010_Group7_Tasks](https://docs.google.com/spreadsheets/d/1jDbFXpxyGAqr4JDZi2N3MJ-8qpHC5M5aCyc9LEyBQXc/edit?usp=drivesdk) task division sheet, and strict Parquet/YAML interfaces so Tracks 3, 4, and 5 could run in parallel on the identical cleaned panel (`data/processed/moves_nulls_handled.parquet`). Table 6 summarizes each member's assigned tasks and deliverables.

<div class="table-caption"><strong>Table 6:</strong> Group 7 Roles, Assigned Tasks (<a href="https://docs.google.com/spreadsheets/d/1jDbFXpxyGAqr4JDZi2N3MJ-8qpHC5M5aCyc9LEyBQXc/edit?usp=drivesdk">DATA2010_Group7_Tasks</a>), and Code Deliverables.</div>

| Member | Role / GitHub | Sheet Tasks | Primary Code Deliverables & Report Responsibilities |
| :--- | :--- | :--- | :--- |
| Do Phuong Linh | Team Leader (`@plinh123`) | #1-#6, #11-#13, #15, #22-#24, #26-#28 | Led project framing, repo/config setup, and Phase 1 Lichess API ingestion, 3NF SQLite schema/loader, move-tree parser, and session/tilt aggregation (`phase1_ingestion_py/`); authored Phase 2 math formulation (`02_feature_math.py`) and co-led deterministic null handling (`02_handle_nulls.py`); co-led Track 3 Task #15 mixed-effects/GEE/Logit (`01_mixed_effects.py`); led Track 5 pacing archetypes (`01_pacing_archetypes.py`), co-led resilience profiling (`02_archetype_resilience.py`), and built `run_repro.py`, slides, and final report integration (`generate_report.py`). |
| Nguyen Ha My | Statistical Inference & Validation (`@Moriarty2011`) | #12-#17, #23, #26, #28 | Co-led Phase 2 missingness audit and deterministic null handling (`02_handle_nulls.py`, `null_handling_audit.csv`); co-built Track 3 analytical panels (`00_prep_inference_panels.py`) and collaborated across Track 3 inference (#15 mixed-effects, #16 Cox survival, and leading #17 paired pre-/post-blunder Wilcoxon Signed-Rank tests & timing audit in `03_paired_wilcoxon.py`); co-validated Track 5 archetype resilience profiling (`02_archetype_resilience.py`); co-authored Track 2, RQ3, and Final Report sections. |
| Tran Tuan Phong | Data Cleaning & Statistical Inference (`@tpdangcap`) | #7-#10, #13-#17, #26, #28 | Co-authored Phase 2 raw audit, game/ply filtering, Stockfish regex evaluation parsing, and Berserk/lag thinking-time cleaning (`01_audit_clean.py`); co-built and documented Track 3 analytical inference panels (`00_prep_inference_panels.py`); collaborated across Track 3 statistical inference (#15 mixed-effects, #16 Cox survival, and #17 paired pre-/post-blunder Wilcoxon testing); co-authored Track 2, RQ3, and Final Report sections. |
| Le Cong Duy | Data Cleaning & Supervised ML Co-Lead (`@Dayellowthing`) | #7-#10, #13, #18-#21, #26, #28 | Co-authored and refactored Phase 2 raw audit, filtering, Stockfish parsing, and clock cleaning (`01_audit_clean.py`); co-led Track 4 supervised ML across Tasks #18-#21, focusing on Task #18 leakage-free player-grouped CV harness (`cv_utils.py`), Task #19 RQ1 continuous error regression & 2D PDP surfaces (`01_rq1_regression.py`), and joint RQ2/TreeSHAP benchmarking; co-authored Track 2, RQ1-RQ2, and Final Report sections. |
| Lam Minh Tuan | Survival Analysis & Supervised ML Co-Lead (`@pery1812`) | #13-#14, #16, #18-#21, #26, #28 | Co-built Track 3 analytical panels (`00_prep_inference_panels.py`) and led Task #16 Cox proportional hazards survival analysis (`02_cox_survival.py`: Kaplan-Meier, time-varying & player-clustered Cox PH, Schoenfeld diagnostics); co-led Track 4 supervised ML across Tasks #18-#21, focusing on Task #20 RQ2 early-warning ablation & Platt calibration (`02_rq2_classification.py`) and Task #21 exact TreeSHAP panic clock threshold discovery (`03_shap_panic_threshold.py`); co-authored Track 2, RQ1-RQ2, and Final Report sections. |

<div class="table-note">Full task division log (#1-#28), deadlines, branches, and execution commands: <a href="https://docs.google.com/spreadsheets/d/1jDbFXpxyGAqr4JDZi2N3MJ-8qpHC5M5aCyc9LEyBQXc/edit?usp=drivesdk">DATA2010_Group7_Tasks (Google Sheets)</a>.</div>

### Collaboration Workflow and Team Issue Audit
- Integration & Quality Assurance: Every track consumed the identical deterministic `moves_nulls_handled.parquet` snapshot and shared `random_seed = 2010` in `config/config.yaml`. Merges were validated against `run_repro.py --verify-only` and `generate_report.py` so all pipeline artifacts and report metrics stayed synchronized and conflict-free.
- Schedule & Technical Adjustments: During the final week, Track 4 integration faced Windows Python 3.13 `shap` compatibility hangs and Overleaf compile timeouts. The team coordinated proactively to adopt native C++ TreeSHAP (`pred_contribs=True`), unify all deliverables on `main`, and build a zero-TeX, one-line reproducible `report.md` $\to$ PDF workflow. All five members contributed meaningfully to code, analysis, and final report preparation, with no unresolved team contribution issues to report.

<!-- PAGEBREAK -->

## Individual Reflections

### Do Phuong Linh

As team leader, I was in charge of coordinating the project, building the Lichess API ingestion and database pipeline, formulating our blunder and time-pressure metrics, co-leading deterministic null handling and mixed-effects modeling, developing the pacing archetype clustering and resilience analysis, and assembling the reproducibility runner and final report. The hardest challenge was keeping everyone's work compatible as the scope evolved, especially when we moved away from our early R and MICE plan and ran into cross-environment packaging and report compilation hurdles near the deadline. Through this, I learned that clear data contracts and early auditing save far more time than rushing into modeling, and that the most interesting findings often come from questioning our own assumptions. Next time, I want to freeze the shared schema and test end-to-end automation much earlier in the timeline, leaving more room for thorough team review and presentation rehearsal.

### Nguyen Ha My

My main responsibilities spanned missingness auditing in Phase 2, helping prepare and analyze the Track 3 statistical inference panels, leading the paired pre- and post-blunder timing tests, and helping validate player resilience across pacing archetypes in Track 5. The biggest challenge was dealing with subtle real-world quirks in chess clock data, such as tied integer-second thinking times, overlapping blunder windows within the same game, and repeated observations per player that can easily inflate statistical significance if handled carelessly. Auditing those edge cases also pushed me to rethink how we frame behavioral shifts, since players actually paused longer on blunder moves rather than simply rushing blindly. Through this project, I learned how critical non-parametric player-level aggregation and transparent caveat auditing are for honest inference. Next time, I would map out potential statistical edge cases and independence assumptions before running tests so our diagnostic checks are built in from the start.

### Tran Tuan Phong

I was primarily responsible for co-building the Phase 2 data cleaning pipeline for Stockfish evaluations and chess clock logs, documenting and preparing the Track 3 analytical panels, and collaborating across our statistical inference tests covering mixed-effects, survival, and paired blunder timing. One of the main challenges was uncovering hidden quirks inside online chess records, such as tournament Berserk clock rules, incomplete evaluation sequences, and minor network timing anomalies that could quietly distort downstream analysis if missed. Bridging raw cleaned moves into clear, reproducible inference tables for teammates also taught me how easily small schema misunderstandings can slow a group down. From this experience, I learned how much disciplined data cleaning and clear documentation determine the reliability of every model built afterward. Next time, I would pair every cleaning step with lightweight automated sanity checks and write clear usage notes right alongside the code from day one.

### Le Cong Duy

My role focused on co-building and refactoring the Phase 2 data cleaning pipeline and co-leading the Track 4 supervised machine learning workflow, especially designing the leakage-free validation harness, benchmarking continuous move-error regression models, and collaborating on our blunder prediction and explainability runs. A major challenge was ensuring our cross-validation split genuinely tested generalization to unseen players without subtle leakage across moves, games, or sessions, while still keeping model training manageable on local machines. Comparing simple linear baselines against tree ensembles showed me how strongly non-linear interactions shape human decision breakdown under pressure, and how valuable partial dependence visuals are for turning complex models into intuitive stories. Next time, I would lock down a shared environment specification and run a fast end-to-end baseline on every teammate's machine early on so we spend less time troubleshooting local setup issues and more time refining features.

### Lam Minh Tuan

I worked across two connected modeling tracks: helping build the Track 3 inference panels and leading the Cox proportional hazards survival analysis of time to first blunder, while also co-leading the Track 4 machine learning pipeline, focusing on pre-move blunder early-warning classification and TreeSHAP panic-threshold discovery. Structuring move-by-move games into a clean time-varying survival format while checking censoring and proportional-hazards assumptions was tricky, and in Track 4 it took real discipline to prevent post-move leakage, handle class imbalance, and work around local library compatibility snags on Windows. Seeing survival curves and explainable tree models point to consistent behavioral patterns taught me how much stronger a project becomes when statistical modeling and machine learning reinforce each other. Next time, I would sketch out the survival schema and test explainability dependencies on a small sample much earlier, giving our team more time to iterate on features and polish interpretations together.


<!-- PAGEBREAK -->

## References

<div class="references">
<p>Bates, D., Mächler, M., Bolker, B., &amp; Walker, S. (2015). Fitting linear mixed-effects models using lme4. <em>Journal of Statistical Software</em>, 67(1), 1-48.</p>
<p>Chassy, P., &amp; Gobet, F. (2011). Measuring chess experts' single-use sequence knowledge: An archival study of departure from 'theoretical' openings. <em>PLoS ONE</em>, 6(11), e26692.</p>
<p>Chen, T., &amp; Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In <em>Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining</em> (pp. 785-794).</p>
<p>Cox, D. R. (1972). Regression models and life-tables. <em>Journal of the Royal Statistical Society: Series B</em>, 34(2), 187-202.</p>
<p>Davidson-Pilon, C. (2019). <em>lifelines</em>: Survival analysis in Python. <em>Journal of Open Source Software</em>, 4(40), 1317.</p>
<p>Glickman, M. E. (1995). The Glicko system. <em>Boston University Technical Report</em>.</p>
<p>Holm, S. (1979). A simple sequentially rejective multiple test procedure. <em>Scandinavian Journal of Statistics</em>, 6(2), 65-70.</p>
<p>Hubert, L., &amp; Arabie, P. (1985). Comparing partitions. <em>Journal of Classification</em>, 2(1), 193-218.</p>
<p>Kahneman, D. (2011). <em>Thinking, Fast and Slow</em>. Farrar, Straus and Giroux.</p>
<p>Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., &amp; Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In <em>Advances in Neural Information Processing Systems</em> (Vol. 30, pp. 3146-3154).</p>
<p>Liang, K.-Y., &amp; Zeger, S. L. (1986). Longitudinal data analysis using generalized linear models. <em>Biometrika</em>, 73(1), 13-22.</p>
<p>Lichess.org. (2023). <em>Lichess Accuracy &amp; Win Probability Formula</em> and <em>Public REST API Documentation</em>. https://lichess.org/api</p>
<p>Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., &amp; Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. <em>Nature Machine Intelligence</em>, 2(1), 56-67.</p>
<p>McIlroy-Young, R., Sen, S., Kleinberg, J., &amp; Anderson, A. (2020). Aligning superhuman AI with human behavior: Chess as a model system. In <em>Proceedings of the 26th ACM SIGKDD Conference</em> (pp. 1677-1687).</p>
<p>Muggeo, V. M. R. (2003). Estimating regression models with unknown break-points. <em>Statistics in Medicine</em>, 22(19), 3055-3071.</p>
<p>Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In <em>Advances in Large Margin Classifiers</em> (pp. 61-74). MIT Press.</p>
<p>Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. <em>Journal of Computational and Applied Mathematics</em>, 20, 53-65.</p>
<p>Seabold, S., &amp; Perktold, J. (2010). <em>statsmodels</em>: Econometric and statistical modeling with Python. In <em>Proceedings of the 9th Python in Science Conference</em> (pp. 92-96).</p>
<p>Simon, H. A. (1955). A behavioral model of rational choice. <em>The Quarterly Journal of Economics</em>, 69(1), 99-118.</p>
<p>Wilcoxon, F. (1945). Individual comparisons by ranking methods. <em>Biometrics Bulletin</em>, 1(6), 80-83.</p>
</div>

<!-- PAGEBREAK -->

## Appendix: Glossary, Cleaning Audit, and Diagnostics

<div class="table-caption"><strong>Table A1:</strong> Glossary of Key Statistical, Machine Learning, and Chess Terms Used in This Report.</div>

| Term | Definition | Term | Definition |
| :--- | :--- | :--- | :--- |
| $c^*$ | Empirical panic clock threshold (1-knot changepoint where risk steepens) | REML | Restricted Maximum Likelihood estimation for mixed-model variance |
| Zeitnot | Severe chess time trouble (primary $\le 30\text{s}$; sensitivity $\le 15\%$ clock) | GEE | Generalized Estimating Equations for clustered population-averaged odds |
| $\Delta WP$ | Win-probability loss after a move; blunder defined as $\Delta WP \ge 0.20$ | ICC | Intraclass Correlation Coefficient (variance share from player/game) |
| cp / Berserk | Centipawn ($1/100$ pawn); tournament toggle halving clock ($I_{\text{eff}}=0$) | VIF | Variance Inflation Factor auditing multicollinearity ($< 5$ safe) |
| TreeSHAP | Exact game-theoretic feature attribution for decision tree ensembles | Cox PH / HR | Time-varying Cox Proportional Hazards model & Hazard Ratio to 1st blunder |
| PR-AUC / ECE | Precision-Recall AUC (rare events) & Expected Calibration Error | HL $\Delta$ / $r_b$ | Hodges-Lehmann median shift & rank-biserial effect size (Wilcoxon) |
| PCA / ARI | Principal Component Analysis & Adjusted Rand Index (cluster stability) | OOF / C-index | Out-of-fold validation predictions & survival concordance accuracy |

<div class="table-caption"><strong>Table A2:</strong> Phase 2 Deterministic Cleaning &amp; Null-Handling Audit (<code>cleaning_audit.csv</code>, <code>null_handling_audit.csv</code>).</div>

| Pipeline Stage / Null Column | Count Affected | Remaining Nulls | Deterministic Rule Applied |
| :--- | ---: | ---: | :--- |
| Raw Lichess Parquet $\to$ Clean Panel | 874,258 $\to$ 418,631 | 0 | Drop $<10$ plies (7 g), incomplete seq (200 g), ply 1-2, non-focal |
| Focal Flag Repair / Berserk / Lag | 3,458 / 2,536 / 95 | 0 | Re-align 96 games; Berserk $I_{\text{eff}}=0$; clamp negative lag to 0s |
| `eval_after` (Terminal Mates) | 645 rows | 0 | `move_san` ending in `#` $\to$ `#0`, $+10{,}000\text{ cp}$ ($+1{,}000$ clipped) |
| `burn_rate` (Sub-Second Clock) | 280 rows | 0 | Apply $0.5\text{s}$ denominator floor: $T_{\text{spent}} / \max(\text{Clock}_{t-1}, 0.5)$ |
| `winner` / `opp_prev_time` | 25,577 / 5,933 | 0 | Draws $\to$ `draw`; ply-3 White turn $\to 0.0\text{s}$ + missingness indicator flag |

<figure class="fig-grid4">
  <div class="subfig-row">
    <div class="subfig" style="flex: 0 0 42%;">
      <img src="reports/figures/fig_cox_forest_hr.png" style="max-height: 4.8cm;" alt="Cox PH Forest">
      <div class="subcap">(a) Task #16 Cox PH Hazard Ratios (player-clustered 95% CI).</div>
    </div>
    <div class="subfig" style="flex: 0 0 56%;">
      <img src="reports/figures/fig_mixed_effects_qq.png" style="max-height: 4.8cm;" alt="MixedLM Residual QQ">
      <div class="subcap">(b) Task #15 MixedLM residual Q-Q justifying GEE/Logit.</div>
    </div>
  </div>
  <div class="subfig-row" style="margin-top: 6pt;">
    <div class="subfig" style="flex: 0 0 50%;">
      <img src="reports/figures/fig_shap_interaction_clock_complexity.png" style="max-height: 4.8cm;" alt="Clock x Complexity Interaction">
      <div class="subcap">(c) Task #21 Exact TreeSHAP Clock &times; Complexity interaction.</div>
    </div>
    <div class="subfig" style="flex: 0 0 48%;">
      <img src="reports/figures/fig_shap_summary_rq1_rq2.png" style="max-height: 4.8cm;" alt="TreeSHAP Summary">
      <div class="subcap">(d) Task #21 Exact TreeSHAP beeswarm (RQ1 &amp; RQ2 Full).</div>
    </div>
  </div>
  <figcaption><strong>Figure A1:</strong> Supplementary validation diagnostics across Phase 3 (Cox PH &amp; MixedLM Q-Q) and Phase 4 (Exact TreeSHAP pairwise interaction matrix &amp; feature beeswarm).</figcaption>
</figure>
