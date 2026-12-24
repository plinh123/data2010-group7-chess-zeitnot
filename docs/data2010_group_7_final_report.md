::: center
**DATA2010: Data Science Programming --- Final Project Report**\
**Modeling Human Decision Breakdown Under Time Pressure in Chess**\
**Group 7:** Do Phuong Linh (Leader), Nguyen Ha My, Tran Tuan Phong, Le
Cong Duy, Lam Minh Tuan\
Repository: <https://github.com/plinh123/data2010-group7-chess-zeitnot>
\| Seed: `2010` \| December 2026
:::

------------------------------------------------------------------------

**Abstract.** Human decision-making degrades non-linearly when time
becomes scarce, forcing a shift from deliberate calculation (*System 2*)
to rapid pattern intuition (*System 1*). Using **418,631**
Stockfish-evaluated chess moves across **11,832** Blitz and Rapid games
played by **323** stratified Lichess players, we integrate hierarchical
statistical inference, leakage-free gradient boosted machines, exact
TreeSHAP explainability, and unsupervised pacing clustering to answer
four research questions (RQ1--RQ4). We show that severe time trouble
(*Zeitnot*, $\le 30\text{s}$) multiplies catastrophic blunder odds by
**5.60$\times$** on equal boards; that pre-move gradient boosted models
achieve **0.819** ROC-AUC (**3.80$\times$** PR-AUC lift; ECE
$= 0.0014$); that non-parametric TreeSHAP changepoints uncover a
proportional **10--12% relative-clock panic law** ($c^* = 23\text{s}$ in
3+0, $36\text{s}$ in 5+0, $60\text{s}$ in 10+0); and that players
separate into three pacing archetypes where *Intuitive Blitzers* are
most practically resilient while *Steady Calculators* suffer the
sharpest Zeitnot collapse ($+1.85$ pp, $p = 0.040$).

# Introduction, Dataset, and Mathematical Formulation

## Motivation and Problem Statement

High-stakes human decisions---from emergency triage to algorithmic
trading---frequently occur under acute time constraints. Dual-process
cognitive theory (Kahneman, 2011) characterizes this transition as a
forced collapse from slow, rule-based deliberation (*System 2*) to fast,
heuristic intuition (*System 1*), constrained by bounded rationality
(Simon, 1955). Online chess provides an ideal natural laboratory to
study this breakdown quantitatively: every move carries an exact clock
timestamp, a well-defined branching complexity (legal move count), and
an objective ground-truth quality metric via Stockfish neural
evaluations. Rather than predicting match winners, this project models
*when and why players crack under pressure* across four linked
questions:

1.  **RQ1 (Time Scarcity $\times$ Complexity Trade-Off):** How do
    remaining clock, thinking duration, and tactical complexity interact
    to determine continuous decision error ($\Delta WP$)?

2.  **RQ2 (Early-Warning Blunder Prediction & Panic Threshold):** Can a
    pre-move classifier forecast an imminent blunder
    ($\Delta WP \ge 0.20$) from recent thinking rhythm alone vs. full
    pre-move context, and at what exact clock threshold does panic
    begin?

3.  **RQ3 (Cognitive Fatigue, Defensive Asymmetry & Timing Shift):** Do
    consecutive games or prior loss streaks elevate blunder risk? Are
    players more vulnerable when playing Black or defending under
    Zeitnot, and how does pacing shift immediately around a blunder?

4.  **RQ4 (Behavioral Pacing Archetypes):** What natural time-allocation
    archetypes emerge from players' 40-move pacing curves, and which
    archetype is most resilient under time pressure?

## Data Acquisition, Cleaning, and Deterministic Null Handling

We collected game streams from the Lichess Public REST API
(`evals=true`, `clocks=true`) using a stratified snowball sampler
(`seed_players.py`, `fetch_lichess.py`) targeting 90 players per Elo
bracket across four skill tiers (`1300-1599`, `1600-1899`, `1900-2199`,
`2200+`). Raw NDJSON streams were parsed ply-by-ply with `python-chess`
(`parse_moves.py`), grouped into chronological playing sessions using a
30-minute inactivity gap (`build_sessions.py`), normalized into a 3NF
SQLite relational database (`Players`, `Sessions`, `Games`,
`Move_Decisions`), and exported to columnar Parquet
(`raw_moves.parquet`: **874,258** plies, **12,039** games).

In Phase 2 (`01_audit_clean.py`, `02_handle_nulls.py`), we executed a
fully audited, deterministic pure-Python cleaning pipeline (replacing
our proposal's R/MICE draft once missingness diagnostics confirmed zero
stochastic missingness): (i) repaired 3,458 mis-flagged focal rows (96
games); (ii) dropped 7 aborted games ($\text{total\_plies} < 10$), 200
incomplete ply sequences, 23,664 opening ply 1--2 rows (where Lichess
clocks have not yet started), and non-focal opponent rows after
self-joining opponent clocks; (iii) flagged 2,536 Berserk half-clock
player-games (setting effective increment $I_{\text{eff}}=0$) and
clamped 95 network-lag negative thinking times to $0\text{s}$; and
(iv) deterministically resolved all residual nulls (645 terminal
checkmates ending in `#` $\to +10{,}000\text{ cp}$, 280 sub-second clock
burn rates via a $0.5\text{s}$ floor, 25,577 draw `winner` fields $\to$
`draw`, and 5,933 ply-3 `opp_prev_time_spent_sec` entries
$\to 0\text{s}$ plus an indicator flag). The final analytic panel
(`moves_nulls_handled.parquet`, baseline summary in
Table [1](#tab:baseline){reference-type="ref" reference="tab:baseline"})
contains **418,631** moves, **11,832** games, **323** players, **0**
nulls, and **17,919** blunders (**4.28%**).

**Dataset Limitations.** First, Blitz accounts for 87.1% of moves
vs. 12.9% Rapid, so pooled averages weight Blitz heavily; all phases
therefore include format controls and stratified checks. Second,
thinking time is observational rather than experimentally randomized,
creating position-difficulty confounding that we explicitly diagnose in
RQ1 and RQ3. Third, Stockfish cloud evaluations vary modestly in search
depth across games.

## Mathematical Formulation of Decision Error and Pacing

Raw Stockfish evaluations are mapped to moving-player perspective
centipawns ($c_{\text{self}} = c_{\text{white}}$ for White,
$-c_{\text{white}}$ for Black; forced mates `#n`
$\to \pm 10{,}000\text{ cp}$) and transformed into bounded Win
Probabilities via Lichess's empirical logistic curve ($k = 0.00368208$):
$$\begin{align}
  WP(c) &= \frac{1}{1 + \exp(-0.00368208 \cdot c)}, &
  \Delta WP_t &= \max\!\big(0,\; WP_{\text{before},t} - WP_{\text{after},t}\big), \\
  Y_{\text{blunder},t} &= \mathbb{I}(\Delta WP_t \ge 0.20), &
  T_{\text{spent},t} &= \max\!\big(0,\; \text{Clock}_{t-1} - \text{Clock}_t + I_{\text{eff}}\big), \\
  R_{\text{burn},t} &= \frac{T_{\text{spent},t}}{\max(\text{Clock}_{t-1},\, 0.5)}, &
  F_{\text{clock},t} &= \frac{\text{Clock}_{t-1}}{\text{Clock}_{\text{init}}}.
\end{align}$$ Board posture before move $t$ is classified from
$c_{\text{before,self}}$ as *Defending* ($\le -100\text{ cp}$), *Equal*
($[-100, +100]\text{ cp}$), or *Initiative* ($\ge +100\text{ cp}$).
Severe time trouble (*Zeitnot*) is defined primarily as
$\text{Clock}_{t-1} \le 30\text{s}$ (41,789 moves, 9.98%), with relative
$\le 15\%$ clock sensitivity ($F_{\text{clock},t} \le 0.15$).

::: {#tab:baseline}
| **Skill Tier** | **Players** | **Moves** | **Mean $\Delta WP$** | **Blunder %** | **Stratum** | **Games** | **Moves** | **Mean $\Delta WP$** | **Blunder %** |
|:-----------|------:|-------:|--------:|--------:|:----------------|-----------:|------------:|--------------:|------------:|
| 1300--1599 | 77 | 76,425 | 0.0447 | 5.77% | Overall | 11,832 | 418,631 | 0.0366 | 4.28% |
| 1600--1899 | 83 | 87,428 | 0.0394 | 4.63% | Normal ($>30\text{s}$) | 11,832 | 376,842 | 0.0365 | 4.14% |
| 1900--2199 | 79 | 94,453 | 0.0358 | 4.11% | Zeitnot ($\le 30\text{s}$) | 3,577 | 41,789 | 0.0370 | 5.58% |
| 2200+ | 84 | 160,325 | 0.0316 | 3.48% | Blitz / Rapid | 10,247 / 1,585 | 87.1% / 12.9% | 0.0366 / 0.0361 | 4.28% / 4.26% |

: Analytic Dataset Baseline Stratified by Skill Tier, Format, and Time Pressure ($N = 418,631$).
:::

# RQ1: Time Scarcity, Deliberation, and Complexity Trade-Off

## Introduction and Methodological Approach

Understanding how remaining clock, move deliberation time, and tactical
branching jointly determine error magnitude ($\Delta WP$) requires both
parametric interaction testing (controlling for repeated moves within
players and games) and non-linear predictive modeling (capturing
thresholds linear terms miss). We therefore pair two complementary
Python modules:

- **Hierarchical Linear Mixed-Effects (Model 1A,
  `01_mixed_effects.py`):** Fits a REML random-intercept model grouped
  by `focal_player_id` (plus a `game_id` nested robustness check) with
  standardized log-clock ($z_{\log C}$), log-time spent ($z_{\log T}$),
  legal moves ($z_L$), and full three-way interactions:
  $$\begin{equation}
    \begin{aligned}
      \Delta WP_{ij} &= \beta_0 + \beta_1 z_{\log C} + \beta_2 z_{\log T} + \beta_3 z_L + \beta_4 (z_{\log C} z_{\log T}) + \beta_5 (z_{\log C} z_L) \\
      &\quad + \beta_6 (z_{\log T} z_L) + \beta_7 (z_{\log C} z_{\log T} z_L) + \boldsymbol{\gamma}^\top \mathbf{X}_{ij} + u_j + \varepsilon_{ij},
    \end{aligned}
  \end{equation}$$ where $u_j \sim \mathcal{N}(0, \tau^2)$ is the player
  random intercept and $\mathbf{X}_{ij}$ controls for Elo rating, rating
  difference, format, increment, and Berserk status. Multicollinearity
  was checked via VIF (all $< 5$, max VIF $= 1.567$).

- **Leakage-Free Supervised Regression (`cv_utils.py`,
  `01_rq1_regression.py`):** Benchmarks `DummyRegressor`, `Ridge`
  (inside-fold median imputation, scaling, and one-hot encoding),
  `LightGBM`, and `XGBoost` (`tree_method="hist"`, `seed=2010`) on
  Feature Set A (26 explanatory features, programmatically checked for 0
  post-move leakage) using strict 5-fold player-grouped `GroupKFold` (0
  player, game, or session overlap) and inner player-grouped holdouts
  for early stopping. We evaluate RMSE, MAE, $R^2$, and High-Error Tail
  MAE ($\Delta WP \ge 0.10$), and visualize non-linear joint surfaces
  via Monte-Carlo 2D Partial Dependence (PDP) over 3,500 stratified
  moves plus exact C++ TreeSHAP interactions (`pred_interactions=True`,
  $N=8{,}000$).

## Analysis and Quantitative Results

Unconditional variance decomposition yields player ICC $= 0.73\%$ and
game ICC $= 2.84\%$, confirming $\approx 4\times$ stronger clustering at
the game level and validating our dual-grouping check. All 10
mixed-effects models converged cleanly. As summarized in
Table [2](#tab:rq1){reference-type="ref" reference="tab:rq1"},
lower remaining clock strongly increases error
($\hat{\beta}_{\log C} = -0.00879$, $z = -46.4$), higher tactical
branching increases error ($\hat{\beta}_L = +0.00777$, $z = +53.5$), and
their negative interaction ($\hat{\beta}_{C\times L} = -0.00189$,
$z = -13.3$, $p = 2.2\times 10^{-40}$) proves that **time scarcity
disproportionately magnifies errors in tactically complex positions**.
The three-way interaction is also highly significant
($\hat{\beta}_{C\times T\times L} = -0.00068$, $p = 2.3\times 10^{-8}$),
while clock increment buffers error
($\hat{\beta}_{\text{inc}} = -0.00525$, $z = -9.3$).

::: {#tab:rq1}
| **MixedLM 1A Term** | **$\hat{\beta}$** | **$z$** | **$p$** | **ML Model (Set A)** | **OOF RMSE** | **OOF $R^2$** | **Tail MAE** | **$\Delta$RMSE** |
|:----------------------|---------:|------:|-------------:|:--------------|--------:|-------:|--------:|-------:|
| $z_{\log(\text{clock})}$ | $-0.00879$ | $-46.4$ | $<10^{-300}$ | Dummy (Mean) | 0.08315 | 0.0000 | 0.1989 | 0.00% |
| $z_{\log(\text{time spent})}$ | $+0.01329$ | $+91.6$ | $<10^{-300}$ | Ridge (Linear) | 0.08141 | 0.0414 | 0.1895 | +2.09% |
| $z_{\text{legal moves}}$ | $+0.00777$ | $+53.5$ | $<10^{-300}$ | LightGBM | 0.07910 | 0.0951 | 0.1756 | +4.87% |
| $z_{\log C} \times z_L$ | $-0.00189$ | $-13.3$ | $2.2\times 10^{-40}$ | **XGBoost** | **0.07902** | **0.0968** | **0.1743** | **+4.96%** |
| $z_{\log C} \times z_{\log T} \times z_L$ | $-0.00068$ | $-5.6$ | $2.3\times 10^{-8}$ | --- | --- | --- | --- | --- |

: RQ1 Results: MixedLM 1A Key Interactions (Left) and 5-Fold Player-Grouped ML Benchmarks (Right).

*Note:* MixedLM Marginal $R^2 = 4.08\%$, Max VIF $= 1.57$.
:::

In supervised prediction, **XGBoost** outperforms every baseline across
all four Elo tiers and both formats: OOF RMSE $= 0.07902$
($\pm 0.00079$), MAE $= 0.04118$, and $R^2 = 0.0968$---explaining
**2.34$\times$ more variance than linear Ridge** ($R^2 = 0.0414$) and
reducing high-error Tail MAE ($\Delta WP \ge 0.10$) by **12.35%**
($0.1989 \to 0.1743$). Figure [1](#fig:rq1_surface){reference-type="ref"
reference="fig:rq1_surface"} visualizes the learned non-linear surface:
under abundant clock ($>150\text{s}$) and simple boards ($<25$ legal
moves), predicted $\Delta WP$ remains below $0.030$, whereas under
Zeitnot ($<30\text{s}$) and high branching ($45\text{--}55$ legal moves)
predicted error more than triples past $0.095$. Exact TreeSHAP pairwise
interactions ($N=8{,}000$, Appendix
Figure [8](#fig:appendix){reference-type="ref"
reference="fig:appendix"}c) confirm a symmetric sign flip under
$<30\text{s}$: high complexity ($>35$ legal moves) adds
$+0.00184~\Delta WP$ interaction penalty, while simple positions
($\le 20$ moves) buffer error by $-0.00177~\Delta WP$.

<figure id="fig:rq1_surface" data-latex-placement="htbp">
<img src="../reports/figures/fig_rq1_time_complexity_surface.png"
style="width:98.0%;height:5.5cm" />
<figcaption>RQ1 XGBoost 2D Partial Dependence surfaces (<span
class="math inline"><em>N</em> = 3, 500</span> stratified moves): (A)
acute non-linear error surge when low clock (<span
class="math inline"> &lt; 30s</span>) meets high legal-move complexity;
(B) deliberation surface illustrating position-difficulty confounding
and extreme error when burning <span
class="math inline"> &gt; 10s</span> under low clocks.</figcaption>
</figure>

## Discussion and Interpretation (RQ1)

Two substantive insights stand out. First, the positive slope on
thinking time ($\hat{\beta}_{\log T} = +0.01329$ and Panel B of
Figure [1](#fig:rq1_surface){reference-type="ref"
reference="fig:rq1_surface"}) does *not* imply that thinking causes
mistakes; rather, it reveals **position-difficulty confounding
(Cognitive Freeze)**---players spend the longest time on hidden tactical
complications where blunder probability is intrinsically high, yet still
fail when the clock forces premature truncation. Second, the
2.34$\times$ $R^2$ gap between XGBoost and Ridge confirms that decision
breakdown is governed by sharp threshold interactions rather than smooth
additive slopes, directly motivating non-linear early-warning
classification and TreeSHAP changepoint discovery in RQ2.

# RQ2: Pre-Move Blunder Early-Warning & Critical Panic Clock

## Introduction and Anti-Leakage Ablation Approach

To build a genuinely actionable real-time coaching alert, a classifier
must predict $Y_{\text{blunder},t}$ **strictly before** move $t$ is
executed. Using 5-fold player-grouped `StratifiedGroupKFold`
(`02_rq2_classification.py`, 0 player/game/session overlap; base rate
$= 4.28\%$), we run a strict two-track feature ablation:

- **Set B1 (Strict Rhythm-Only, 28 features):** Uses *only* pre-move
  clock ($\text{Clock}_{t-1}, F_{\text{clock},t}$), strictly causal
  lagged thinking times and burn rates ($\text{lag 1--3}$, 3- and 5-move
  rolling means/SDs, trend), cumulative time used strictly before move
  $t$, opponent's previous think time, time control, and session
  fatigue. Excludes *all* board evaluations, legal moves, Elo ratings,
  and current move duration.

- **Set B2 (Full Pre-Move Context, 36 features):** Adds pre-move
  `eval_before_cp`, $WP_{\text{before}}$, `is_defending`,
  `legal_moves_count`, `is_black`, Elo ratings, and strictly pre-move
  `prior_blunders_in_game`---still with **zero** current-move think time
  or post-move leakage.

We benchmark `DummyClassifier`, class-balanced `LogisticRegression`,
class-balanced `LightGBM`, class-weighted `XGBoost` (each recalibrated
via monotonic inside-fold 1D Platt scaling on inner player-grouped
holdout logits), and native unweighted `XGBoost` (`binary:logistic`).
Because accuracy is misleading at a 4.28% base rate, we evaluate
**PR-AUC** (primary), ROC-AUC, Brier Score, Expected Calibration Error
(10-bin ECE), and fixed alert-rate precision/recall/lift.

To discover the **Critical Panic Clock Threshold** ($c^*$) without
imposing an arbitrary 30-second rule (`03_shap_panic_threshold.py`), we
compute exact Lundberg et al. (2020) TreeSHAP attributions via XGBoost's
native C++ `pred_contribs=True` on $N=50{,}000$ stratified moves
(verified exact additivity error $< 9\times 10^{-6}$). Because trees
split remaining-clock signal across both $\text{Clock}_{t-1}$ and
$F_{\text{clock},t}$, we sum their exact SHAP values,
$\phi_{\text{clock}}(i) = \phi_{\text{clock\_prev}}(i) + \phi_{\text{clock\_frac}}(i)$,
and fit a weighted 1-knot piecewise-linear changepoint model (Muggeo,
2003) with 200-resample bootstrap 95% confidence intervals:
$$\begin{equation}
  \hat{\phi}_{\text{clock}}(c) = \beta_0 + \beta_1 \min(c - c^*,\, 0) + \beta_2 \max(c - c^*,\, 0), \qquad \text{s.t.}\;\; \beta_1 < \beta_2 \le 0,
\end{equation}$$ where $c^*$ minimizes binned SSE and
$|\beta_1 / \beta_2|$ quantifies how many times faster error/blunder
risk escalates below the panic knee.

## Analysis: Ablation Performance and Empirical Panic Law

Table [3](#tab:rq2){reference-type="ref" reference="tab:rq2"}
and Figure [2](#fig:rq2_curves){reference-type="ref"
reference="fig:rq2_curves"} demonstrate two decisive results. First,
**even without looking at the chessboard** (Set B1 Rhythm-Only), native
`XGBoost_LogLoss` achieves OOF PR-AUC $= 0.0677$ (**1.58$\times$** lift
over baseline), ROC-AUC $= 0.6564$, and near-exact calibration (ECE
$= 0.0010$), capturing **18.1%** of blunders in the top 10% riskiest
moves. Second, adding pre-move board context (Set B2) elevates
`XGBoost_LogLoss` to **PR-AUC $= 0.1626$** (**3.80$\times$** lift),
**ROC-AUC $= 0.8191$**, Brier $= 0.03812$, and ECE $= 0.0014$. At a 10%
alert rate, Set B2 attains **16.93%** precision (**3.96$\times$** lift)
and **39.56%** recall; at 20% alerts it flags **61.25%** of all blunders
(3.06$\times$ lift). Notably, unweighted `XGBoost_LogLoss` beats
class-weighted XGBoost on both PR-AUC and Brier because 17,919 positive
blunders already provide rich gradient signal without distorting leaf
probabilities.

::: {#tab:rq2}
| **Set** | **Model** | **PR-AUC** | **ROC** | **Brier** | **Rec@10%** | **Stratum (RQ2 Full)** | **$c^*$ (95% CI)** | **Clk%** | **Ratio** |
|:---|:------------|------:|-----:|------:|-------:|:----------------|--------------|---------:|------------:|
| B1 | Dummy Prior | 0.0422 | 0.495 | 0.0410 | 9.3% | **Overall Pooled** | **23s [23--23]** | 12% | 11.3$\times$ |
| B1 | LogReg Cal | 0.0629 | 0.635 | 0.0408 | 17.0% | TC 3+0 (180s) | 23s [22--23] | 12% | 10.3$\times$ |
| B1 | **XGB LogLoss** | **0.0677** | **0.656** | **0.0405** | **18.1%** | TC 3+2 (180s+2s) | 24s [22--25] | 13% | 12.0$\times$ |
| B2 | LogReg Cal | 0.0996 | 0.725 | 0.0399 | 27.5% | TC 5+0 (300s) | **36s** [35--38] | 12% | 27.5$\times$ |
| B2 | LightGBM Cal | 0.1238 | 0.791 | 0.0390 | 32.6% | TC 10+0 (600s) | **60s** [39--68] | 10% | 64.9$\times$ |
| B2 | **XGB LogLoss** | **0.1626** | **0.819** | **0.0381** | **39.6%** | Elo 1300 / 2200+ | 27s / 23s | 12% / 12% | 13.0$\times$ / 10.2$\times$ |

: RQ2 5-Fold StratifiedGroupKFold Ablation (Left) and Empirical TreeSHAP Panic Clock Thresholds (Right).
:::

<figure id="fig:rq2_curves" data-latex-placement="htbp">
<img src="../reports/figures/fig_rq2_pr_roc_calibration.png"
style="width:98.0%;height:4.6cm" />
<figcaption>RQ2 Pre-Move Blunder Early-Warning: (A) Precision–Recall
curves against the 4.28% base rate; (B) ROC curves showing XGBoost
Set B2 reaching 0.819 AUC vs. Logistic 0.725; (C) 12-bin calibration
reliability curves confirming near-perfect probability calibration
(XGBoost ECE <span
class="math inline"> = 0.0010–0.0014</span>).</figcaption>
</figure>

<figure id="fig:panic_curve" data-latex-placement="htbp">
<img src="../reports/figures/fig_shap_panic_clock_curve.png"
style="width:90.0%;height:6.8cm" />
<figcaption>Empirical Critical Panic Clock Discovery (Exact TreeSHAP,
<span class="math inline"><em>N</em> = 50, 000</span>): (A–B) Overall
1-knot changepoint at <span
class="math inline"><em>c</em><sup>*</sup> = 23s</span> (12% clock,
cutting binned SSE by 88.5%/78.8% vs. linear); (C) proportional scaling
across formats (<span class="math inline">23s</span> in 3+0, <span
class="math inline">36s</span> in 5+0, <span
class="math inline">60s</span> in 10+0); (D) earlier panic onset in
1300–1599 (<span class="math inline">27s</span>) vs. 2200+ (<span
class="math inline">23s</span>).</figcaption>
</figure>

## Discussion and Interpretation (RQ2)

Two key discoveries emerge. First, Set B2's massive gain over linear
Logistic Regression (PR-AUC $0.1626$ vs. $0.0996$) occurs because
blunder vulnerability peaks non-linearly around *balanced positions*
($c \approx 0\text{ cp}$, where a single tactical miss can surrender
$\ge 20\%$ win probability), compounded by cascading
`prior_blunders_in_game` (SHAP rank #2, Spearman $r=+0.85$) and recent
`rolling_mean_burn_3` momentum (rank #7, $r=+0.95$). Second,
Figure [3](#fig:panic_curve){reference-type="ref"
reference="fig:panic_curve"}c proves that human panic is **not a fixed
universal 30-second clock cutoff**, but follows a **proportional 10--12%
relative-clock panic law**: players crack near 23s in 3+0 (12% of 180s),
36s in 5+0 (12% of 300s), and 60s in 10+0 (10% of 600s), while
1300--1599 amateurs crack 4 seconds earlier than 2200+ masters.

# RQ3: Cognitive Fatigue (Tilt), Defensive Asymmetry & Blunder Timing

## Introduction and Triangulated Inference Approach

To test psychological breakdown without conflating within-game collapse,
across-game fatigue, and micro-level pacing reactions, Phase 3 combines
three rigorous statistical frameworks:

1.  **Defensive Asymmetry & Binary Blunder Sensitivity (Task #15,
    `01_mixed_effects.py`):** Fits REML MixedLM (Model 1B) interacting
    $\text{Zeitnot} \times \text{Posture}$ and
    $\text{Zeitnot} \times \text{Black}$ alongside
    `consecutive_game_count` and `prior_loss_streak`. Because
    $\Delta WP$ residuals are strongly right-skewed (skew $= 4.64$,
    kurtosis $= 30.6$, Appendix
    Figure [8](#fig:appendix){reference-type="ref"
    reference="fig:appendix"}d), we validate every conclusion on binary
    $Y_{\text{blunder}}$ via Exchangeable Binomial GEE (Model 1C, Liang
    & Zeger, 1986) and player-clustered Logistic Regression at both
    $\le 30\text{s}$ and $\le 15\%$ clock thresholds: $$\begin{equation}
      \begin{aligned}
        \operatorname{logit}\!\big(P(Y_{\text{blunder},ij}=1)\big) &= \alpha_0 + \alpha_1 Z_{ij} + \boldsymbol{\alpha}_2^\top \mathbf{P}_{ij} + \boldsymbol{\alpha}_3^\top (Z_{ij} \mathbf{P}_{ij}) \\
        &\quad + \alpha_4 B_{ij} + \alpha_5 (Z_{ij} B_{ij}) + \alpha_6 G_{ij} + \alpha_7 L_{ij} + \boldsymbol{\delta}^\top \mathbf{C}_{ij}.
      \end{aligned}
    \end{equation}$$

2.  **Counting-Process Cox Proportional Hazards (Task #16,
    `02_cox_survival.py`):** Models plies elapsed until a player's
    *first blunder* in each game (8,354 events across 11,832 games;
    266,570 counting-process intervals, right-censored if blunder-free)
    via Kaplan--Meier curves (log-rank tests) and time-varying Cox PH
    with player-clustered sandwich SEs: $$\begin{equation}
      \begin{aligned}
        h_i\big(t \mid \mathbf{X}_i(t)\big) &= h_0(t)\exp\!\Big(\beta_1 \text{ConsecGames}_i + \beta_2 \text{LossStreak}_i \\
        &\qquad + \beta_3 z_L(t) + \beta_4 z_{\log C}(t) + \beta_5 \text{Defend}_i(t) + \dots\Big),
      \end{aligned}
    \end{equation}$$ audited via scaled Schoenfeld residual tests and
    $\times \log(\text{ply})$ time-interaction sensitivity checks.

3.  **Paired Pre-/Post-Blunder Timing (Task #17,
    `03_paired_wilcoxon.py`):** Extracts matched triplets
    $(t_{k-1}, t_k, t_{k+1})$ around valid blunders (17,027 windows
    across 321 players) and runs two-sided Wilcoxon Signed-Rank tests
    with Holm--Bonferroni family-wise correction, rank-biserial effect
    sizes $r_b = (W^+ - W^-)/(W^+ + W^-)$, and Hodges--Lehmann 95%
    CIs---primary inference at the *player median level* to eliminate
    pseudoreplication, verified on disjoint move windows.

## Analysis and Quantitative Results

Table [4](#tab:rq3){reference-type="ref" reference="tab:rq3"}
synthesizes all three Phase 3 analyses, supported by
Figures [4](#fig:def_asym){reference-type="ref"
reference="fig:def_asym"} and [5](#fig:wilcoxon){reference-type="ref"
reference="fig:wilcoxon"}.

- **Severe Zeitnot & Defensive Asymmetry:** Dropping below $30\text{s}$
  on an *equal* board doubles expected $\Delta WP$ ($+0.0324$,
  $p = 1.2\times 10^{-225}$) and multiplies blunder odds by
  **$\text{OR} = 5.60$** (95% CI $[5.00, 6.27]$; $\text{OR} = 5.19$ at
  $\le 15\%$ clock). Playing Black carries a modest baseline penalty
  ($+0.0023~\Delta WP$, GEE $\text{OR} = 1.11$, $p = 3.4\times 10^{-7}$;
  Cox $\text{HR} = 1.097$, $p = 1.5\times 10^{-4}$), but under severe
  Zeitnot both colors collapse identically
  ($\text{Zeitnot} \times \text{Black}$ GEE $\text{OR} = 0.90$,
  $p = 0.053$). Counter-intuitively, already-defending boards
  ($\le -100\text{ cp}$) show a *smaller* absolute blunder surge under
  Zeitnot (interaction $\text{OR} = 0.21$, Cox $\text{HR} = 0.708$).
  Choosing Berserk increases blunder odds by **31%**
  ($\text{OR} = 1.31$, $p = 1.0\times 10^{-10}$).

- **Session Fatigue vs. Acute Tilt:** Prior loss streaks modestly raise
  catastrophic blunder risk (**+5.0% odds per loss** in clustered Logit,
  $\text{OR} = 1.050$, $p = 0.010$; game-grouped MixedLM
  $\hat{\beta} = +0.00127$, $p = 0.00033$; Cox $\text{HR} = 1.036$,
  $p = 0.059$). Conversely, raw `consecutive_game_count` exhibits a
  slight *protective* slope (Cox $\text{HR} = 0.988$, $p = 0.005$;
  Kaplan--Meier median survival increases from 44 plies in Game 1 to 46
  in Games 2--3 and 50 in Games 4+, log-rank $p = 5.1\times 10^{-12}$).
  Board complexity ($\text{HR} = 1.225$) and player Elo
  ($\text{HR} = 0.749$) dominate time-to-first-blunder hazard (C-index
  $= 0.617$).

- **Pause-Before-Blunder Timing Shift:** Across 321 players, players
  spend **+1.0s longer** ($3\text{s} \to 4\text{s}$, $r_b = +0.783$,
  $p_{\text{Holm}} = 4.0\times 10^{-27}$) and burn **+1.19 pp more
  clock** ($3.04\% \to 4.24\%$, $r_b = +0.843$,
  $p_{\text{Holm}} = 7.2\times 10^{-38}$) on the blunder move than on
  the preceding move, then snap back **$-1.0\text{s}$ faster**
  immediately after ($r_b = -0.742$,
  $p_{\text{Holm}} = 1.4\times 10^{-23}$). Under acute Zeitnot
  ($\le 30\text{s}$), this pre-blunder pause vanishes
  ($2\text{s} \to 2\text{s}$, $p = 0.557$) and post-blunder moves rush
  sharply ($2\text{s} \to 1\text{s}$, $r_b = -0.271$,
  $p = 3.3\times 10^{-20}$).

::: {#tab:rq3}
| **RQ3 Predictor (Task #15 / #16)** | **GEE OR** | **Cox HR** | **$p$-value** | **Wilcoxon Pairing (Task #17)** | **HL $\Delta$** | **$r_b$** | **$p_{\text{Holm}}$** |
|:------------------------|-------:|----------:|-----------:|:--------------------------|---------:|-------:|------------:|
| Zeitnot ($\le 30\text{s}$, Equal board) | **5.60** | --- | $<10^{-196}$ | Time: Pre $\to$ Blunder (Player) | **+1.0s** | **+0.783** | $4.0\times 10^{-27}$ |
| Zeitnot $\times$ Defending | 0.21 | 0.708$^\dagger$ | $<10^{-47}$ | Time: Blunder $\to$ Post (Player) | **$-$1.0s** | **$-$0.742** | $1.4\times 10^{-23}$ |
| Playing Black (Normal / Cox) | 1.11 | 1.097 | $<10^{-3}$ | Time: Pre $\to$ Post (Player) | 0.0s | +0.084 | 0.304 |
| Prior Loss Streak (+1 loss) | 1.050$^*$ | 1.036 | 0.010 / 0.059 | Burn Rate: Pre $\to$ Blunder | **+1.19 pp** | **+0.843** | $7.2\times 10^{-38}$ |
| Consecutive Games (+1 game) | 0.986$^*$ | 0.988 | 0.009 / 0.005 | Burn Rate: Pre $\to$ Post | +0.46 pp | +0.457 | $3.3\times 10^{-12}$ |
| Legal Moves (+1 SD) / Berserk | 1.12 / 1.31 | **1.225** / 1.03 | $<10^{-58}$ | Zeitnot: Blunder $\to$ Post (Move) | $-$0.5s | $-$0.271 | $3.3\times 10^{-20}$ |

: RQ3 Triangulated Inference Summary: MixedLM/GEE/Logit (Task #15), Cox PH (Task #16), and Wilcoxon (Task #17).

*Note:* $^*$Player-clustered Logit OR (GEE OR = 1.021 / 0.990). $^\dagger$Main Cox HR for `is_defending` ($p = 2.1\times 10^{-15}$); Cox C-index $= 0.617$.
:::

<figure id="fig:rq3_behavioral" data-latex-placement="htbp">
<figure id="fig:def_asym">
<img src="../reports/figures/fig_defensive_asymmetry_zeitnot.png" style="height:4.7cm" />
<figcaption>Marginal error &amp; blunder risk by posture/color
(Task #15).</figcaption>
</figure>
<figure id="fig:wilcoxon">
<img src="../reports/figures/fig_blunder_timing_shift.png" style="height:4.7cm" />
<figcaption>Paired pre-/blunder/post-blunder timing shift
(Task #17).</figcaption>
</figure>
<figcaption>RQ3 Behavioral Breakdown: (a) Zeitnot spikes blunder risk
sharply on equal boards regardless of color, while defending boards
experience floor compression; (b) players pause longer on blunder moves
before snapping back faster immediately afterward.</figcaption>
</figure>

## Discussion and Interpretation (RQ3)

Three subtle mechanisms explain these findings. First, **win-probability
floor compression** resolves the apparent defensive-asymmetry paradox: a
player already down $\le -100\text{ cp}$ starts at
$WP_{\text{before}} \le 0.409$, leaving less probability mass to lose
$\ge 0.20$ in one move, whereas equal knife-edge boards
($WP \approx 0.50$) expose maximum vulnerability under Zeitnot. Second,
the split between `prior_loss_streak` (elevating blunder odds by +5% per
loss) and `consecutive_game_count` (protective $\text{HR}=0.988$)
exposes **survivor/warm-up selection**: players who play well stay in
longer sessions, whereas acute consecutive losses capture genuine
emotional tilt. Third, Task #17's Pause-Before-Blunder pattern directly
corroborates RQ1's Cognitive Freeze, while post-blunder acceleration
under Zeitnot reveals panic spiraling once a mistake occurs.

# RQ4: Unsupervised Behavioral Pacing Archetypes & Resilience

## Introduction and Clustering / Validation Approach

Beyond move-level triggers, do players exhibit stable, macro-level
time-management personalities? In Track 5 (`01_pacing_archetypes.py`,
`02_archetype_resilience.py`), we construct each player's 39-move pacing
signature ($m \in \{2,\dots,40\}$) using *non-Berserk* games across all
players with $\ge 10$ qualifying games ($N = 262$ players; joined back
to 11,468 games and 406,804 moves for validation). To put Blitz and
Rapid on one scale, thinking time is normalized by initial clock:
$$\begin{equation}
  \bar{s}_{i,m} = \operatorname{mean}_{g \in \mathcal{G}_i}\!\left(\frac{T_{\text{spent},i,g,m}}{\text{Clock}_{\text{init},g}}\right), \qquad i \in \{1,\dots,262\},\; m \in \{2,\dots,40\}.
\end{equation}$$ Only 1 of 10,218 matrix cells (0.01%) was missing
(filled via column median). After z-standardization, we apply PCA
retaining $d = 16$ components (80.23% variance; 3D scree elbow captures
50.15%: PC1 31.6% overall depth, PC2 11.4% front- vs. back-loading, PC3
7.1% bookend vs. middlegame), sweep K-Means for $K \in \{2,\dots,6\}$
(`seed=2010`), and cross-validate stability against Gaussian Mixture
Models (GMM) via Adjusted Rand Index (ARI). Crucially, **$\Delta WP$ and
$Y_{\text{blunder}}$ are strictly excluded from clustering**, yielding
unbiased external validation via non-parametric player-level
Kruskal--Wallis tests.

## Analysis: Three Natural Archetypes and Zeitnot Resilience

$K^* = 3$ sits at the sharpest inertia elbow ($\Delta = -737.6$ from
$K=2\to 3$ vs. $-374.9$ for $K=3\to 4$), achieves **exact
$\text{ARI} = 1.0000$ invariance** between 16D and 3D embeddings, peaks
in K-Means vs. GMM agreement ($\text{ARI} = 0.728$ in 3D diag; $0.502$
in 16D spherical), and separates three crisp behavioral archetypes
(Table [5](#tab:rq4){reference-type="ref" reference="tab:rq4"},
Figure [6](#fig:rq4){reference-type="ref" reference="fig:rq4"}).

::: {#tab:rq4}
| **Archetype** | **$n$** | **Clock M40** | **Mean Elo** | **% Inc.** | **% Zeitnot** | **Normal Bl.** | **Zeitnot Bl.** | **Degrad. $\Delta$** |
|:---------------------|----:|---------:|---------:|-------:|------------:|---------:|--------------:|----------:|
| **Intuitive Blitzers** | 86 | 61.5% | 1906 | 4.3% | **5.1%** | 4.36% | 5.67% (**5.27%**) | +1.27 pp |
| **Steady Calculators** | 132 | 83.0% | **1985** | 6.4% | 10.5% | **4.26%** | 6.07% (5.64%) | **+1.85 pp** |
| **Time-Trouble Addicts** | 44 | 97.4% | 1762 | **27.4%** | 11.5% | 4.63% | 4.84% (5.63%) | +0.21 pp |
| *Kruskal--Wallis $H$ ($p$)* | --- | --- | 15.0 (.0006) | --- | **48.0 ($<10^{-10}$)** | 1.25 (.534) | 4.63 (.099) | **6.44 (.040)** |

: RQ4 External Validation of the Three Pacing Archetypes ($262$ Players, $406{,}804$ Joined Moves).

*Note:* Blunder rates report player-level means (pooled move-weighted Zeitnot rates shown in parentheses); Degrad. $\Delta = \text{Zeitnot} - \text{Normal}$.
:::

<figure id="fig:rq4" data-latex-placement="htbp">
<figure>
<img src="../reports/figures/fig_archetype_pacing_curves.png" style="height:4.6cm" />
<figcaption>PCA cluster separation &amp; 40-move pacing
curves.</figcaption>
</figure>
<figure>
<img src="../reports/figures/fig_archetype_resilience.png" style="height:4.6cm" />
<figcaption>Normal vs. Zeitnot blunder degradation by
archetype.</figcaption>
</figure>
<figcaption>RQ4 Behavioral Pacing Archetypes (<span
class="math inline"><em>K</em><sup>*</sup> = 3</span>, <span
class="math inline"><em>N</em> = 262</span> players): (a) Intuitive
Blitzers conserve 38.5% of their clock through Move 40 while
Time-Trouble Addicts front-load middlegame calculation; (b) Steady
Calculators suffer the sharpest accuracy drop when forced into <span
class="math inline"> ≤ 30s</span> (<span
class="math inline"><em>p</em> = 0.040</span>).</figcaption>
</figure>

## Discussion and Interpretation (RQ4)

**Intuitive Blitzers** ($n=86$, burning only 61.5% of their clock by
Move 40) are the **most practically resilient archetype**: they
experience less than half as many moves in Zeitnot (5.1%
vs. 10.5--11.5%, $p = 3.8\times 10^{-11}$) and achieve the lowest pooled
Zeitnot blunder rate (5.27%) and lowest pooled Zeitnot $\Delta WP$
(0.0346). Conversely, **Steady Calculators** ($n=132$, highest Elo at
1985 and lowest Normal-time pooled blunder rate at 3.93%) suffer the
**sharpest relative breakdown under Zeitnot** ($+1.85$ pp player /
$+1.70$ pp pooled, Kruskal--Wallis $p = 0.040$), vividly confirming
Kahneman's dual-process hypothesis: players optimized for deep System 2
calculation crash hardest when forced into sudden-death System 1 play.
Finally, **Time-Trouble Addicts** ($n=44$, lowest Elo at 1762, burning
97.4% of their clock by Move 40) show a smaller player-level delta
($+0.21$ pp) not from superior composure, but because they start from
the highest Normal-time blunder rate (4.63%) and play **27.4%** of their
moves with clock increment (vs. 4.3--6.4% for others), which buffers
extreme collapse.

# Conclusion, Synthesis, and Future Extensions

Synthesizing all five tracks yields a coherent empirical model of
bounded rationality under time pressure:

1.  **Non-Linear Time--Complexity Collapse (RQ1):** Time pressure and
    tactical branching interact synergistically
    ($\hat{\beta}_{C\times L} = -0.00189, p = 2.2\times 10^{-40}$; exact
    TreeSHAP interaction $+0.00184$ vs. $-0.00177~\Delta WP$), enabling
    XGBoost to more than double linear $R^2$ ($0.0968$ vs. $0.0414$).

2.  **Proportional Panic Law & Actionable Early Warning (RQ2):** Human
    panic follows a **10--12% relative-clock law** ($23\text{s}$ in 3+0,
    $36\text{s}$ in 5+0, $60\text{s}$ in 10+0), while pre-move XGBoost
    achieves $0.819$ ROC-AUC ($3.80\times$ PR-AUC lift; $1.58\times$
    lift from rhythm alone), capturing 39.6% of blunders in just 10% of
    moves.

3.  **Floor Compression, Acute Tilt, and Cognitive Freeze (RQ3):**
    Zeitnot multiplies blunder odds $5.60\times$ on equal boards (with
    Black and White collapsing symmetrically), acute loss streaks raise
    blunder odds $+5\%$ per loss while session length reflects survivor
    warm-up, and players pause $+1.0\text{s}$ longer on blunder moves
    before rushing afterward.

4.  **System 2 Fragility vs. Practical Pacing Resilience (RQ4):** Three
    robust pacing archetypes emerge ($K^*=3$, $\text{ARI}=1.000$);
    *Intuitive Blitzers* stay resilient by avoiding Zeitnot, whereas
    high-Elo *Steady Calculators* suffer the steepest breakdown when
    their clock runs out.

**Practical Impact & Extensions.** Online chess training platforms can
deploy calibrated Set B2 alerts to warn learners entering
high-complexity positions near their 12% clock threshold, especially
after a prior in-game blunder. Future work could incorporate
opening-book novelty depth, opponent-induced time-trouble tactics, and
causal instrumental variables (e.g., tournament Berserk incentives) to
isolate causal thinking-time returns free from position-difficulty
confounding.

# Data Science Lifecycle Reflection and Reproducibility

Our project executed every stage of the Data Science Life Cycle
iteratively rather than linearly:

- **Problem Framing $\to$ Acquisition:** Stratified Lichess API snowball
  sampling with HTTP 429 exponential backoff and idempotent NDJSON
  resume avoided multi-gigabyte dumps while guaranteeing balanced
  coverage across all four Elo brackets.

- **Auditing $\to$ Pivoting to Pure-Python Deterministic Cleaning:**
  Exploratory auditing exposed three issues that reshaped our
  architecture: (i) 96 mis-labeled focal games, (ii) 2,536 Berserk
  half-clock games requiring $I_{\text{eff}}=0$, and (iii) zero
  stochastic missingness, allowing us to drop R/MICE in favor of one
  unified, deterministic Python stack (`moves_nulls_handled.parquet`, 0
  nulls).

- **Modeling $\to$ Diagnostics-Driven Refinements:** Residual skewness
  in MixedLM triggered GEE/Logit validation; Schoenfeld violations in
  Cox PH triggered time-interaction sensitivity checks; single-threaded
  GBDT bottlenecks and Windows Python 3.13 `shap` import hangs prompted
  native C++ TreeSHAP (`pred_contribs=True`, exact to
  $<9\times 10^{-6}$, 20$\times$ faster) and phase-aware multithreading
  in `run_repro.py`.

- **One-Line End-to-End Reproducibility:** All parameters live in
  `config/config.yaml` (`random_seed: 2010`). Executing two single
  commands from the repository root regenerates the entire analytical
  pipeline, SHA-256 artifact manifest (**37/37** verified Phase 2--5
  artifacts, 0 skipped), and both Markdown and LaTeX final reports
  directly from live CSV tables:

::: center
`python run_repro.py --from-phase 2 && python generate_report.py`
:::

# Team Contribution Statement {#team-contribution-statement .unnumbered}

Group 7 collaborated through a single GitHub repository
(`plinh123/data2010-group7-chess-zeitnot`), a shared Google Sheets
milestone tracker, and standardized Parquet/YAML data contracts so
Tracks 3, 4, and 5 could execute in parallel on the identical cleaned
panel (`data/processed/moves_nulls_handled.parquet`).
Table [6](#tab:team){reference-type="ref" reference="tab:team"}
documents each member's formal role, code modules, and report
responsibilities.

::: {#tab:team}
| **Member** | **Role / GitHub** | **Primary Code Deliverables & Report Responsibilities** |
|:-----------------|----------------------|:--------------------------------------------------------------------------|
| **Do Phuong Linh** | Team Leader (`@plinh123`) | Led project framing, repository/config setup, Phase 1 Lichess API ingestion & 3NF SQLite/session architecture (`phase1_ingestion_py/`), Phase 2 mathematical formulation & deterministic null handling (`02_handle_nulls.py`), Track 3 Task #15 hierarchical mixed-effects/GEE/Logit (`01_mixed_effects.py`), Track 5 PCA/K-Means/GMM pacing archetypes & resilience (`phase5_clustering_py/`), end-to-end reproducibility runner (`run_repro.py`), presentation slides, and final report integration. |
| **Nguyen Ha My** | Statistical Inference (`@pery1812`) | Co-authored Phase 2 missingness audit (`null_handling_audit.csv`), co-built Track 3 analytical panels (`00_prep_inference_panels.py`), led Task #16 Cox Proportional Hazards survival analysis (`02_cox_survival.py`: Kaplan--Meier, time-varying & game-level Cox PH, Schoenfeld diagnostics, forest & survival figures), and authored RQ3 survival analysis narrative. |
| **Tran Tuan Phong** | Cleaning & Non-Parametric Tests (`@Moriarty2011`) | Co-authored Phase 2 filtering, Stockfish regex parsing, Berserk/lag clock cleaning (`01_audit_clean.py`), co-built Track 3 analytical panels, led Task #17 paired pre-/post-blunder Wilcoxon Signed-Rank testing (`03_paired_wilcoxon.py`: player/move/disjoint sensitivity, Holm--Bonferroni, Hodges--Lehmann CIs, timing-shift figure), and authored RQ3 timing-shift narrative. |
| **Le Cong Duy** | Supervised ML Co-Lead | Co-authored Phase 2 cleaning & audit rules (`01_audit_clean.py`), co-led Track 4 supervised ML architecture: Task #18 leakage-free player-grouped CV harness & feature contracts (`cv_utils.py`), Task #19 RQ1 continuous regression benchmark (`01_rq1_regression.py`: Dummy, Ridge, LightGBM, XGBoost, subgroup diagnostics, 2D PDP surfaces), and RQ1 ML interpretation. |
| **Lam Minh Tuan** | ML & Explainability Co-Lead | Supported Track 3 panel preparation and survival checks, co-led Track 4 RQ2 early-warning blunder classification (`02_rq2_classification.py`: Set B1 rhythm-only vs. Set B2 full pre-move ablation, Platt calibration, threshold trade-offs), Task #21 exact TreeSHAP explainability & critical panic clock discovery (`03_shap_panic_threshold.py`), and RQ2 interpretation. |

: Group 7 Roles, Track Ownership, Code Deliverables, and Contribution Breakdown.
:::

## Collaboration Workflow and Team Issue Audit {#collaboration-workflow-and-team-issue-audit .unnumbered}

- **Integration & Quality Assurance:** Every modeling track consumed the
  identical deterministic `moves_nulls_handled.parquet` snapshot and
  shared `random_seed = 2010` from `config/config.yaml`. Pull requests
  and branch merges were verified against `run_repro.py --verify-only`
  so all 37 pipeline artifacts remained conflict-free.

- **Schedule & Workload Adjustments:** During the final week, Track 4
  model training and integration ran tight against the deadline due to
  local Python 3.13 package/SHAP compatibility issues on Windows. The
  team coordinated proactively to resolve the native C++ TreeSHAP
  solution, validate all Track 4 deliverables via a shared handoff
  bundle, and integrate them cleanly into `run_repro.py`. All five
  members contributed to code, analysis, and final report preparation,
  with no unresolved team conflicts to report.

# Individual Reflections {#individual-reflections .unnumbered}

## Do Phuong Linh --- *Team Leader --- Ingestion Architecture, Mixed-Effects (Task #15), Track 5 & Reproducibility* {#do-phuong-linh-team-leader-ingestion-architecture-mixed-effects-task-15-track-5-reproducibility .unnumbered}

<!-- Paste Do Phuong Linh's individual reflection here (max 250 words). -->

## Nguyen Ha My --- *Statistical Inference Lead --- Null Audit & Cox Survival Analysis (Task #16)* {#nguyen-ha-my-statistical-inference-lead-null-audit-cox-survival-analysis-task-16 .unnumbered}

<!-- Paste Nguyen Ha My's individual reflection here (max 250 words). -->

## Tran Tuan Phong --- *Data Cleaning & Non-Parametric Inference Lead --- Phase 2 Cleaning & Paired Wilcoxon (Task #17)* {#tran-tuan-phong-data-cleaning-non-parametric-inference-lead-phase-2-cleaning-paired-wilcoxon-task-17 .unnumbered}

<!-- Paste Tran Tuan Phong's individual reflection here (max 250 words). -->

## Le Cong Duy --- *Supervised ML Co-Lead --- Phase 2 Cleaning, CV Harness (Task #18) & RQ1 Regression (Task #19)* {#le-cong-duy-supervised-ml-co-lead-phase-2-cleaning-cv-harness-task-18-rq1-regression-task-19 .unnumbered}

<!-- Paste Le Cong Duy's individual reflection here (max 250 words). -->

## Lam Minh Tuan --- *Supervised ML & Explainability Co-Lead --- RQ2 Early-Warning (Task #20) & TreeSHAP (Task #21)* {#lam-minh-tuan-supervised-ml-explainability-co-lead-rq2-early-warning-task-20-treeshap-task-21 .unnumbered}

<!-- Paste Lam Minh Tuan's individual reflection here (max 250 words). -->

# References {#references .unnumbered}

::: list

Bates, D., Mächler, M., Bolker, B., & Walker, S. (2015). Fitting linear
mixed-effects models using lme4. *Journal of Statistical Software*,
67(1), 1--48.

Chassy, P., & Gobet, F. (2011). Measuring chess experts' single-use
sequence knowledge: An archival study of departure from 'theoretical'
openings. *PLoS ONE*, 6(11), e26692.

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting
system. In *Proceedings of the 22nd ACM SIGKDD International Conference
on Knowledge Discovery and Data Mining* (pp. 785--794).

Cox, D. R. (1972). Regression models and life-tables. *Journal of the
Royal Statistical Society: Series B*, 34(2), 187--202.

Davidson-Pilon, C. (2019). *lifelines*: Survival analysis in Python.
*Journal of Open Source Software*, 4(40), 1317.

Glickman, M. E. (1995). The Glicko system. *Boston University Technical
Report*.

Holm, S. (1979). A simple sequentially rejective multiple test
procedure. *Scandinavian Journal of Statistics*, 6(2), 65--70.

Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of
Classification*, 2(1), 193--218.

Kahneman, D. (2011). *Thinking, Fast and Slow*. Farrar, Straus and
Giroux.

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu,
T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision
tree. In *Advances in Neural Information Processing Systems* (Vol. 30,
pp. 3146--3154).

Liang, K.-Y., & Zeger, S. L. (1986). Longitudinal data analysis using
generalized linear models. *Biometrika*, 73(1), 13--22.

Lichess.org. (2023). *Lichess Accuracy & Win Probability Formula* and
*Public REST API Documentation*. <https://lichess.org/api>

Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair,
B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From
local explanations to global understanding with explainable AI for
trees. *Nature Machine Intelligence*, 2(1), 56--67.

McIlroy-Young, R., Sen, S., Kleinberg, J., & Anderson, A. (2020).
Aligning superhuman AI with human behavior: Chess as a model system. In
*Proceedings of the 26th ACM SIGKDD Conference* (pp. 1677--1687).

Muggeo, V. M. R. (2003). Estimating regression models with unknown
break-points. *Statistics in Medicine*, 22(19), 3055--3071.

Platt, J. (1999). Probabilistic outputs for support vector machines and
comparisons to regularized likelihood methods. In *Advances in Large
Margin Classifiers* (pp. 61--74). MIT Press.

Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the
interpretation and validation of cluster analysis. *Journal of
Computational and Applied Mathematics*, 20, 53--65.

Seabold, S., & Perktold, J. (2010). *statsmodels*: Econometric and
statistical modeling with Python. In *Proceedings of the 9th Python in
Science Conference* (pp. 92--96).

Simon, H. A. (1955). A behavioral model of rational choice. *The
Quarterly Journal of Economics*, 69(1), 99--118.

Wilcoxon, F. (1945). Individual comparisons by ranking methods.
*Biometrics Bulletin*, 1(6), 80--83.
:::

# Appendix: Supplementary Diagnostics and Cleaning Audit {#appendix-supplementary-diagnostics-and-cleaning-audit .unnumbered}

::: {#tab:cleaning_audit}
| **Pipeline Stage / Null Column** | **Count Affected** | **Remaining Nulls** | **Deterministic Rule Applied** |
|:-----------------------------|-------------------:|-----------:|:-----------------------------------------------------|
| Raw Lichess Parquet $\to$ Clean Panel | 874,258 $\to$ 418,631 | 0 | Drop $<10$ plies (7 g), incomplete seq (200 g), ply 1--2, non-focal |
| Focal Flag Repair / Berserk / Lag | 3,458 / 2,536 / 95 | 0 | Re-align 96 games; Berserk $I_{\text{eff}}=0$; clamp negative lag to 0s |
| `eval_after` (Terminal Mates) | 645 rows | 0 | `move_san` ending in `#` $\to$ `#0`, $+10{,}000\text{ cp}$ ($+1{,}000$ clipped) |
| `burn_rate` (Sub-Second Clock) | 280 rows | 0 | Apply $0.5\text{s}$ denominator floor: $T_{\text{spent}} / \max(\text{Clock}_{t-1}, 0.5)$ |
| `winner` / `opp_prev_time` | 25,577 / 5,933 | 0 | Draws $\to$ `draw`; ply-3 White turn $\to 0.0\text{s}$ + missingness indicator flag |

: Phase 2 Deterministic Cleaning & Null-Handling Audit (`cleaning_audit.csv`, `null_handling_audit.csv`).
:::

<figure id="fig:appendix" data-latex-placement="htbp">
<figure>
<img src="../reports/figures/fig_cox_forest_hr.png" style="height:6.4cm" />
<figcaption>Task #16 Cox PH Hazard Ratios (player-clustered 95%
CI).</figcaption>
</figure>
<figure>
<img src="../reports/figures/fig_shap_summary_rq1_rq2.png" style="height:6.4cm" />
<figcaption>Task #21 Exact TreeSHAP beeswarm (RQ1 &amp; RQ2
Full).</figcaption>
</figure>
<p><br />
</p>
<figure>
<img src="../reports/figures/fig_shap_interaction_clock_complexity.png"
style="height:6.4cm" />
<figcaption>Task #21 Exact TreeSHAP Clock <span
class="math inline">×</span> Complexity interaction.</figcaption>
</figure>
<figure>
<img src="../reports/figures/fig_mixed_effects_qq.png" style="height:6.4cm" />
<figcaption>Task #15 MixedLM residual Q–Q justifying
GEE/Logit.</figcaption>
</figure>
<figcaption>Supplementary validation diagnostics across Phase 3 (Cox PH
&amp; MixedLM Q–Q) and Phase 4 (Exact TreeSHAP beeswarm &amp; pairwise
interaction matrix).</figcaption>
</figure>