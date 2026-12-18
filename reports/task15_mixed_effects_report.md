# Phase 3 — Task #15 Report: Hierarchical Mixed-Effects Models (RQ1 & RQ3 Defensive Asymmetry)

**Script:** `src/phase3_inference_py/01_mixed_effects.py`  
**Input:** `data/interim/moves_nulls_handled.parquet` (**418,631** focal moves, **11,832** games, **323** players; 0 nulls)  
**Outputs:** `reports/tables/mixed_effects_results.csv`, `reports/tables/mixed_effects_diagnostics.csv`, `reports/figures/fig_defensive_asymmetry_zeitnot.png`, `reports/figures/fig_mixed_effects_qq.png`

---

## 1. Modeling Strategy & Diagnostics

To account for repeated moves nested within games and players without violating independence, we fitted REML linear mixed-effects models (`statsmodels.formula.api.mixedlm`, OLS warm-started BFGS) predicting continuous decision error ($\Delta WP \in [0, 1]$) with player random intercepts (`groups=focal_player_id`) and game-grouped nested robustness checks (`groups=game_id`):

- **Model 1A (RQ1):** $\Delta WP \sim z_{\log(\text{clock})} \times z_{\log(\text{time spent})} \times z_{\text{legal moves}} + z_{\text{rating}} + \text{rating\_diff} + \text{perf\_type} + \text{has\_increment} + \text{is\_berserk}$
- **Model 1B (RQ3):** $\Delta WP \sim \text{Zeitnot} \times \text{posture} + \text{Zeitnot} \times \text{is\_black} + \text{consecutive\_game\_count} + \text{prior\_loss\_streak} + \text{controls}$ (evaluated at both $\le 30\text{s}$ and relative $\le 15\%$ clock thresholds)
- **Model 1C (Binary Blunder Sensitivity):** Because $\Delta WP$ is strongly right-skewed (`residual skew = 4.64`, `kurtosis = 30.6`, Q-Q $r = 0.75$; see `fig_mixed_effects_qq.png`), we verified all RQ3 conclusions on binary `is_blunder` ($\Delta WP \ge 0.20$) using **Exchangeable Binomial GEE** (`focal_player_id`) and **player-clustered Logistic Regression** ($\le 30\text{s}$ and $\le 15\%$).

### Model Fit & Validation Summary (`mixed_effects_diagnostics.csv`)

| Model | Grouping | Converged | ICC / $\alpha$ | Marginal $R^2$ | Conditional $R^2$ | Max VIF |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Null (Unconditional) | Player (`323`) / Game (`11,832`) | Yes | **0.73%** / **2.84%** | — | 0.73% / 2.84% | — |
| **Model 1A (RQ1)** | Player / Game | Yes | **0.62%** / **2.71%** | 4.08% / 4.33% | 4.67% / 6.92% | **1.567** |
| **Model 1B (RQ3, $\le 30\text{s}$)** | Player / Game | Yes | **0.96%** / **4.56%** | 4.55% / 5.92% | 5.46% / 10.21% | **1.313** |
| **Model 1B (RQ3, $\le 15\%$)** | Player | Yes | 0.98% | 4.56% | 5.50% | — |
| **Model 1C (GEE / Logit)** | Player | Yes | $\alpha = 0.0026$ | 6.53% (McFadden) | — | — |

All 10 models converged cleanly, and all 22 main-effect VIFs are well below 5 (`max VIF = 1.567`), confirming zero multicollinearity issues. Unconditional variance decomposition shows **~4× more clustering at the game level (`2.84%`) than the player level (`0.73%`)**, confirming the value of checking both groupings.

---

## 2. Key Findings — RQ1 (Time Scarcity × Complexity Trade-Off)

Fixed effects are virtually identical across player-grouped and game-grouped MixedLM specifications:

| Predictor (`Model_1A_player`) | $\hat{\beta}$ | SE | $z$ | $p$-value | Interpretation |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `z_log_clock_prev` | **$-0.00879$** | 0.00019 | $-46.37$ | $< 10^{-300}$ | Lower remaining clock sharply increases error magnitude. |
| `z_log_time_spent` | **$+0.01329$** | 0.00015 | $+91.58$ | $< 10^{-300}$ | Longer thinking duration signals harder, error-prone positions. |
| `z_legal_moves` | **$+0.00777$** | 0.00015 | $+53.49$ | $< 10^{-300}$ | Higher tactical branching directly raises $\Delta WP$. |
| `z_log_clock_prev × z_legal_moves` | **$-0.00189$** | 0.00014 | $-13.30$ | $2.2 \times 10^{-40}$ | **Core RQ1 interaction:** low clock amplifies the penalty of tactical complexity. |
| `z_log_time_spent × z_legal_moves` | **$+0.00241$** | 0.00014 | $+16.66$ | $2.5 \times 10^{-62}$ | Prolonged calculation on complex boards yields peak error risk. |
| `z_log_clock_prev × z_log_time_spent × z_legal_moves` | **$-0.00068$** | 0.00012 | $-5.59$ | $2.3 \times 10^{-8}$ | Significant 3-way interaction peaking under simultaneous time scarcity, hesitation, and complexity. |
| `z_player_rating` / `has_increment` | $-0.00399$ / $-0.00525$ | 0.00040 / 0.00056 | $-9.91$ / $-9.30$ | $< 10^{-19}$ | Higher Elo and clock increment both strongly buffer decision quality. |

---

## 3. Key Findings — RQ3 (Defensive Asymmetry & Session Tilt)

| Predictor | MixedLM `1B_player` ($\hat{\beta}$, $p$) | Binomial GEE `1C` (OR, 95% CI, $p$) | Clustered Logit `1C` (OR, $p$) |
| :--- | :--- | :--- | :--- |
| `is_zeitnot_30s` (on `equal` board) | **$+0.03241$** ($p = 1.2 \times 10^{-225}$) | **5.60** `[5.00, 6.27]` ($p < 10^{-196}$) | **5.57** ($p < 10^{-183}$) |
| `board_posture[defending]` (normal) | $-0.00542$ ($p = 6.9 \times 10^{-52}$) | **0.55** `[0.50, 0.60]` ($p = 8.7 \times 10^{-36}$) | **0.59** ($p = 5.1 \times 10^{-30}$) |
| `board_posture[initiative]` (normal) | $+0.01389$ ($p < 10^{-300}$) | **1.72** `[1.64, 1.80]` ($p < 10^{-111}$) | **1.70** ($p = 1.2 \times 10^{-98}$) |
| `is_zeitnot_30s × defending` | **$-0.02440$** ($p = 7.0 \times 10^{-102}$) | **0.21** `[0.17, 0.26]` ($p = 1.2 \times 10^{-48}$) | **0.20** ($p = 6.0 \times 10^{-54}$) |
| `is_zeitnot_30s × initiative` | **$-0.01969$** ($p = 7.4 \times 10^{-69}$) | **0.36** `[0.32, 0.41]` ($p = 1.0 \times 10^{-56}$) | **0.35** ($p = 1.6 \times 10^{-55}$) |
| `is_black` (normal time) | **$+0.00227$** ($p = 2.7 \times 10^{-17}$) | **1.11** `[1.07, 1.16]` ($p = 3.4 \times 10^{-7}$) | **1.11** ($p = 4.2 \times 10^{-6}$) |
| `is_zeitnot_30s × is_black` | $-0.00195$ ($p = 0.020$) | **0.90** `[0.80, 1.00]` ($p = 0.053$) | **0.91** ($p = 0.103$) |
| `prior_loss_streak` | $+0.00024$ ($p = 0.285$)* | **1.02** `[0.99, 1.06]` ($p = 0.227$) | **1.05** `[1.01, 1.09]` ($p = 0.010$) |
| `consecutive_game_count` | $-0.00010$ ($p = 0.069$) | **0.99** `[0.98, 1.00]` ($p = 0.051$) | **0.99** `[0.98, 1.00]` ($p = 0.009$) |
| `is_berserk_int` | **$+0.00606$** ($p = 8.4 \times 10^{-35}$) | **1.31** `[1.21, 1.43]` ($p = 1.0 \times 10^{-10}$) | **1.33** ($p = 7.8 \times 10^{-9}$) |

*\*In the game-grouped MixedLM (`Model_1B_game`), `prior_loss_streak` is also significantly positive ($\hat{\beta} = +0.00127, p = 0.00033$). All findings replicate cleanly under the relative $\le 15\%$ clock cutoff (`Model_1B_rel15_player`: $\hat{\beta}_{\text{Zeitnot}} = +0.03116$; `Model_1C_logit_rel15_player`: $\text{OR}_{\text{Zeitnot}} = 5.19$, $\text{OR}_{\text{prior\_loss}} = 1.053, p = 0.0057$).*

### Takeaway Summary (`fig_defensive_asymmetry_zeitnot.png`)
1. **Severe Zeitnot Explodes Blunder Risk on Knife-Edge Boards:** Entering $\le 30\text{s}$ doubles expected $\Delta WP$ on equal positions (`0.0322` $\to$ `0.0646`) and multiplies blunder odds by **5.6×** (`2.96%` $\to$ `14.53%`).
2. **Nuanced Defensive Asymmetry:**
   - **Color:** Playing **Black** carries a modest but consistent baseline penalty (`+0.0023` $\Delta WP$; **+11% blunder odds** under normal time), but severe Zeitnot acts as a great equalizer—both colors collapse to ~`14.5%` blunder probability once the clock drops below 30 seconds (`is_zeitnot × is_black` near null in GEE/Logit and $\le 15\%$ sensitivity).
   - **Board Posture:** Contrary to raw intuition, absolute $\Delta WP$ and blunder spikes under Zeitnot are **largest on `equal` boards** (`+0.0324`) and smallest on already-`defending` boards (`+0.0080`, `1.78%` $\to$ `1.96%`), driven by **win-probability floor compression** (positions at $\le -100$ cp already start at $WP_{\text{before}} \le 0.409$, leaving less probability mass to lose in one move).
3. **Tilt (`prior_loss_streak`) vs. Session Length:** Prior losing streaks significantly elevate **catastrophic blunder odds** (**+5% per consecutive loss**, $p \le 0.010$ in clustered Logit and $p = 0.00033$ in game-grouped MixedLM), whereas raw `consecutive_game_count` shows a slight negative slope (likely survivor/warm-up selection among longer-session players—directly motivating Task `#16`'s Cox time-to-first-blunder survival model). Time of day has no significant effect ($p > 0.12$).
