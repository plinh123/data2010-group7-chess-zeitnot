#!/usr/bin/env python3
"""
Phase 4 - Task #20 (Python): RQ2 Early-Warning Blunder Classification (Set B1 vs Set B2).

Predicts imminent blunder (is_blunder = 1 if win_prob_loss >= 0.20, ~4.28% base rate)
BEFORE the move is played using strict 5-fold player-grouped StratifiedGroupKFold
(0 player/game/session overlap). Runs a strict ablation across TWO pre-move feature sets:
  - Set B1 (Strict Rhythm-Only, 28 features): clock state, strictly causal lags/rolling
    thinking rhythm, opponent prior time, time control, session fatigue. ZERO board eval,
    ZERO legal_moves_count, ZERO player rating, ZERO current move duration.
  - Set B2 (Full Pre-Move Context, 36 features): Set B1 + pre-move board eval, wp_before,
    is_defending, legal_moves_count, rating/rating_diff, prior_blunders_in_game. Still
    ZERO current move duration or post-move info.

Benchmarks DummyClassifier, LogisticRegression (balanced + inside-fold Platt recalibration),
LightGBM (balanced + inside-fold Platt recalibration), XGBoost (scale_pos_weight + Platt),
and XGBoost (native binary:logistic log-loss) on both feature sets.

Outputs:
  - reports/tables/rq2_classification_cv_metrics.csv
  - reports/tables/rq2_threshold_tradeoff.csv
  - reports/figures/fig_rq2_pr_roc_calibration.png
  - outputs/models/xgb_rq2_rhythm.joblib
  - outputs/models/xgb_rq2_full.joblib

Run from repo root:
    python -m src.phase4_ml_py.02_rq2_classification
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from src.phase4_ml_py.cv_utils import (
    CATEGORICAL_COLS,
    DEFAULT_CONFIG,
    DEFAULT_INPUT,
    PROJECT_ROOT,
    SET_B1_FEATURES,
    SET_B1_NUMERIC,
    SET_B2_FEATURES,
    SET_B2_NUMERIC,
    assert_feature_contracts,
    build_linear_preprocessor,
    build_tree_preprocessor,
    get_classification_folds,
    load_and_engineer_ml_frame,
    load_ml_config,
)

OUT_METRICS_CSV = PROJECT_ROOT / "reports" / "tables" / "rq2_classification_cv_metrics.csv"
OUT_THRESH_CSV = PROJECT_ROOT / "reports" / "tables" / "rq2_threshold_tradeoff.csv"
OUT_FIG_PATH = PROJECT_ROOT / "reports" / "figures" / "fig_rq2_pr_roc_calibration.png"
OUT_MODEL_B1 = PROJECT_ROOT / "outputs" / "models" / "xgb_rq2_rhythm.joblib"
OUT_MODEL_B2 = PROJECT_ROOT / "outputs" / "models" / "xgb_rq2_full.joblib"


def _safe_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def platt_recalibrate(
    p_es: np.ndarray,
    y_es: np.ndarray,
    p_va: np.ndarray,
) -> np.ndarray:
    """Fit a monotonic 1D Platt logistic calibrator on inner holdout logits (preserves PR/ROC ranking)."""
    cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=300)
    cal.fit(_safe_logit(p_es).reshape(-1, 1), y_es)
    return cal.predict_proba(_safe_logit(p_va).reshape(-1, 1))[:, 1]


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute quantile-binned Expected Calibration Error (ECE)."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(y_prob, quantiles))
    if len(edges) <= 2:
        return float(abs(np.mean(y_prob) - np.mean(y_true)))
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lo) & (y_prob <= hi if hi == edges[-1] else y_prob < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def compute_clf_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute PR-AUC, ROC-AUC, Brier, Log-Loss, ECE, Top-10% alert Recall/Precision, and Best F1."""
    base_rate = float(np.mean(y_true))
    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    ll = float(log_loss(y_true, np.clip(y_prob, 1e-6, 1.0 - 1e-6)))
    ece = compute_ece(y_true, y_prob, n_bins=10)

    # Top-10% alert rate operating point
    k10 = max(1, int(round(0.10 * len(y_true))))
    top10_idx = np.argpartition(y_prob, -k10)[-k10:]
    tp10 = int(np.sum(y_true[top10_idx]))
    prec10 = tp10 / k10
    rec10 = tp10 / max(int(np.sum(y_true)), 1)

    # Optimal F1 over precision-recall curve
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    denom = prec + rec
    f1s = np.divide(2.0 * prec * rec, denom, out=np.zeros_like(denom), where=denom > 0)
    best_f1 = float(np.max(f1s))

    return {
        "base_rate": base_rate,
        "pr_auc": pr_auc,
        "pr_auc_lift": pr_auc / max(base_rate, 1e-9),
        "roc_auc": roc_auc,
        "brier_score": brier,
        "log_loss": ll,
        "ece_10bin": ece,
        "f1_optimal": best_f1,
        "precision_at_top10pct": float(prec10),
        "recall_at_top10pct": float(rec10),
        "lift_at_top10pct": float(prec10 / max(base_rate, 1e-9)),
    }


def make_inner_stratified_player_split(
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a 1-fold (~17%) player-grouped stratified holdout strictly inside outer train fold."""
    inner_sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    fit_rel, es_rel = next(inner_sgkf.split(np.zeros(len(y_tr)), y_tr, groups=groups_tr))
    assert len(set(groups_tr[fit_rel]) & set(groups_tr[es_rel])) == 0
    return fit_rel, es_rel


def run_feature_set_cv(
    df: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
    feature_set_name: str,
    numeric_cols: list[str],
    categorical_cols: list[str],
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, list[dict[str, float]]], dict[str, list[int]]]:
    """Run strict 5-fold StratifiedGroupKFold CV for a single feature set (Set B1 or Set B2)."""
    feats = numeric_cols + categorical_cols
    X_all = df[feats].copy()
    y_all = df["is_blunder"].to_numpy("int64")
    players_all = df["focal_player_id"].to_numpy()

    model_names = [
        "Dummy_Prior",
        "Logistic_Balanced_Cal",
        "LightGBM_Balanced_Cal",
        "XGBoost_Weighted_Cal",
        "XGBoost_LogLoss",
    ]
    oof_probs = {m: np.zeros(len(df), dtype="float64") for m in model_names}
    fold_metrics = {m: [] for m in model_names}
    best_iters = {"LightGBM_Balanced_Cal": [], "XGBoost_Weighted_Cal": [], "XGBoost_LogLoss": []}

    print(f"\n--- Running 5-fold StratifiedGroupKFold for {feature_set_name} ({len(feats)} features) ---")
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        X_tr_raw, y_tr = X_all.iloc[tr_idx], y_all[tr_idx]
        X_va_raw, y_va = X_all.iloc[va_idx], y_all[va_idx]
        players_tr = players_all[tr_idx]

        fit_rel, es_rel = make_inner_stratified_player_split(y_tr, players_tr, seed=seed + 200 + fold_idx)
        X_fit_raw, y_fit = X_tr_raw.iloc[fit_rel], y_tr[fit_rel]
        X_es_raw, y_es = X_tr_raw.iloc[es_rel], y_tr[es_rel]

        n_pos = int(np.sum(y_fit == 1))
        n_neg = int(np.sum(y_fit == 0))
        spw = float(n_neg / max(n_pos, 1))

        # 1. DummyClassifier (prior)
        dummy = DummyClassifier(strategy="prior")
        dummy.fit(X_tr_raw, y_tr)
        p_dummy = dummy.predict_proba(X_va_raw)[:, 1]
        oof_probs["Dummy_Prior"][va_idx] = p_dummy
        fold_metrics["Dummy_Prior"].append(compute_clf_metrics(y_va, p_dummy))

        # 2. LogisticRegression (class_weight="balanced" + inside-fold Platt recalibration)
        lin_prep = build_linear_preprocessor(numeric_cols, categorical_cols)
        X_fit_lin = lin_prep.fit_transform(X_fit_raw)
        X_es_lin = lin_prep.transform(X_es_raw)
        X_va_lin = lin_prep.transform(X_va_raw)
        logreg = LogisticRegression(
            class_weight="balanced",
            C=1.0,
            max_iter=500,
            random_state=seed + fold_idx,
        )
        logreg.fit(X_fit_lin, y_fit)
        p_es_lr = logreg.predict_proba(X_es_lin)[:, 1]
        p_va_lr_raw = logreg.predict_proba(X_va_lin)[:, 1]
        p_va_lr = platt_recalibrate(p_es_lr, y_es, p_va_lr_raw)
        oof_probs["Logistic_Balanced_Cal"][va_idx] = p_va_lr
        fold_metrics["Logistic_Balanced_Cal"].append(compute_clf_metrics(y_va, p_va_lr))

        # Tree preprocessor fit ONLY on inner fit split
        tree_prep = build_tree_preprocessor(numeric_cols, categorical_cols)
        X_fit_tree = tree_prep.fit_transform(X_fit_raw).astype("float32")
        X_es_tree = tree_prep.transform(X_es_raw).astype("float32")
        X_va_tree = tree_prep.transform(X_va_raw).astype("float32")

        # 3. LightGBM (balanced + inside-fold Platt recalibration)
        lgbm = lgb.LGBMClassifier(
            n_estimators=1500,
            learning_rate=0.04,
            num_leaves=63,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.2,
            reg_lambda=2.0,
            scale_pos_weight=spw,
            random_state=seed + fold_idx,
            n_jobs=-1,
            verbosity=-1,
        )
        lgbm.fit(
            X_fit_tree,
            y_fit,
            eval_set=[(X_es_tree, y_es)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        best_iters["LightGBM_Balanced_Cal"].append(max(int(lgbm.best_iteration_ or 200), 50))
        p_va_lgb = platt_recalibrate(
            lgbm.predict_proba(X_es_tree)[:, 1],
            y_es,
            lgbm.predict_proba(X_va_tree)[:, 1],
        )
        oof_probs["LightGBM_Balanced_Cal"][va_idx] = p_va_lgb
        fold_metrics["LightGBM_Balanced_Cal"].append(compute_clf_metrics(y_va, p_va_lgb))

        # 4. XGBoost (scale_pos_weight + inside-fold Platt recalibration)
        xgb_w = XGBClassifier(
            tree_method="hist",
            n_estimators=1500,
            learning_rate=0.04,
            max_depth=6,
            min_child_weight=100,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.2,
            reg_lambda=2.0,
            scale_pos_weight=spw,
            eval_metric="aucpr",
            early_stopping_rounds=40,
            random_state=seed + fold_idx,
            n_jobs=-1,
        )
        xgb_w.fit(X_fit_tree, y_fit, eval_set=[(X_es_tree, y_es)], verbose=False)
        best_iters["XGBoost_Weighted_Cal"].append(max(int((xgb_w.best_iteration or 200) + 1), 50))
        p_va_xgbw = platt_recalibrate(
            xgb_w.predict_proba(X_es_tree)[:, 1],
            y_es,
            xgb_w.predict_proba(X_va_tree)[:, 1],
        )
        oof_probs["XGBoost_Weighted_Cal"][va_idx] = p_va_xgbw
        fold_metrics["XGBoost_Weighted_Cal"].append(compute_clf_metrics(y_va, p_va_xgbw))

        # 5. XGBoost (native binary:logistic — naturally well-calibrated true probabilities)
        xgb_ll = XGBClassifier(
            tree_method="hist",
            n_estimators=1500,
            learning_rate=0.04,
            max_depth=6,
            min_child_weight=100,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.2,
            reg_lambda=2.0,
            scale_pos_weight=1.0,
            eval_metric="logloss",
            early_stopping_rounds=40,
            random_state=seed + fold_idx,
            n_jobs=-1,
        )
        xgb_ll.fit(X_fit_tree, y_fit, eval_set=[(X_es_tree, y_es)], verbose=False)
        best_iters["XGBoost_LogLoss"].append(max(int((xgb_ll.best_iteration or 200) + 1), 50))
        p_va_xgbll = xgb_ll.predict_proba(X_va_tree)[:, 1]
        oof_probs["XGBoost_LogLoss"][va_idx] = p_va_xgbll
        fold_metrics["XGBoost_LogLoss"].append(compute_clf_metrics(y_va, p_va_xgbll))

        print(
            f"  Fold {fold_idx + 1}/5 | "
            f"LogReg PR={fold_metrics['Logistic_Balanced_Cal'][-1]['pr_auc']:.4f} | "
            f"LGBM PR={fold_metrics['LightGBM_Balanced_Cal'][-1]['pr_auc']:.4f} | "
            f"XGB-W PR={fold_metrics['XGBoost_Weighted_Cal'][-1]['pr_auc']:.4f} | "
            f"XGB-LL PR={fold_metrics['XGBoost_LogLoss'][-1]['pr_auc']:.4f} "
            f"(ROC={fold_metrics['XGBoost_LogLoss'][-1]['roc_auc']:.4f}, "
            f"Brier={fold_metrics['XGBoost_LogLoss'][-1]['brier_score']:.5f})"
        )

    return oof_probs, fold_metrics, best_iters


def build_threshold_tradeoff_table(
    y_true: np.ndarray,
    prob_map: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Compute alert-rate and F1-optimal precision/recall/lift operating points."""
    base_rate = float(np.mean(y_true))
    n_total = len(y_true)
    n_pos = int(np.sum(y_true))
    rows = []

    for label, y_prob in prob_map.items():
        # Fixed alert-rate policies: Top 1%, 5%, 10%, 15%, 20%, 30%
        for alert_pct in (1.0, 5.0, 10.0, 15.0, 20.0, 30.0):
            thresh = float(np.quantile(y_prob, 1.0 - alert_pct / 100.0))
            flagged = y_prob >= thresh
            tp = int(np.sum(flagged & (y_true == 1)))
            fp = int(np.sum(flagged & (y_true == 0)))
            fn = n_pos - tp
            prec = tp / max(tp + fp, 1)
            rec = tp / max(n_pos, 1)
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            rows.append(
                {
                    "model_scope": label,
                    "operating_point": f"Top_{int(alert_pct)}pct_alerts",
                    "threshold": round(thresh, 6),
                    "actual_alert_rate_pct": round(float(np.mean(flagged) * 100.0), 3),
                    "precision": round(prec, 5),
                    "recall": round(rec, 5),
                    "f1": round(f1, 5),
                    "lift_over_base": round(prec / max(base_rate, 1e-9), 3),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "n_flagged": tp + fp,
                }
            )

        # F1-optimal threshold
        prec_arr, rec_arr, thr_arr = precision_recall_curve(y_true, y_prob)
        denom = prec_arr[:-1] + rec_arr[:-1]
        f1_arr = np.divide(2.0 * prec_arr[:-1] * rec_arr[:-1], denom, out=np.zeros_like(denom), where=denom > 0)
        best_i = int(np.argmax(f1_arr))
        opt_thr = float(thr_arr[best_i])
        flagged = y_prob >= opt_thr
        tp = int(np.sum(flagged & (y_true == 1)))
        fp = int(np.sum(flagged & (y_true == 0)))
        fn = n_pos - tp
        prec = tp / max(tp + fp, 1)
        rec = tp / max(n_pos, 1)
        rows.append(
            {
                "model_scope": label,
                "operating_point": "F1_optimal",
                "threshold": round(opt_thr, 6),
                "actual_alert_rate_pct": round(float(np.mean(flagged) * 100.0), 3),
                "precision": round(prec, 5),
                "recall": round(rec, 5),
                "f1": round(float(f1_arr[best_i]), 5),
                "lift_over_base": round(prec / max(base_rate, 1e-9), 3),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "n_flagged": tp + fp,
            }
        )

    return pd.DataFrame(rows)


def fit_final_xgb_clf_bundle(
    df: pd.DataFrame,
    task_name: str,
    numeric_cols: list[str],
    categorical_cols: list[str],
    n_estimators: int,
    use_class_weight: bool,
    seed: int,
    cv_summary: dict,
) -> dict:
    """Refit final XGBClassifier on full dataset (natural logloss or weighted)."""
    raw_features = numeric_cols + categorical_cols
    X_raw = df[raw_features].copy()
    y = df["is_blunder"].to_numpy("int64")

    preprocessor = build_tree_preprocessor(numeric_cols, categorical_cols)
    X_proc = preprocessor.fit_transform(X_raw).astype("float32")
    feature_names = list(preprocessor.get_feature_names_out())

    spw = float(np.sum(y == 0) / max(int(np.sum(y == 1)), 1)) if use_class_weight else 1.0
    model = XGBClassifier(
        tree_method="hist",
        n_estimators=n_estimators,
        learning_rate=0.04,
        max_depth=6,
        min_child_weight=100,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.2,
        reg_lambda=2.0,
        scale_pos_weight=spw,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(X_proc, y, verbose=False)

    return {
        "task": task_name,
        "target": "is_blunder",
        "model": model,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "raw_features": list(raw_features),
        "numeric_cols": list(numeric_cols),
        "categorical_cols": list(categorical_cols),
        "n_estimators": n_estimators,
        "scale_pos_weight": spw,
        "seed": seed,
        "cv_summary": cv_summary,
    }


def plot_pr_roc_calibration(
    y_true: np.ndarray,
    oof_b1: dict[str, np.ndarray],
    oof_b2: dict[str, np.ndarray],
    win_b1_name: str,
    win_b2_name: str,
    out_path: Path,
) -> None:
    """Render 3-panel PR, ROC, and Calibration reliability curves comparing Set B1 vs Set B2."""
    plt.rcParams.update({"font.size": 9.8, "axes.edgecolor": "#444444", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=300)
    base_rate = float(np.mean(y_true))

    curves = [
        ("Set B2 (Full) — XGBoost", oof_b2[win_b2_name], "#1B4F72", "-", 2.3),
        ("Set B2 (Full) — LightGBM", oof_b2["LightGBM_Balanced_Cal"], "#2E86C1", "--", 1.7),
        ("Set B2 (Full) — LogReg", oof_b2["Logistic_Balanced_Cal"], "#85C1E9", ":", 1.7),
        ("Set B1 (Rhythm) — XGBoost", oof_b1[win_b1_name], "#C0392B", "-", 2.3),
        ("Set B1 (Rhythm) — LightGBM", oof_b1["LightGBM_Balanced_Cal"], "#E67E22", "--", 1.7),
        ("Set B1 (Rhythm) — LogReg", oof_b1["Logistic_Balanced_Cal"], "#F5B041", ":", 1.7),
    ]

    # Panel A: Precision-Recall
    ax = axes[0]
    for label, probs, col, ls, lw in curves:
        prec, rec, _ = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        # Subsample points cleanly for crisp vector-like rendering
        step = max(1, len(rec) // 1500)
        ax.plot(rec[::step], prec[::step], color=col, linestyle=ls, linewidth=lw, label=f"{label} (AP={ap:.3f})")
    ax.axhline(base_rate, color="#555555", linestyle="-.", linewidth=1.3, label=f"Base rate ({base_rate*100:.2f}%)")
    ax.set_xlabel("Recall (Share of Blunders Flagged)", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("Precision (True Blunder Rate in Alerts)", fontsize=10.2, fontweight="bold")
    ax.set_title("A. Precision–Recall Curve", fontsize=11, fontweight="bold", pad=9)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.55)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Panel B: ROC Curve
    ax2 = axes[1]
    for label, probs, col, ls, lw in curves:
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc = roc_auc_score(y_true, probs)
        step = max(1, len(fpr) // 1500)
        ax2.plot(fpr[::step], tpr[::step], color=col, linestyle=ls, linewidth=lw, label=f"{label} (AUC={auc:.3f})")
    ax2.plot([0, 1], [0, 1], color="#666666", linestyle="-.", linewidth=1.2, label="Random (AUC=0.500)")
    ax2.set_xlabel("False Positive Rate", fontsize=10.2, fontweight="bold")
    ax2.set_ylabel("True Positive Rate (Recall)", fontsize=10.2, fontweight="bold")
    ax2.set_title("B. ROC Curve", fontsize=11, fontweight="bold", pad=9)
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True)

    # Panel C: Calibration Reliability Curve (10 quantile bins)
    ax3 = axes[2]
    cal_curves = [
        ("Set B2 (Full) — XGBoost", oof_b2[win_b2_name], "#1B4F72", "o"),
        ("Set B1 (Rhythm) — XGBoost", oof_b1[win_b1_name], "#C0392B", "s"),
        ("Set B2 (Full) — LogReg Cal", oof_b2["Logistic_Balanced_Cal"], "#5DADE2", "^"),
        ("Set B1 (Rhythm) — LogReg Cal", oof_b1["Logistic_Balanced_Cal"], "#F39C12", "v"),
    ]
    max_p = 0.0
    for label, probs, col, marker in cal_curves:
        frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=12, strategy="quantile")
        brier = brier_score_loss(y_true, probs)
        ece = compute_ece(y_true, probs, n_bins=10)
        max_p = max(max_p, float(np.max(mean_pred)), float(np.max(frac_pos)))
        ax3.plot(
            mean_pred,
            frac_pos,
            color=col,
            marker=marker,
            linewidth=2.0,
            markersize=5.5,
            label=f"{label}\n(Brier={brier:.4f}, ECE={ece:.4f})",
        )
    lim = min(0.50, max(0.28, max_p * 1.15))
    ax3.plot([0, lim], [0, lim], color="#444444", linestyle="--", linewidth=1.3, label="Perfect Calibration")
    ax3.set_xlabel("Mean Predicted Blunder Probability", fontsize=10.2, fontweight="bold")
    ax3.set_ylabel("Observed Blunder Frequency", fontsize=10.2, fontweight="bold")
    ax3.set_title("C. Probability Calibration (12 Quantile Bins)", fontsize=11, fontweight="bold", pad=9)
    ax3.set_xlim(0.0, lim)
    ax3.set_ylim(0.0, lim)
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(loc="upper left", fontsize=7.6, frameon=True)

    fig.suptitle(
        "RQ2 Pre-Move Blunder Early-Warning: Strict Rhythm-Only (Set B1) vs. Full Pre-Move Context (Set B2)",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    cfg = load_ml_config(args.config)
    df = load_and_engineer_ml_frame(args.input, cfg=cfg)
    assert_feature_contracts(df)
    folds = get_classification_folds(df, n_splits=cfg.n_splits, random_seed=cfg.random_seed)
    y_true = df["is_blunder"].to_numpy("int64")

    print(
        f"=== Task #20: RQ2 Pre-Move Blunder Classification (N={len(df):,}, "
        f"blunders={int(y_true.sum()):,} [{y_true.mean()*100:.2f}%]) ==="
    )

    oof_b1, fm_b1, iters_b1 = run_feature_set_cv(
        df, folds, "Set_B1_Rhythm", SET_B1_NUMERIC, CATEGORICAL_COLS, seed=cfg.random_seed
    )
    oof_b2, fm_b2, iters_b2 = run_feature_set_cv(
        df, folds, "Set_B2_Full", SET_B2_NUMERIC, CATEGORICAL_COLS, seed=cfg.random_seed
    )

    # Assemble CV metrics CSV
    rows = []
    for fs_name, n_feats, oof_d, fm_d, it_d in [
        ("Set_B1_Rhythm", len(SET_B1_FEATURES), oof_b1, fm_b1, iters_b1),
        ("Set_B2_Full", len(SET_B2_FEATURES), oof_b2, fm_b2, iters_b2),
    ]:
        for model_name, probs in oof_d.items():
            ov = compute_clf_metrics(y_true, probs)
            fms = fm_d[model_name]
            rows.append(
                {
                    "feature_set": fs_name,
                    "n_features": n_feats,
                    "model": model_name,
                    "base_rate": round(ov["base_rate"], 6),
                    "oof_pr_auc": round(ov["pr_auc"], 6),
                    "fold_pr_auc_mean": round(float(np.mean([m["pr_auc"] for m in fms])), 6),
                    "fold_pr_auc_sd": round(float(np.std([m["pr_auc"] for m in fms], ddof=1)), 6),
                    "pr_auc_lift_vs_base": round(ov["pr_auc_lift"], 4),
                    "oof_roc_auc": round(ov["roc_auc"], 6),
                    "fold_roc_auc_mean": round(float(np.mean([m["roc_auc"] for m in fms])), 6),
                    "fold_roc_auc_sd": round(float(np.std([m["roc_auc"] for m in fms], ddof=1)), 6),
                    "oof_brier_score": round(ov["brier_score"], 6),
                    "oof_log_loss": round(ov["log_loss"], 6),
                    "oof_ece_10bin": round(ov["ece_10bin"], 6),
                    "oof_f1_optimal": round(ov["f1_optimal"], 5),
                    "precision_at_top10pct": round(ov["precision_at_top10pct"], 5),
                    "recall_at_top10pct": round(ov["recall_at_top10pct"], 5),
                    "lift_at_top10pct": round(ov["lift_at_top10pct"], 3),
                    "median_best_trees": int(np.median(it_d[model_name])) if model_name in it_d else np.nan,
                }
            )

    metrics_df = pd.DataFrame(rows)
    OUT_METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(OUT_METRICS_CSV, index=False)
    print(f"\nSaved CV metrics: {OUT_METRICS_CSV}")
    print(
        metrics_df[
            [
                "feature_set",
                "model",
                "oof_pr_auc",
                "pr_auc_lift_vs_base",
                "oof_roc_auc",
                "oof_brier_score",
                "recall_at_top10pct",
            ]
        ].to_string(index=False)
    )

    # Pick winning XGBoost variant (LogLoss vs Weighted) per feature set by OOF PR-AUC
    def _pick_xgb(fs: str) -> tuple[str, bool, int, dict]:
        sub = metrics_df[
            (metrics_df["feature_set"] == fs)
            & (metrics_df["model"].isin(["XGBoost_LogLoss", "XGBoost_Weighted_Cal"]))
        ].sort_values(["oof_pr_auc", "oof_brier_score"], ascending=[False, True])
        best_row = sub.iloc[0]
        m_name = str(best_row["model"])
        use_w = m_name == "XGBoost_Weighted_Cal"
        n_trees = max(int(best_row["median_best_trees"]), 100)
        return m_name, use_w, n_trees, best_row.to_dict()

    win_b1_name, win_b1_w, trees_b1, sum_b1 = _pick_xgb("Set_B1_Rhythm")
    win_b2_name, win_b2_w, trees_b2, sum_b2 = _pick_xgb("Set_B2_Full")
    print(f"\nSelected production XGBoost (Set B1): {win_b1_name} (n_estimators={trees_b1})")
    print(f"Selected production XGBoost (Set B2): {win_b2_name} (n_estimators={trees_b2})")

    # Threshold tradeoff table for winning Set B1 & Set B2 models
    thresh_df = build_threshold_tradeoff_table(
        y_true,
        {
            f"Set_B1_Rhythm_{win_b1_name}": oof_b1[win_b1_name],
            f"Set_B2_Full_{win_b2_name}": oof_b2[win_b2_name],
        },
    )
    thresh_df.to_csv(OUT_THRESH_CSV, index=False)
    print(f"Saved threshold tradeoff table: {OUT_THRESH_CSV}")

    # Refit final production bundles on full dataset for Task #21 SHAP
    print("Refitting final XGBoost bundles on full dataset...")
    bundle_b1 = fit_final_xgb_clf_bundle(
        df,
        task_name="RQ2_Blunder_SetB1_Rhythm",
        numeric_cols=SET_B1_NUMERIC,
        categorical_cols=CATEGORICAL_COLS,
        n_estimators=trees_b1,
        use_class_weight=win_b1_w,
        seed=cfg.random_seed,
        cv_summary=sum_b1,
    )
    bundle_b2 = fit_final_xgb_clf_bundle(
        df,
        task_name="RQ2_Blunder_SetB2_Full",
        numeric_cols=SET_B2_NUMERIC,
        categorical_cols=CATEGORICAL_COLS,
        n_estimators=trees_b2,
        use_class_weight=win_b2_w,
        seed=cfg.random_seed,
        cv_summary=sum_b2,
    )
    OUT_MODEL_B1.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle_b1, OUT_MODEL_B1, compress=3)
    joblib.dump(bundle_b2, OUT_MODEL_B2, compress=3)
    print(
        f"Saved models: {OUT_MODEL_B1.name} ({OUT_MODEL_B1.stat().st_size / 1e6:.2f} MB), "
        f"{OUT_MODEL_B2.name} ({OUT_MODEL_B2.stat().st_size / 1e6:.2f} MB)"
    )

    # Plot 3-panel PR / ROC / Calibration figure
    plot_pr_roc_calibration(y_true, oof_b1, oof_b2, win_b1_name, win_b2_name, OUT_FIG_PATH)
    print(f"Saved figure: {OUT_FIG_PATH}")


if __name__ == "__main__":
    main()
