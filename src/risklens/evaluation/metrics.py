"""Classification metrics for probability-of-default models.

Discrimination (ROC-AUC, PR-AUC) and probability quality (log loss, Brier
score, calibration-in-the-large) do not depend on a threshold. Accuracy,
precision, recall, F1 and the confusion matrix do, so they are always reported
together with the threshold that produced them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

#: Threshold-free metrics; higher is better unless listed in LOWER_IS_BETTER.
PROBABILITY_METRICS = ("roc_auc", "pr_auc", "log_loss", "brier")
LOWER_IS_BETTER = frozenset({"log_loss", "brier"})


def probability_metrics(y_true, p) -> dict[str, float]:
    """ROC-AUC, PR-AUC (average precision), log loss, Brier score and the
    gap between mean predicted probability and observed default rate."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype="float64")
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "mean_predicted": float(p.mean()),
        "observed_rate": float(y.mean()),
        "calibration_gap": float(p.mean() - y.mean()),
    }


def threshold_metrics(y_true, p, threshold: float) -> dict[str, float]:
    """Accuracy, precision, recall, F1, flagged share and confusion counts at
    ``p >= threshold`` (1 = predicted default)."""
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(p, dtype="float64") >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "flagged_share": float(pred.mean()),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def rank_threshold(p_train, share: float) -> float:
    """Score cut-off that flags the riskiest ``share`` of the *training* scores.

    Rank based, so it is comparable across models whose probability scales
    differ (for example weighted versus unweighted), and it uses training
    predictions only, so the validation data play no part in choosing it.
    """
    if not 0 < share < 1:
        raise ValueError("share must be in (0, 1)")
    return float(np.quantile(np.asarray(p_train, dtype="float64"), 1 - share))


def paired_bootstrap_diff(y_true, p_a, p_b, metric: str = "roc_auc", n_boot: int = 500,
                          seed: int = 42) -> dict[str, float]:
    """Difference metric(a) - metric(b) on the same loans, with a percentile
    95% CI from a paired bootstrap (both models scored on each resample)."""
    funcs = {"roc_auc": roc_auc_score, "pr_auc": average_precision_score,
             "brier": brier_score_loss}
    f = funcs[metric]
    y = np.asarray(y_true).astype(int)
    a = np.asarray(p_a, dtype="float64")
    b = np.asarray(p_b, dtype="float64")
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = f(y[idx], a[idx]) - f(y[idx], b[idx])
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"metric": metric, "diff": float(f(y, a) - f(y, b)), "ci_low": float(low),
            "ci_high": float(high), "n_boot": n_boot,
            "share_positive": float((diffs > 0).mean())}


def calibration_table(y_true, p, n_bins: int = 10) -> pd.DataFrame:
    """Mean predicted versus observed default rate in equal-count score bins."""
    df = pd.DataFrame({"y": np.asarray(y_true).astype(int), "p": np.asarray(p, dtype="float64")})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    return (df.groupby("bin").agg(loans=("y", "size"), mean_predicted=("p", "mean"),
                                  observed_rate=("y", "mean")).reset_index())


def ks_statistic(y_true, p) -> float:
    """Kolmogorov-Smirnov statistic: the largest gap between the cumulative
    score distributions of defaulted and repaid loans (max of TPR - FPR)."""
    y = np.asarray(y_true).astype(int)
    fpr, tpr, _ = roc_curve(y, np.asarray(p, dtype="float64"), drop_intermediate=False)
    return float(np.max(np.abs(tpr - fpr)))


def confusion_rates(tn: int, fp: int, fn: int, tp: int) -> dict[str, float]:
    """Sensitivity (recall), specificity, false-positive and false-negative rates."""
    pos, neg = tp + fn, tn + fp
    return {"sensitivity": tp / pos if pos else np.nan,
            "specificity": tn / neg if neg else np.nan,
            "false_positive_rate": fp / neg if neg else np.nan,
            "false_negative_rate": fn / pos if pos else np.nan}


def full_metrics(y_true, p, threshold: float) -> dict[str, float]:
    """Every Phase 7 metric at one frozen threshold."""
    t = threshold_metrics(y_true, p, threshold)
    return {**probability_metrics(y_true, p), "ks": ks_statistic(y_true, p), **t,
            **confusion_rates(t["tn"], t["fp"], t["fn"], t["tp"])}
