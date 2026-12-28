"""Fast bootstrap confidence intervals for the evaluation metrics.

Loans are resampled with replacement. A resample is represented by counts per
loan, and the scores are sorted only once, so one draw costs a few
milliseconds on 114k loans. The same ``seed`` and number of loans always give
the same resamples, which makes differences between two models *paired*.

The intervals describe sampling error of the loans only. They do not cover
model uncertainty (the models are fixed) or drift to later periods.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = ("roc_auc", "pr_auc", "ks", "log_loss", "brier")
N_BOOT = 500


class _Scorer:
    """Weighted ROC-AUC, average precision, KS, log loss and Brier score."""

    def __init__(self, y, p):
        y = np.asarray(y).astype("float64")
        p = np.asarray(p, dtype="float64")
        self.order = np.argsort(-p, kind="stable")
        ps = p[self.order]
        self.y = y[self.order]
        self.ends = np.flatnonzero(np.append(ps[1:] != ps[:-1], True))  # last loan of each tie
        q = np.clip(ps, 1e-15, 1 - 1e-15)
        self.ll = -(self.y * np.log(q) + (1 - self.y) * np.log1p(-q))
        self.sq = (self.y - ps) ** 2

    def __call__(self, counts: np.ndarray) -> tuple[float, ...]:
        w = counts[self.order]
        tp = np.cumsum(w * self.y)[self.ends]
        n = np.cumsum(w)[self.ends]
        fp = n - tp
        pos, neg = tp[-1], fp[-1]
        if pos == 0 or neg == 0:
            return (np.nan,) * len(METRICS)
        tpr, fpr = np.append(0, tp / pos), np.append(0, fp / neg)
        auc = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)
        precision = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
        ap = np.sum(np.diff(tpr) * precision)
        total = n[-1]
        return (auc, ap, np.max(np.abs(tpr - fpr)), np.dot(w, self.ll) / total,
                np.dot(w, self.sq) / total)


def bootstrap_draws(y, p, n_boot: int = N_BOOT, seed: int = 42) -> pd.DataFrame:
    """One row per resample with every metric in :data:`METRICS`."""
    scorer = _Scorer(y, p)
    rng = np.random.default_rng(seed)
    n = len(scorer.y)
    rows = [scorer(np.bincount(rng.integers(0, n, n), minlength=n).astype("float64"))
            for _ in range(n_boot)]
    return pd.DataFrame(rows, columns=list(METRICS))


def point_metrics(y, p) -> dict[str, float]:
    scorer = _Scorer(y, p)
    return dict(zip(METRICS, map(float, scorer(np.ones(len(scorer.y))))))


def percentile_ci(draws, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2 * 100
    low, high = np.nanpercentile(np.asarray(draws, dtype="float64"), [a, 100 - a])
    return float(low), float(high)


def metric_cis(y, p, n_boot: int = N_BOOT, seed: int = 42) -> dict[str, float]:
    """``{metric}``, ``{metric}_ci_low`` and ``{metric}_ci_high`` for every metric."""
    draws, out = bootstrap_draws(y, p, n_boot, seed), {}
    for m, v in point_metrics(y, p).items():
        out[m] = v
        out[f"{m}_ci_low"], out[f"{m}_ci_high"] = percentile_ci(draws[m])
    return out


def threshold_cis(tn: int, fp: int, fn: int, tp: int, n_boot: int = 2000,
                  seed: int = 42) -> dict[str, tuple[float, float]]:
    """CIs of the confusion-matrix metrics by resampling the four cell counts
    (identical to resampling loans at a fixed threshold)."""
    cells = np.array([tn, fp, fn, tp], dtype="float64")
    n = int(cells.sum())
    d = np.random.default_rng(seed).multinomial(n, cells / n, size=n_boot).astype("float64")
    tn_, fp_, fn_, tp_ = d.T
    with np.errstate(divide="ignore", invalid="ignore"):
        stats = {"accuracy": (tp_ + tn_) / n, "precision": tp_ / (tp_ + fp_),
                 "recall": tp_ / (tp_ + fn_), "f1": 2 * tp_ / (2 * tp_ + fp_ + fn_),
                 "specificity": tn_ / (tn_ + fp_), "false_positive_rate": fp_ / (tn_ + fp_),
                 "flagged_share": (tp_ + fp_) / n}
    return {k: percentile_ci(v) for k, v in stats.items()}
