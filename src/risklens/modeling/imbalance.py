"""Class-imbalance strategies (about 14.4% defaults in training).

* ``none`` - plain maximum likelihood; predicted probabilities estimate the
  observed default rate.
* ``class_weight`` - defaults weighted by n_negative / n_positive so both
  classes carry equal total weight: ``class_weight='balanced'`` for the
  scikit-learn models, ``scale_pos_weight`` for XGBoost.
* ``undersample`` - :class:`UnderSampledClassifier` drops a random share of
  non-defaults **inside fit**. Only the data passed to ``fit`` is resampled, so
  inside cross-validation each training fold is resampled on its own, and
  validation or test data are never resampled.

Weighting and undersampling change the effective base rate the model sees, so
their probabilities are inflated (they no longer estimate the default rate).
The ranking of loans, and therefore ROC-AUC, can still be compared.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted

STRATEGIES = ("none", "class_weight", "undersample")


def scale_pos_weight(y) -> float:
    """XGBoost's balancing weight: n_negative / n_positive."""
    y = np.asarray(y).astype(int)
    pos = int(y.sum())
    if pos == 0 or pos == len(y):
        raise ValueError("both classes are needed")
    return (len(y) - pos) / pos


def undersample_indices(y, ratio: float = 1.0, seed: int = 42) -> np.ndarray:
    """Positions keeping every positive and ``ratio`` x n_positive random negatives."""
    y = np.asarray(y).astype(int)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n_keep = min(len(neg), round(ratio * len(pos)))
    rng = np.random.default_rng(seed)
    keep = rng.choice(neg, size=n_keep, replace=False)
    return np.sort(np.concatenate([pos, keep]))


class UnderSampledClassifier(ClassifierMixin, BaseEstimator):
    """Fit ``estimator`` on all defaults plus a random subset of non-defaults.

    ``ratio`` is non-defaults kept per default (1.0 gives a 50/50 sample).
    Prediction uses the fitted estimator unchanged on every row.
    """

    def __init__(self, estimator=None, ratio: float = 1.0, random_state: int = 42):
        self.estimator = estimator
        self.ratio = ratio
        self.random_state = random_state

    def fit(self, X, y):
        idx = undersample_indices(y, self.ratio, self.random_state)
        Xs = X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]
        ys = y.iloc[idx] if hasattr(y, "iloc") else np.asarray(y)[idx]
        self.estimator_ = clone(self.estimator).fit(Xs, ys)
        self.classes_ = self.estimator_.classes_
        self.n_resampled_ = len(idx)
        self.resampled_positive_share_ = float(np.asarray(ys).mean())
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(X)
