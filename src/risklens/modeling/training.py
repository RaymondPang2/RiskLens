"""Fit a configuration on the training split and evaluate it on validation.

Threshold-dependent metrics are reported at two cut-offs, neither chosen with
validation data:

* the **rank threshold** (primary): the score above which the riskiest
  ``train default rate`` share of *training* loans fall (about 14.4%). It is
  rank based, so weighted and unweighted models are compared on the same
  footing.
* **0.5**, the default ``predict`` cut-off, to show why accuracy at 0.5 is
  misleading under class imbalance.

Business-cost thresholds are a Phase 7 topic.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np
from sklearn.pipeline import Pipeline

from risklens import config
from risklens.evaluation.metrics import probability_metrics, rank_threshold, threshold_metrics
from risklens.modeling.data import ModelData
from risklens.modeling.models import SPECS, build_pipeline

DEFAULT_THRESHOLD = 0.5


def config_id(model: str, feature_set: str, term: str = "all", imbalance: str = "none") -> str:
    return f"{model}__{feature_set}__{term}__{imbalance}"


@dataclass
class FitResult:
    config_id: str
    model: str  # key in the comparison tables (logreg_baseline, logreg, ...)
    spec: str  # key in SPECS
    feature_set: str
    term: str
    imbalance: str
    params: dict
    pipeline: Pipeline
    fit_seconds: float
    predict_seconds: float
    data_summary: dict
    p_val: np.ndarray
    metrics: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return "Logistic regression (baseline)" if self.model == "logreg_baseline" \
            else SPECS[self.spec].label

    def row(self) -> dict:
        return {"config_id": self.config_id, "model": self.model, "label": self.label,
                "feature_set": self.feature_set, "term": self.term,
                "imbalance": self.imbalance, "n_features": self.data_summary["n_features"],
                "train_loans": self.data_summary["train_loans"],
                "fit_seconds": self.fit_seconds, "predict_seconds": self.predict_seconds,
                **self.metrics}


def evaluate(y_val, p_val, p_train, train_default_rate: float) -> dict:
    m = probability_metrics(y_val, p_val)
    m.update(threshold_metrics(y_val, p_val, rank_threshold(p_train, train_default_rate)))
    at_half = threshold_metrics(y_val, p_val, DEFAULT_THRESHOLD)
    m.update({f"{k}_at_0_5": v for k, v in at_half.items()
              if k in ("accuracy", "precision", "recall", "f1", "flagged_share")})
    return m


def predict_pd(pipe, X) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Found unknown categories.*")
        return pipe.predict_proba(X)[:, 1]


def fit_and_evaluate(spec: str, data: ModelData, params: dict | None = None,
                     imbalance: str = "none", model_key: str | None = None,
                     seed: int = config.RANDOM_SEED) -> FitResult:
    """Fit ``SPECS[spec]`` with ``params`` on ``data.X_train`` and score validation."""
    model_key = model_key or spec
    pipe = build_pipeline(spec, data.features, params, imbalance, y=data.y_train, seed=seed)
    start = time.perf_counter()
    pipe.fit(data.X_train, data.y_train)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    p_val = predict_pd(pipe, data.X_val)
    predict_seconds = time.perf_counter() - start
    p_train = predict_pd(pipe, data.X_train)
    summary = data.summary()
    metrics = evaluate(data.y_val, p_val, p_train, summary["train_default_rate"])
    return FitResult(config_id(model_key, data.feature_set_name, data.term, imbalance),
                     model_key, spec, data.feature_set_name, data.term, imbalance,
                     dict(params or {}), pipe, fit_seconds, predict_seconds, summary,
                     p_val, metrics)
