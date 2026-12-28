"""The Phase 6 experiment plan.

1. **Baselines** (all terms, unweighted): dummy (prior) and untuned logistic
   regression, on both feature sets (the dummy ignores features, so it is fitted once).
2. **Tuning**: randomized search with chronological CV for each of the four
   models on each feature set (unweighted).
3. **Main comparison**: tuned configurations refitted on the whole training
   split and scored on validation.
4. **Class imbalance** (full feature set): each tuned model refitted with
   class weighting (``class_weight='balanced'`` / ``scale_pos_weight``) and with
   1:1 random undersampling of the training data.
5. **36-month sensitivity**: tuned configurations refitted on 36-month training
   loans only (``term_months`` dropped), both feature sets. Hyperparameters are
   reused from step 2, not re-tuned.

Only ``train`` and ``validation`` are read; :func:`risklens.modeling.data.load_split`
refuses the test split.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from risklens import config
from risklens.modeling import cv
from risklens.modeling.data import FEATURE_SET_NAMES, ModelData, load_split, prepare
from risklens.modeling.models import MODEL_NAMES
from risklens.modeling.training import FitResult, fit_and_evaluate
from risklens.modeling.tuning import TuningResult, tune_with_checkpoint
from risklens.preprocessing.pipeline import FeatureSet

log = logging.getLogger(__name__)


@dataclass
class Plan:
    models: tuple[str, ...] = MODEL_NAMES
    feature_sets: tuple[str, ...] = FEATURE_SET_NAMES
    n_iter: dict[str, int] = field(default_factory=dict)  # overrides of ModelSpec.n_iter
    imbalance: bool = True
    term36: bool = True
    best_params: dict | None = None  # {feature_set: {model: params}}: skip tuning
    sample_frac: float | None = None  # smoke runs only: random share of each split
    seed: int = config.RANDOM_SEED
    checkpoint_dir: Path | None = None  # finished searches are stored and reused from here


@dataclass
class Results:
    plan: Plan
    data_summaries: dict[str, dict]
    folds: pd.DataFrame
    tuning: list[TuningResult]
    fits: list[FitResult]
    timings: dict[str, float]
    feature_sets: dict[str, FeatureSet]

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([f.row() for f in self.fits])

    def tuning_table(self) -> pd.DataFrame:
        return pd.concat([t.results for t in self.tuning], ignore_index=True) \
            if self.tuning else pd.DataFrame()

    def best_params(self) -> dict:
        out: dict = {}
        for t in self.tuning:
            out.setdefault(t.feature_set, {})[t.model] = t.best_params
        return out

    def fit(self, config_id: str) -> FitResult:
        return next(f for f in self.fits if f.config_id == config_id)


def load_data(sample_frac: float | None = None, seed: int = config.RANDOM_SEED):
    train, val = load_split("train"), load_split("validation")
    if sample_frac:
        train = train.sample(frac=sample_frac, random_state=seed).sort_values("issue_d")
        val = val.sample(frac=sample_frac, random_state=seed)
    return train, val


def run(plan: Plan, train: pd.DataFrame | None = None,
        validation: pd.DataFrame | None = None) -> Results:
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    if train is None or validation is None:
        train, validation = load_data(plan.sample_frac, plan.seed)
    timings["load_seconds"] = time.perf_counter() - t0

    datasets: dict[tuple[str, str], ModelData] = {}
    for fs in plan.feature_sets:
        datasets[(fs, "all")] = prepare(train, validation, fs, "all")
        if plan.term36:
            datasets[(fs, "36")] = prepare(train, validation, fs, "36")
    summaries = {f"{fs}__{term}": d.summary() for (fs, term), d in datasets.items()}

    first = datasets[(plan.feature_sets[0], "all")]
    folds = cv.chronological_folds(first.issue_train)
    fold_table = cv.describe_folds(folds, first.issue_train, first.y_train)

    fits: list[FitResult] = []

    def _fit(spec, data, params=None, imbalance="none", key=None):
        r = fit_and_evaluate(spec, data, params, imbalance, key, plan.seed)
        log.info("%-40s fit %6.1fs  AUC %.4f  logloss %.4f", r.config_id, r.fit_seconds,
                 r.metrics["roc_auc"], r.metrics["log_loss"])
        fits.append(r)
        return r

    # 1. Baselines
    t = time.perf_counter()
    _fit("dummy", first)
    for fs in plan.feature_sets:
        _fit("logreg", datasets[(fs, "all")], key="logreg_baseline")
    timings["baselines_seconds"] = time.perf_counter() - t

    # 2. Tuning
    tuning: list[TuningResult] = []
    best = plan.best_params or {}
    t = time.perf_counter()
    if plan.best_params is None:
        for fs in plan.feature_sets:
            data = datasets[(fs, "all")]
            for model in plan.models:
                r, reused = tune_with_checkpoint(
                    plan.checkpoint_dir, model, data.features, data.X_train, data.y_train,
                    folds, plan.n_iter.get(model), fs, plan.seed)
                log.info("tuned %-8s on %-11s in %6.1fs  best CV AUC %.4f%s", model, fs,
                         r.elapsed_seconds, r.best_row()["cv_roc_auc"],
                         "  (from checkpoint)" if reused else "")
                tuning.append(r)
                best.setdefault(fs, {})[model] = r.best_params
    timings["tuning_seconds"] = time.perf_counter() - t

    # 3. Main comparison
    t = time.perf_counter()
    for fs in plan.feature_sets:
        for model in plan.models:
            _fit(model, datasets[(fs, "all")], best[fs][model])
    timings["main_fits_seconds"] = time.perf_counter() - t

    # 4. Class imbalance (full feature set)
    t = time.perf_counter()
    if plan.imbalance:
        fs = "full" if "full" in plan.feature_sets else plan.feature_sets[0]
        for model in plan.models:
            for strategy in ("class_weight", "undersample"):
                _fit(model, datasets[(fs, "all")], best[fs][model], strategy)
    timings["imbalance_fits_seconds"] = time.perf_counter() - t

    # 5. 36-month-only sensitivity
    t = time.perf_counter()
    if plan.term36:
        for fs in plan.feature_sets:
            for model in plan.models:
                _fit(model, datasets[(fs, "36")], best[fs][model])
    timings["term36_fits_seconds"] = time.perf_counter() - t
    timings["total_seconds"] = time.perf_counter() - t0

    feature_sets = {f"{fs}__{term}": d.features for (fs, term), d in datasets.items()}
    return Results(plan, summaries, fold_table, tuning, fits, timings, feature_sets)


def validation_predictions(results: Results, ids: np.ndarray | None = None) -> pd.DataFrame:
    """Validation-set predicted PDs of every configuration, one column each."""
    out = pd.DataFrame({f.config_id: f.p_val for f in results.fits})
    if ids is not None:
        out.insert(0, "id", ids)
    return out
