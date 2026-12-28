"""Hyperparameter search with chronological cross-validation.

``RandomizedSearchCV`` samples ``n_iter`` configurations from each model's
search space and scores every one on the chronological folds of
:mod:`risklens.modeling.cv`. The whole pipeline (preprocessor + classifier) is
cloned and fitted per fold, so imputation medians, winsorizing quantiles,
scaling and category levels are learned from that fold's training loans only.

Selection metric: mean fold ROC-AUC (ranking quality, insensitive to the class
balance). Log loss, Brier score and PR-AUC are recorded for every
configuration too. ``refit=False``: the chosen configuration is refitted on
the whole training split afterwards.

A full search takes about an hour, so :func:`tune_with_checkpoint` stores each
finished search on disk and an interrupted run resumes after the last one.
"""

from __future__ import annotations

import hashlib
import json
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV

from risklens import config
from risklens.modeling.models import SPECS, build_pipeline
from risklens.preprocessing.pipeline import FeatureSet

SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision",
           "neg_log_loss": "neg_log_loss", "neg_brier": "neg_brier_score"}
SELECTION_METRIC = "roc_auc"


@dataclass
class TuningResult:
    model: str
    feature_set: str
    best_params: dict
    best_index: int
    results: pd.DataFrame  # one row per sampled configuration
    elapsed_seconds: float
    n_iter: int
    n_folds: int

    def best_row(self) -> pd.Series:
        return self.results.loc[self.results["candidate"] == self.best_index].iloc[0]


def _plain(v):
    if isinstance(v, np.generic):
        return v.item()
    return v


def tune(model: str, features: FeatureSet, X: pd.DataFrame, y: pd.Series, folds,
         n_iter: int | None = None, feature_set_name: str = "",
         seed: int = config.RANDOM_SEED, n_jobs: int | None = None) -> TuningResult:
    """Randomized search over ``SPECS[model].param_distributions``."""
    spec = SPECS[model]
    n_iter = n_iter or spec.n_iter
    search = RandomizedSearchCV(
        build_pipeline(model, features, seed=seed), spec.param_distributions,
        n_iter=n_iter, scoring=SCORING, refit=False, cv=folds,
        n_jobs=n_jobs or spec.search_n_jobs, random_state=seed, error_score="raise")
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Found unknown categories.*")
        search.fit(X, y)
    elapsed = time.perf_counter() - start

    cv = search.cv_results_
    rows = []
    for i, params in enumerate(cv["params"]):
        row = {"model": model, "feature_set": feature_set_name, "candidate": i, "seed": seed}
        row.update({k.replace("model__", ""): _plain(v) for k, v in params.items()})
        for key in SCORING:
            mean, std = cv[f"mean_test_{key}"][i], cv[f"std_test_{key}"][i]
            if key.startswith("neg_"):
                key, mean = key[4:], -mean
            row[f"cv_{key}"] = float(mean)
            row[f"cv_{key}_std"] = float(std)
        row["mean_fit_seconds"] = float(cv["mean_fit_time"][i])
        row["mean_score_seconds"] = float(cv["mean_score_time"][i])
        rows.append(row)
    table = pd.DataFrame(rows)
    table["rank"] = table[f"cv_{SELECTION_METRIC}"].rank(ascending=False, method="first")
    table["rank"] = table["rank"].astype(int)
    best = int(table.loc[table["rank"] == 1, "candidate"].iloc[0])
    best_params = {k: _plain(v) for k, v in cv["params"][best].items()}
    return TuningResult(model, feature_set_name, best_params, best, table, elapsed,
                        n_iter, len(folds))


def _fingerprint(model: str, features: FeatureSet, X: pd.DataFrame, y: pd.Series, folds,
                 n_iter: int, seed: int) -> str:
    """Hash of everything that determines a search's result."""
    h = hashlib.sha256()
    h.update(json.dumps([model, asdict(features), n_iter, seed, len(X)]).encode())
    # frozen SciPy distributions have no useful repr, so describe them by their arguments
    h.update(json.dumps({k: v if isinstance(v, list) else [v.dist.name, list(v.args)]
                         for k, v in SPECS[model].param_distributions.items()}).encode())
    h.update(pd.util.hash_pandas_object(X[features.all], index=False).to_numpy().tobytes())
    h.update(np.asarray(y).astype("int64").tobytes())
    for tr, va in folds:
        h.update(np.asarray(tr).astype("int64").tobytes())
        h.update(np.asarray(va).astype("int64").tobytes())
    return h.hexdigest()


def tune_with_checkpoint(directory: Path | None, model: str, features: FeatureSet,
                         X: pd.DataFrame, y: pd.Series, folds, n_iter: int | None = None,
                         feature_set_name: str = "",
                         seed: int = config.RANDOM_SEED) -> tuple[TuningResult, bool]:
    """:func:`tune`, reusing a stored result for identical inputs.

    Returns the result and whether it came from the checkpoint.
    """
    n_iter = n_iter or SPECS[model].n_iter
    if directory is None:
        return tune(model, features, X, y, folds, n_iter, feature_set_name, seed), False
    path = Path(directory) / f"{model}__{feature_set_name}.joblib"
    key = _fingerprint(model, features, X, y, folds, n_iter, seed)
    if path.exists():
        saved = joblib.load(path)
        if saved["fingerprint"] == key:
            return saved["result"], True
    result = tune(model, features, X, y, folds, n_iter, feature_set_name, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    joblib.dump({"fingerprint": key, "result": result}, tmp)
    tmp.replace(path)  # atomic: an interruption never leaves a half-written checkpoint
    return result, False
