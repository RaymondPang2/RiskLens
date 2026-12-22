"""Reusable scikit-learn preprocessing components.

* :class:`OriginationFeatureBuilder` - stateless: raw application columns ->
  standardized + engineered features (wraps ``standardize`` and
  ``engineer_features``). Lets the scoring app accept raw-format inputs.
* :class:`Winsorizer` - clips each column to quantiles learned in ``fit``.
* :func:`build_preprocessor` - the ``ColumnTransformer``: log transform for
  heavy-tailed amounts, winsorizing, median imputation with missing-value
  indicators, scaling, and one-hot encoding.

Everything learned (quantiles, medians, means/variances, category levels)
is learned in ``fit``, which the build script calls on the training split only.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from risklens.features.engineering import engineer_features
from risklens.preprocessing.cleaning import standardize


@dataclass
class FeatureSet:
    """Model input columns by preprocessing treatment."""

    numeric: list[str] = field(default_factory=list)
    log_numeric: list[str] = field(default_factory=list)
    binary: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)

    @property
    def all(self) -> list[str]:
        return self.numeric + self.log_numeric + self.binary + self.categorical

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> FeatureSet:
        return cls(**json.loads(path.read_text(encoding="utf-8")))


class OriginationFeatureBuilder(TransformerMixin, BaseEstimator):
    """Raw application columns -> standardized and engineered features.

    Stateless: ``fit`` learns nothing, so it is safe anywhere in a pipeline.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return engineer_features(standardize(X))


class Winsorizer(TransformerMixin, BaseEstimator):
    """Clip each column to its [lower, upper] quantiles, learned in ``fit``.

    Missing values are ignored when learning and passed through unchanged.
    """

    def __init__(self, lower: float = 0.005, upper: float = 0.995):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        arr = np.asarray(X, dtype="float64")
        self.n_features_in_ = arr.shape[1]
        with np.errstate(all="ignore"):
            self.lower_ = np.nanquantile(arr, self.lower, axis=0)
            self.upper_ = np.nanquantile(arr, self.upper, axis=0)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype="float64")
        return np.clip(arr, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return getattr(self, "feature_names_in_",
                       np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object))


def _log1p_nonneg(x):
    return np.log1p(np.clip(np.asarray(x, dtype="float64"), 0, None))


def _numeric_steps(scale: bool, log: bool) -> list:
    steps = []
    if log:
        steps.append(("log1p", FunctionTransformer(_log1p_nonneg,
                                                   feature_names_out="one-to-one")))
    steps += [("winsorize", Winsorizer()),
              ("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps


def build_preprocessor(features: FeatureSet, scale: bool = True,
                       min_category_frequency: float = 0.001) -> ColumnTransformer:
    """Unfitted ColumnTransformer for a FeatureSet.

    ``scale=False`` skips standardization (tree models do not need it).
    Categories rarer than ``min_category_frequency`` in training, and categories
    never seen in training, are grouped into an "infrequent" column.
    """
    transformers = []
    if features.numeric:
        transformers.append(("num", Pipeline(_numeric_steps(scale, log=False)),
                             features.numeric))
    if features.log_numeric:
        transformers.append(("log", Pipeline(_numeric_steps(scale, log=True)),
                             features.log_numeric))
    if features.binary:
        transformers.append(("bin", SimpleImputer(strategy="most_frequent"), features.binary))
    if features.categorical:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=min_category_frequency,
                                     sparse_output=False)),
        ]), features.categorical))
    ct = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)
    return ct.set_output(transform="pandas")


def build_scoring_pipeline(fitted_preprocessor: ColumnTransformer) -> Pipeline:
    """Raw application columns -> model matrix, reusing a fitted preprocessor."""
    return Pipeline([("features", OriginationFeatureBuilder()),
                     ("preprocess", fitted_preprocessor)])
