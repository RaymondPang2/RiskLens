"""Data-driven screening of candidate features, on the training split only."""

from __future__ import annotations

import pandas as pd

from risklens.features.engineering import ENGINEERED_FEATURES
from risklens.features.registry import (
    CATEGORICAL_COLUMNS,
    CONVERSIONS,
    LOG_COLUMNS,
    candidate_columns,
)
from risklens.preprocessing.pipeline import FeatureSet

MAX_MISSING_SHARE = 0.50


def candidate_features() -> list[str]:
    """All model-input candidates: registry candidates, converted columns, engineered."""
    converted = list(dict.fromkeys(v for v in CONVERSIONS.values()
                                   if v != "credit_history_months"))
    return candidate_columns() + converted + [f.name for f in ENGINEERED_FEATURES]


def screen_features(train: pd.DataFrame, candidates: list[str],
                    max_missing: float = MAX_MISSING_SHARE) -> tuple[list[str], dict[str, str]]:
    """Keep candidates that are mostly populated and vary in the training split.

    Returns (kept, dropped) where dropped maps column -> reason.
    """
    kept, dropped = [], {}
    for col in candidates:
        if col not in train:
            dropped[col] = "not present in extracted data"
            continue
        miss = float(train[col].isna().mean())
        if miss > max_missing:
            dropped[col] = f"{miss:.1%} missing in training split (> {max_missing:.0%})"
            continue
        if train[col].nunique(dropna=True) <= 1:
            dropped[col] = "constant in training split"
            continue
        kept.append(col)
    return kept, dropped


def to_feature_set(columns: list[str]) -> FeatureSet:
    """Assign each kept column to its preprocessing treatment."""
    kinds = {f.name: f.kind for f in ENGINEERED_FEATURES}
    fs = FeatureSet()
    for col in columns:
        kind = kinds.get(col)
        if kind == "categorical" or col in CATEGORICAL_COLUMNS:
            fs.categorical.append(col)
        elif kind == "binary":
            fs.binary.append(col)
        elif col in LOG_COLUMNS:
            fs.log_numeric.append(col)
        else:
            fs.numeric.append(col)
    return fs
