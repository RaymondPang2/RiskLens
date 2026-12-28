"""Chronological (expanding-window) cross-validation folds by issue month.

Each fold validates on a block of issue months and trains on every loan issued
**before** the block starts, mirroring the Phase 3 design (train up to
2014-12, validate on the next four months). Random K-fold would let a model
learn from loans issued after the ones it is scored on.

The default blocks are the three four-month blocks of 2014, the latest
training year. They hold only 36-month loans (no 60-month loan issued after
2013-09 has matured), as do the validation and test splits.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CV_BLOCKS: tuple[tuple[str, str], ...] = (
    ("2014-01", "2014-04"),
    ("2014-05", "2014-08"),
    ("2014-09", "2014-12"),
)


def chronological_folds(issue_d: pd.Series,
                        blocks: tuple[tuple[str, str], ...] = CV_BLOCKS,
                        min_train: int = 1) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train_idx, validation_idx) positional index pairs, one per block.

    ``blocks`` are inclusive (first_month, last_month) pairs in ascending order.
    """
    months = pd.to_datetime(issue_d).dt.to_period("M").to_numpy()
    folds = []
    previous_end = None
    for first, last in blocks:
        start, end = pd.Period(first, "M"), pd.Period(last, "M")
        if end < start or (previous_end is not None and start <= previous_end):
            raise ValueError("blocks must be ordered and non-overlapping")
        previous_end = end
        val = np.flatnonzero((months >= start) & (months <= end))
        train = np.flatnonzero(months < start)
        if len(val) == 0 or len(train) < min_train:
            raise ValueError(f"block {first}..{last} has no validation or too little training data")
        folds.append((train, val))
    return folds


def describe_folds(folds, issue_d: pd.Series, y: pd.Series) -> pd.DataFrame:
    """Sizes, issue windows and default rates of each fold."""
    issue = pd.to_datetime(issue_d).reset_index(drop=True)
    y = pd.Series(np.asarray(y)).reset_index(drop=True)
    rows = []
    for k, (tr, va) in enumerate(folds, start=1):
        rows.append({
            "fold": k,
            "train_first": f"{issue.iloc[tr].min():%Y-%m}",
            "train_last": f"{issue.iloc[tr].max():%Y-%m}",
            "train_loans": len(tr), "train_default_rate": float(y.iloc[tr].mean()),
            "validation_first": f"{issue.iloc[va].min():%Y-%m}",
            "validation_last": f"{issue.iloc[va].max():%Y-%m}",
            "validation_loans": len(va), "validation_default_rate": float(y.iloc[va].mean()),
        })
    return pd.DataFrame(rows)
