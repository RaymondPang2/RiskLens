"""Chronological (out-of-time) train / validation / test split by origination month."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from risklens.preprocessing.target import TARGET, months_between


@dataclass(frozen=True)
class SplitSpec:
    """Inclusive last origination month of the train and validation splits.

    Loans issued after ``validation_end`` form the test split.
    """

    train_end: str = "2014-12"
    validation_end: str = "2015-04"

    def bounds(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        t, v = pd.Timestamp(f"{self.train_end}-01"), pd.Timestamp(f"{self.validation_end}-01")
        if not t < v:
            raise ValueError("train_end must be before validation_end")
        return t, v


SPLITS = ("train", "validation", "test")


def assign_split(issue_d: pd.Series, spec: SplitSpec = SplitSpec()) -> pd.Series:
    """Split label for each loan from its origination month."""
    t, v = spec.bounds()
    d = pd.to_datetime(issue_d)
    label = pd.Series("test", index=issue_d.index, dtype=object)
    label[d <= v] = "validation"
    label[d <= t] = "train"
    return label


def chronological_split(df: pd.DataFrame, spec: SplitSpec = SplitSpec(),
                        date_col: str = "issue_d") -> dict[str, pd.DataFrame]:
    """Partition rows into non-overlapping, time-ordered splits."""
    label = assign_split(df[date_col], spec)
    out = {name: df.loc[label == name] for name in SPLITS}
    for name, part in out.items():
        if part.empty:
            raise ValueError(f"{name} split is empty; check SplitSpec against the data")
    return out


def split_summary(splits: dict[str, pd.DataFrame], snapshot: pd.Timestamp,
                  date_col: str = "issue_d") -> pd.DataFrame:
    """Size, date range, default rate and observation window of each split."""
    total = sum(len(p) for p in splits.values())
    rows = []
    for name, part in splits.items():
        mob = months_between(part[date_col], snapshot)
        rows.append({
            "split": name,
            "loans": len(part),
            "share": len(part) / total,
            "first_issue": part[date_col].min().strftime("%Y-%m"),
            "last_issue": part[date_col].max().strftime("%Y-%m"),
            "defaults": int(part[TARGET].sum()),
            "default_rate": float(part[TARGET].mean()),
            "share_60_month": float((part["term_months"] == 60).mean()),
            "min_months_observed": int(mob.min()),
            "min_months_after_maturity": int((mob - part["term_months"]).min()),
        })
    return pd.DataFrame(rows)
