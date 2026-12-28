"""Model data: guarded split loading and the two feature sets.

Phase 6 reads only the Phase 3 **train** and **validation** splits. The test
split is reserved for the final evaluation in Phase 7, and :func:`load_split`
refuses it.

Feature sets
------------
``full``
    All 76 origination-time model inputs chosen in Phase 3
    (``models/feature_set.json``), including LendingClub's sub-grade and
    interest rate.
``independent``
    The full set without LendingClub's own risk assessment. ``int_rate`` and
    ``sub_grade_num`` are LendingClub's pricing and rating. ``installment`` is
    the amortized payment for ``loan_amnt`` at ``int_rate`` over the term, so
    together with the amount and term it recovers the interest rate exactly.
    Every engineered feature built (directly or indirectly) from any of these
    is dropped too; :func:`lendingclub_derived` finds them from the engineered
    feature specs rather than from a hand-kept list.

``grade`` and ``sub_grade`` are kept in the parquet files only as analysis
metadata, and ``addr_state``/``zip_code`` are never model inputs (fair-lending
proxy risk); :func:`check_feature_set` enforces both.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from risklens import config
from risklens.features.engineering import ENGINEERED_FEATURES
from risklens.features.registry import excluded_columns
from risklens.preprocessing.pipeline import FeatureSet
from risklens.preprocessing.target import TARGET

ALLOWED_SPLITS = ("train", "validation")
SPLIT_WINDOWS = {
    "train": (pd.Timestamp("2007-06-01"), pd.Timestamp("2014-12-01")),
    "validation": (pd.Timestamp("2015-01-01"), pd.Timestamp("2015-04-01")),
}
META_COLUMNS = ("id", "issue_d", TARGET, "grade", "term_months")

#: LendingClub's own risk rating and price.
LENDINGCLUB_RISK_FEATURES = ("int_rate", "sub_grade_num")
#: Source columns that are deterministic functions of LendingClub's price.
LENDINGCLUB_PRICED_COLUMNS = ("installment",)
#: Never model inputs in any feature set.
NEVER_FEATURES = ("grade", "sub_grade", "addr_state", "zip_code", "id", "issue_d", TARGET)

FEATURE_SET_NAMES = ("full", "independent")
TERM_CONFIGS = ("all", "36")


def load_split(name: str, data_dir: Path | None = None,
               columns: list[str] | None = None) -> pd.DataFrame:
    """Read a Phase 3 split for modelling: ``train`` or ``validation`` only.

    Raises for the test split (reserved for Phase 7), for loans outside the
    split's issue window, and for loans without a final outcome.
    """
    if name not in ALLOWED_SPLITS:
        raise PermissionError(
            f"Phase 6 may read only {ALLOWED_SPLITS}; '{name}' is held out until Phase 7")
    path = Path(data_dir or config.PROCESSED_DATA_DIR) / f"{name}.parquet"
    df = pd.read_parquet(path, columns=columns)
    if "issue_d" in df:
        first, last = SPLIT_WINDOWS[name]
        if df["issue_d"].min() < first or df["issue_d"].max() > last:
            raise ValueError(f"{name} split contains loans outside {first:%Y-%m} to {last:%Y-%m}")
    if TARGET in df and df[TARGET].isna().any():
        raise ValueError(f"{name} split contains loans without a final outcome")
    return df


def lendingclub_derived(features: list[str]) -> list[str]:
    """Features that are, or are built from, LendingClub's rating or price."""
    tainted = set(LENDINGCLUB_RISK_FEATURES) | set(LENDINGCLUB_PRICED_COLUMNS)
    changed = True
    while changed:  # follow chains such as installment -> installment_to_income -> dti_incl_loan
        changed = False
        for spec in ENGINEERED_FEATURES:
            if spec.name not in tainted and tainted & set(spec.inputs):
                tainted.add(spec.name)
                changed = True
    return [f for f in features if f in tainted]


def _without(fs: FeatureSet, drop: set[str]) -> FeatureSet:
    return FeatureSet(numeric=[c for c in fs.numeric if c not in drop],
                      log_numeric=[c for c in fs.log_numeric if c not in drop],
                      binary=[c for c in fs.binary if c not in drop],
                      categorical=[c for c in fs.categorical if c not in drop])


def phase3_feature_set(path: Path | None = None) -> FeatureSet:
    return FeatureSet.from_json(Path(path or config.MODEL_DIR / "feature_set.json"))


def make_feature_set(name: str, term: str = "all", base: FeatureSet | None = None) -> FeatureSet:
    """Feature set ``full`` or ``independent``; ``term='36'`` also drops
    ``term_months``, which is constant when only 36-month loans are used."""
    if name not in FEATURE_SET_NAMES:
        raise ValueError(f"unknown feature set {name!r}")
    if term not in TERM_CONFIGS:
        raise ValueError(f"unknown term configuration {term!r}")
    fs = base if base is not None else phase3_feature_set()
    drop: set[str] = set()
    if name == "independent":
        drop |= set(lendingclub_derived(fs.all))
    if term == "36":
        drop.add("term_months")
    out = _without(fs, drop)
    check_feature_set(out)
    return out


def check_feature_set(fs: FeatureSet) -> None:
    """Raise if a feature set contains a leakage, identifier, target or proxy column."""
    feats = fs.all
    if len(feats) != len(set(feats)):
        raise ValueError("duplicate features")
    bad = set(feats) & (set(excluded_columns()) | set(NEVER_FEATURES))
    if bad:
        raise ValueError(f"not allowed as model inputs: {sorted(bad)}")


def check_feature_consistency(train: pd.DataFrame, other: pd.DataFrame,
                              fs: FeatureSet) -> dict:
    """Confirm both frames carry every feature with the same dtype; report
    categories seen only outside training (they go to the 'infrequent' column)."""
    missing = {name: [c for c in fs.all if c not in df]
               for name, df in (("train", train), ("other", other))}
    if any(missing.values()):
        raise ValueError(f"missing features: {missing}")
    dtype_mismatch = [c for c in fs.all if train[c].dtype != other[c].dtype]
    if dtype_mismatch:
        raise ValueError(f"dtype differs between splits: {dtype_mismatch}")
    unseen = {c: sorted(set(other[c].dropna()) - set(train[c].dropna()))
              for c in fs.categorical}
    return {"features": len(fs.all), "dtype_mismatch": dtype_mismatch,
            "unseen_categories": {c: v for c, v in unseen.items() if v}}


@dataclass
class ModelData:
    """Features, target and issue dates for one training configuration."""

    feature_set_name: str
    term: str
    features: FeatureSet
    X_train: pd.DataFrame
    y_train: pd.Series
    issue_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series

    def summary(self) -> dict:
        return {
            "feature_set": self.feature_set_name, "term": self.term,
            "n_features": len(self.features.all),
            "train_loans": len(self.y_train),
            "train_defaults": int(self.y_train.sum()),
            "train_default_rate": float(self.y_train.mean()),
            "train_first_issue": f"{self.issue_train.min():%Y-%m}",
            "train_last_issue": f"{self.issue_train.max():%Y-%m}",
            "validation_loans": len(self.y_val),
            "validation_defaults": int(self.y_val.sum()),
            "validation_default_rate": float(self.y_val.mean()),
        }


def prepare(train: pd.DataFrame, validation: pd.DataFrame, feature_set: str = "full",
            term: str = "all", base: FeatureSet | None = None) -> ModelData:
    """Select a configuration's features; ``term='36'`` keeps 36-month training loans."""
    fs = make_feature_set(feature_set, term, base)
    if term == "36":
        train = train[train["term_months"] == 36]
    check_feature_consistency(train, validation, fs)
    return ModelData(feature_set, term, fs,
                     train[fs.all].reset_index(drop=True),
                     train[TARGET].astype(int).reset_index(drop=True),
                     train["issue_d"].reset_index(drop=True),
                     validation[fs.all].reset_index(drop=True),
                     validation[TARGET].astype(int).reset_index(drop=True))
