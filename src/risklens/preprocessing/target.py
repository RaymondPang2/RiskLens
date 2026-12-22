"""Target variable and modelling-population definition.

Target: ``default = 1`` if the loan ended Charged Off (or is in ``Default``,
121+ days past due), ``default = 0`` if it was Fully Paid.

Population rules, applied in this order (see docs/preprocessing.md):

1. **Credit policy.** Loans labelled "Does not meet the credit policy" were
   issued under an older policy (2007-2010) and are excluded: the model
   scores applications under the current policy.
2. **Maturity.** ``loan_status`` is a snapshot. A recent loan still shows
   ``Current`` even if it will default, and the recent loans that *are*
   resolved are biased (early payoffs and early defaults). We keep only
   cohorts whose full contractual term plus a buffer has elapsed by the
   snapshot, so every kept loan had its whole life to resolve.
3. **Resolution.** Within matured cohorts, loans still unresolved
   (``Current``, ``In Grace Period``, ``Late``) are excluded and counted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TARGET = "default"

DEFAULT_STATUSES = frozenset({"Charged Off", "Default"})
NON_DEFAULT_STATUSES = frozenset({"Fully Paid"})
UNRESOLVED_STATUSES = frozenset({"Current", "In Grace Period", "Late (16-30 days)",
                                 "Late (31-120 days)"})
POLICY_EXCLUDED_STATUSES = frozenset({
    "Does not meet the credit policy. Status:Fully Paid",
    "Does not meet the credit policy. Status:Charged Off",
})
KNOWN_STATUSES = (DEFAULT_STATUSES | NON_DEFAULT_STATUSES | UNRESOLVED_STATUSES
                  | POLICY_EXCLUDED_STATUSES)

#: Months after contractual maturity before a loan counts as fully observed.
#: LendingClub charges off at ~150 days past due, so a loan that stops paying
#: near maturity needs about 5-6 more months to reach a terminal status.
DEFAULT_MATURITY_BUFFER_MONTHS = 6


def map_target(status: pd.Series) -> pd.Series:
    """Binary target from ``loan_status``: 1 default, 0 fully paid, <NA> otherwise.

    Raises on any status not in the documented list, so a new status in a
    future data release cannot be silently mislabelled.
    """
    unknown = set(status.dropna().unique()) - KNOWN_STATUSES
    if unknown or status.isna().any():
        raise ValueError(f"unknown or missing loan_status values: {sorted(unknown)}")
    out = pd.Series(pd.NA, index=status.index, dtype="Int8")
    out[status.isin(DEFAULT_STATUSES)] = 1
    out[status.isin(NON_DEFAULT_STATUSES)] = 0
    return out


def months_between(start: pd.Series, end: pd.Timestamp | pd.Series) -> pd.Series:
    """Whole calendar months from ``start`` to ``end`` (both month dates)."""
    start = pd.to_datetime(start)
    if isinstance(end, pd.Series):
        end = pd.to_datetime(end)
        return (end.dt.year - start.dt.year) * 12 + (end.dt.month - start.dt.month)
    end = pd.Timestamp(end)
    return (end.year - start.dt.year) * 12 + (end.month - start.dt.month)


def is_matured(issue_d: pd.Series, term_months: pd.Series, snapshot: pd.Timestamp,
               buffer_months: int = DEFAULT_MATURITY_BUFFER_MONTHS) -> pd.Series:
    """True when term + buffer months have elapsed between issue and snapshot."""
    return months_between(issue_d, snapshot) >= term_months + buffer_months


def parse_term(term: pd.Series) -> pd.Series:
    """``" 36 months"`` -> 36. Anything else -> NaN."""
    return pd.to_numeric(term.astype("string").str.extract(r"^\s*(\d+)\s*months?\s*$")[0],
                         errors="coerce")


@dataclass
class FunnelStep:
    step: str
    rows_before: int
    rows_after: int
    detail: str = ""

    @property
    def removed(self) -> int:
        return self.rows_before - self.rows_after


def select_population(df: pd.DataFrame, snapshot: pd.Timestamp,
                      buffer_months: int = DEFAULT_MATURITY_BUFFER_MONTHS,
                      ) -> tuple[pd.DataFrame, list[FunnelStep]]:
    """Apply the population rules and attach the target column.

    Needs ``loan_status``, ``issue_d`` and ``term``. Works on chunks: the
    funnel counts of successive chunks can be summed.
    """
    steps: list[FunnelStep] = []
    target = map_target(df["loan_status"])  # validates statuses up front

    n0 = len(df)
    keep = ~df["loan_status"].isin(POLICY_EXCLUDED_STATUSES)
    steps.append(FunnelStep("Exclude 'does not meet the credit policy' loans", n0,
                            int(keep.sum())))

    term = parse_term(df["term"])
    matured = is_matured(df["issue_d"], term, snapshot, buffer_months).fillna(False)
    n1 = int(keep.sum())
    keep &= matured.to_numpy()
    steps.append(FunnelStep(f"Keep matured cohorts (term + {buffer_months} months elapsed by "
                            f"{snapshot:%Y-%m})", n1, int(keep.sum())))

    n2 = int(keep.sum())
    unresolved = df["loan_status"].isin(UNRESOLVED_STATUSES)
    detail = ", ".join(f"{s}: {n}" for s, n in
                       df.loc[keep & unresolved, "loan_status"].value_counts().items())
    keep &= ~unresolved
    steps.append(FunnelStep("Exclude loans still unresolved after maturity", n2,
                            int(keep.sum()), detail))

    out = df.loc[keep].copy()
    out[TARGET] = target[keep].astype(np.int8)
    return out, steps


def merge_funnels(funnels: list[list[FunnelStep]]) -> list[FunnelStep]:
    """Sum per-chunk funnels step by step (details are concatenated counts)."""
    if not funnels:
        return []
    merged = []
    for i, first in enumerate(funnels[0]):
        detail_counts: dict[str, int] = {}
        for f in funnels:
            for part in filter(None, f[i].detail.split(", ")):
                k, v = part.rsplit(": ", 1)
                detail_counts[k] = detail_counts.get(k, 0) + int(v)
        merged.append(FunnelStep(
            first.step,
            sum(f[i].rows_before for f in funnels),
            sum(f[i].rows_after for f in funnels),
            ", ".join(f"{k}: {v}" for k, v in sorted(detail_counts.items())),
        ))
    return merged
