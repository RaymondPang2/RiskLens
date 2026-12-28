"""Performance, default rates and calibration by borrower segment, and drift.

Segments are fixed business bands (:mod:`risklens.analytics.bands`), not
chosen from results. Discrimination within a segment is usually lower than
overall, because the segment variable's own signal is held constant
(range restriction). Segments with fewer than ``MIN_DEFAULTS`` defaults get no
ranking or slope metrics. Differences between segments are associations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from risklens.analytics.bands import INCOME_BANDS, LOAN_AMOUNT_BANDS, assign_band, band_labels
from risklens.analytics.metrics import wilson_interval
from risklens.evaluation.bootstrap import metric_cis
from risklens.evaluation.calibration import calibration_fit
from risklens.evaluation.metrics import confusion_rates, threshold_metrics
from risklens.preprocessing.target import TARGET

MIN_DEFAULTS = 100
SEGMENT_BOOT = 200


def segment_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Segment label of every loan, one ordered categorical column per dimension."""
    purposes = df["purpose"].value_counts().index
    income = assign_band(df["annual_inc"], INCOME_BANDS)
    amount = assign_band(df["loan_amnt"], LOAN_AMOUNT_BANDS)
    month = pd.to_datetime(df["issue_d"]).dt.strftime("%Y-%m")
    return pd.DataFrame({
        "income": pd.Categorical(income, band_labels(INCOME_BANDS), ordered=True),
        "loan_amount": pd.Categorical(amount, band_labels(LOAN_AMOUNT_BANDS), ordered=True),
        "purpose": pd.Categorical(df["purpose"], purposes, ordered=True),
        "grade": pd.Categorical(df["grade"], list("ABCDEFG"), ordered=True),
        "issue_month": pd.Categorical(month, sorted(month.unique()), ordered=True),
    }, index=df.index)


def segment_performance(df: pd.DataFrame, p, threshold: float, n_boot: int = SEGMENT_BOOT,
                        seed: int = 42) -> pd.DataFrame:
    """One row per segment: size, default rate, metrics with CIs and calibration."""
    p = np.asarray(p, dtype="float64")
    y = df[TARGET].astype(int).to_numpy()
    segs = segment_columns(df)
    rows = []
    for dim in segs:
        for level in segs[dim].cat.categories:
            mask = (segs[dim] == level).to_numpy()
            n, k = int(mask.sum()), int(y[mask].sum())
            if n == 0:
                continue
            low, high = wilson_interval(k, n)
            t = threshold_metrics(y[mask], p[mask], threshold)
            row = {"dimension": dim, "segment": level, "loans": n, "defaults": k,
                   "share_of_loans": n / len(df), "default_rate": k / n,
                   "default_rate_ci_low": float(low), "default_rate_ci_high": float(high),
                   "mean_predicted": float(p[mask].mean()),
                   "calibration_gap": float(p[mask].mean() - k / n),
                   "flagged_share": t["flagged_share"], "precision": t["precision"],
                   "recall": t["recall"],
                   "false_positive_rate": confusion_rates(t["tn"], t["fp"], t["fn"],
                                                          t["tp"])["false_positive_rate"],
                   "enough_defaults": k >= MIN_DEFAULTS}
            if k >= MIN_DEFAULTS:
                row |= metric_cis(y[mask], p[mask], n_boot, seed)
                row |= calibration_fit(y[mask], p[mask])
            rows.append(row)
    return pd.DataFrame(rows)


def psi(reference, current, n_bins: int = 10) -> float:
    """Population stability index: sum (c - r) ln(c / r) over the reference's
    quantile bins (numeric) or levels (categorical); missing is its own bin.
    Rule of thumb: below 0.1 stable, 0.1-0.25 moderate shift, above 0.25 large.
    """
    ref, cur = pd.Series(np.asarray(reference)), pd.Series(np.asarray(current))
    if pd.api.types.is_numeric_dtype(ref):
        edges = np.unique(np.nanquantile(ref.astype("float64"), np.linspace(0, 1, n_bins + 1)[1:-1]))
        ref_b = pd.Series(np.searchsorted(edges, ref, side="right")).where(ref.notna(), -1)
        cur_b = pd.Series(np.searchsorted(edges, cur, side="right")).where(cur.notna(), -1)
    else:
        ref_b, cur_b = ref.astype(object).fillna("missing"), cur.astype(object).fillna("missing")
    levels = sorted(set(ref_b) | set(cur_b), key=str)
    r = ref_b.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    c = cur_b.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def feature_drift(reference: pd.DataFrame, others: dict[str, pd.DataFrame],
                  features: list[str]) -> pd.DataFrame:
    """PSI of each feature between the reference and every other frame.

    ``psi_*`` treats missing as a bin, so a field that was not collected in part
    of the reference period scores high even if its recorded values are stable.
    ``psi_recorded_*`` uses non-missing values only, and ``missing_*`` gives the
    missing shares, so the two causes can be told apart.
    """
    rows = []
    for f in features:
        ref = reference[f]
        row = {"feature": f, **{f"psi_{n}": psi(ref, d[f]) for n, d in others.items()}}
        row |= {f"psi_recorded_{n}": psi(ref.dropna(), d[f].dropna()) for n, d in others.items()}
        row["missing_reference"] = float(ref.isna().mean())
        row |= {f"missing_{n}": float(d[f].isna().mean()) for n, d in others.items()}
        rows.append(row)
    return pd.DataFrame(rows)
