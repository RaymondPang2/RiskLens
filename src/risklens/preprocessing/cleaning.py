"""Data cleaning: type standardization, invalid values and invalid records.

Two kinds of cleaning, kept apart on purpose:

* :func:`standardize` works row by row and learns nothing from the data, so
  it is safe to apply to any split, a single chunk, or one new application at
  scoring time. Invalid *values* become missing (and are later imputed);
  every correction is counted.
* :func:`clean_records` drops whole *records* that cannot be used (duplicate
  ids, missing or impossible loan terms). It is applied once to the
  modelling population and reports counts before and after each rule.

Outliers that are plausible (for example very high incomes) are not removed
here; they are winsorized inside the preprocessing pipeline, with thresholds
learned from the training split only.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from risklens.features.registry import CATEGORICAL_COLUMNS, PERCENT_COLUMNS
from risklens.preprocessing.target import FunnelStep, parse_term

EMP_LENGTH_YEARS = {
    "< 1 year": 0.0, "1 year": 1.0, "2 years": 2.0, "3 years": 3.0, "4 years": 4.0,
    "5 years": 5.0, "6 years": 6.0, "7 years": 7.0, "8 years": 8.0, "9 years": 9.0,
    "10+ years": 10.0,
}
SUB_GRADES = [f"{g}{n}" for g in "ABCDEFG" for n in range(1, 6)]
SUB_GRADE_NUM = {sg: float(i) for i, sg in enumerate(SUB_GRADES, start=1)}

#: Category spellings normalized to one form.
CATEGORY_MAPS = {
    "home_ownership": {"NONE": "OTHER", "ANY": "OTHER"},
    "verification_status": {"Not Verified": "not_verified", "Source Verified": "source_verified",
                            "Verified": "verified"},
    "verification_status_joint": {"Not Verified": "not_verified",
                                  "Source Verified": "source_verified", "Verified": "verified"},
    "application_type": {"Individual": "individual", "Joint App": "joint"},
}
DATE_COLUMNS = ("issue_d", "earliest_cr_line", "sec_app_earliest_cr_line")

#: Columns that may legitimately be negative (none in this dataset).
_MAY_BE_NEGATIVE: frozenset[str] = frozenset()


def standardize(df: pd.DataFrame, counts: Counter | None = None) -> pd.DataFrame:
    """Standardize types, units and categories; set invalid values to missing.

    Returns a new frame. Raw columns are converted in place of a new name where
    the registry says so (``term`` -> ``term_months`` etc.). ``counts``, if
    given, is incremented with the number of values changed by each rule.
    """
    counts = counts if counts is not None else Counter()
    out = df.copy()

    for col in DATE_COLUMNS:
        if col in out:
            out[col] = pd.to_datetime(out[col], errors="coerce")

    # Strings: trim, empty -> missing
    for col in out.columns:
        if out[col].dtype == object or isinstance(out[col].dtype, pd.StringDtype):
            s = out[col].astype("string").str.strip()
            out[col] = s.mask(s == "").astype(object).where(s.notna(), np.nan)

    if "term" in out:
        out["term_months"] = parse_term(out.pop("term")).astype("float32")
    if "sub_grade" in out:
        sg = out.pop("sub_grade")
        out["sub_grade_num"] = sg.map(SUB_GRADE_NUM).astype("float32")
        counts["sub_grade: unrecognized -> missing"] += int((sg.notna()
                                                             & out["sub_grade_num"].isna()).sum())
    if "emp_length" in out:
        el = out.pop("emp_length")
        out["emp_length_years"] = el.map(EMP_LENGTH_YEARS).astype("float32")
        counts["emp_length: unrecognized -> missing"] += int((el.notna()
                                                              & out["emp_length_years"].isna()).sum())
    if {"fico_range_low", "fico_range_high"} <= set(out.columns):
        out["fico_score"] = ((out.pop("fico_range_low").astype("float64")
                              + out.pop("fico_range_high").astype("float64")) / 2).astype("float32")

    for col, mapping in CATEGORY_MAPS.items():
        if col in out:
            before = out[col].copy()
            out[col] = out[col].replace(mapping)
            counts[f"{col}: spelling standardized"] += int((before.notna() & (before != out[col])).sum())
    for col in ("initial_list_status",):
        if col in out:
            out[col] = out[col].astype("string").str.lower().astype(object).where(
                out[col].notna(), np.nan)

    for col in PERCENT_COLUMNS:
        if col in out:
            out[col] = (out[col].astype("float64") / 100.0).astype("float32")

    # Invalid values -> missing
    if "annual_inc" in out:
        bad = out["annual_inc"] <= 0
        counts["annual_inc <= 0 -> missing"] += int(bad.sum())
        out.loc[bad, "annual_inc"] = np.nan
    if "dti" in out:
        bad = (out["dti"] < 0) | (out["dti"] > 1)
        counts["dti outside [0%, 100%] -> missing"] += int(bad.sum())
        out.loc[bad, "dti"] = np.nan
    if {"earliest_cr_line", "issue_d"} <= set(out.columns):
        bad = out["earliest_cr_line"] > out["issue_d"]
        counts["earliest_cr_line after issue_d -> missing"] += int(bad.sum())
        out.loc[bad, "earliest_cr_line"] = pd.NaT
    numeric = [c for c in out.columns if pd.api.types.is_numeric_dtype(out[c])
               and c not in _MAY_BE_NEGATIVE and c not in ("id",)]
    for col in numeric:
        bad = out[col] < 0
        n = int(bad.sum())
        if n:
            counts[f"{col} < 0 -> missing"] += n
            out.loc[bad, col] = np.nan

    for col in CATEGORICAL_COLUMNS:
        if col in out:
            out[col] = out[col].astype(object)
    return out


CRITICAL_FIELDS = ("id", "issue_d", "loan_amnt", "term_months", "int_rate", "installment")


def clean_records(df: pd.DataFrame) -> tuple[pd.DataFrame, list[FunnelStep]]:
    """Drop unusable records; report counts before and after each rule."""
    steps: list[FunnelStep] = []

    n = len(df)
    df = df.drop_duplicates(subset="id", keep="first")
    steps.append(FunnelStep("Remove duplicate loan ids", n, len(df)))

    n = len(df)
    feature_cols = [c for c in df.columns if c not in ("id",)]
    n_dup_content = int(df.duplicated(subset=feature_cols).sum())
    steps.append(FunnelStep("Check fully identical records (different id, same values)", n,
                            len(df), f"{n_dup_content} found; kept, as distinct loans can "
                                     "share all attributes"))

    n = len(df)
    missing = df[list(CRITICAL_FIELDS)].isna().any(axis=1)
    df = df.loc[~missing]
    steps.append(FunnelStep("Remove records missing a critical loan field "
                            f"({', '.join(CRITICAL_FIELDS)})", n, len(df)))

    n = len(df)
    invalid = ((df["loan_amnt"] <= 0) | (df["installment"] <= 0) | (df["int_rate"] <= 0)
               | ~df["term_months"].isin([36, 60]))
    df = df.loc[~invalid]
    steps.append(FunnelStep("Remove records with impossible loan terms (amount, installment "
                            "or rate <= 0, term not 36/60)", n, len(df)))

    n = len(df)
    principal = df["funded_amnt"] if "funded_amnt" in df else df["loan_amnt"]
    implied = implied_installment(principal, df["int_rate"], df["term_months"])
    off = ((df["installment"] - implied).abs() / implied) > INSTALLMENT_TOLERANCE
    df = df.loc[~off]
    steps.append(FunnelStep("Remove records whose installment is inconsistent with funded "
                            f"amount, rate and term (>{INSTALLMENT_TOLERANCE:.0%} off the "
                            "amortization formula)", n, len(df)))
    return df, steps


INSTALLMENT_TOLERANCE = 0.05


def implied_installment(amount: pd.Series, rate: pd.Series, term: pd.Series) -> pd.Series:
    """Level monthly payment of a fully amortizing loan (rate as an annual fraction)."""
    r = rate.astype("float64") / 12
    t = term.astype("float64")
    return amount.astype("float64") * r / (1 - (1 + r) ** -t)
