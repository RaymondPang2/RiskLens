"""Engineered credit-risk features."""

import numpy as np
import pandas as pd
import pytest

from risklens.features.engineering import (
    ENGINEERED_FEATURES,
    ENGINEERED_NAMES,
    dti_band,
    engineer_features,
)


def _std(**overrides):
    """One standardized row (units as after cleaning.standardize)."""
    row = {
        "loan_amnt": 12000.0, "installment": 400.0, "annual_inc": 60000.0, "dti": 0.15,
        "issue_d": pd.Timestamp("2015-06-01"), "earliest_cr_line": pd.Timestamp("2005-01-01"),
        "revol_bal": 15000.0, "revol_util": 0.8, "inq_last_6mths": 0.0,
        "mths_since_last_delinq": np.nan, "delinq_2yrs": 0.0, "pub_rec": 0.0,
        "mths_since_last_record": np.nan, "pub_rec_bankruptcies": 0.0,
        "mths_since_last_major_derog": np.nan, "open_acc": 10.0, "total_acc": 25.0,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_ratios():
    r = engineer_features(_std()).iloc[0]
    assert r.loan_to_income == pytest.approx(0.2)
    assert r.installment_to_income == pytest.approx(400 / 5000)
    assert r.dti_incl_loan == pytest.approx(0.15 + 0.08)
    assert r.revol_bal_to_income == pytest.approx(0.25)
    assert r.open_to_total_acc_ratio == pytest.approx(0.4)


def test_credit_history_months():
    r = engineer_features(_std()).iloc[0]
    assert r.credit_history_months == 125  # 2005-01 -> 2015-06
    assert "earliest_cr_line" not in engineer_features(_std())


@pytest.mark.parametrize("income", [0.0, np.nan])
def test_ratios_with_missing_or_zero_income_are_missing_not_infinite(income):
    r = engineer_features(_std(annual_inc=income)).iloc[0]
    for col in ("loan_to_income", "installment_to_income", "dti_incl_loan",
                "revol_bal_to_income"):
        assert np.isnan(r[col]), col


def test_dti_band_edges():
    s = pd.Series([0.0, 0.0999, 0.10, 0.1999, 0.20, 0.30, 0.45, np.nan])
    assert dti_band(s).tolist() == ["dti_lt_10", "dti_lt_10", "dti_10_20", "dti_10_20",
                                    "dti_20_30", "dti_30_plus", "dti_30_plus", "missing"]


def test_flags_clean_borrower():
    r = engineer_features(_std(revol_util=0.5)).iloc[0]
    for f in ("high_revol_util_flag", "has_recent_inquiry", "many_recent_inquiries_flag",
              "ever_delinquent_flag", "recent_delinq_flag", "delinq_2yrs_flag",
              "public_record_flag", "bankruptcy_flag", "major_derog_flag"):
        assert r[f] == 0, f


def test_flags_risky_borrower():
    r = engineer_features(_std(
        revol_util=0.9, inq_last_6mths=4.0, mths_since_last_delinq=6.0, delinq_2yrs=1.0,
        pub_rec=1.0, pub_rec_bankruptcies=1.0, mths_since_last_major_derog=30.0)).iloc[0]
    for f in ("high_revol_util_flag", "has_recent_inquiry", "many_recent_inquiries_flag",
              "ever_delinquent_flag", "recent_delinq_flag", "delinq_2yrs_flag",
              "public_record_flag", "bankruptcy_flag", "major_derog_flag"):
        assert r[f] == 1, f


def test_ever_delinquent_uses_either_source():
    """Some loans report delinq_2yrs > 0 with mths_since_last_delinq missing."""
    r = engineer_features(_std(delinq_2yrs=2.0, mths_since_last_delinq=np.nan)).iloc[0]
    assert r.ever_delinquent_flag == 1 and r.recent_delinq_flag == 0


def test_old_delinquency_is_not_recent():
    r = engineer_features(_std(mths_since_last_delinq=40.0)).iloc[0]
    assert r.ever_delinquent_flag == 1 and r.recent_delinq_flag == 0


def test_flags_never_missing():
    df = pd.concat([_std(), _std(revol_util=np.nan, inq_last_6mths=np.nan)])
    out = engineer_features(df)
    flags = [f.name for f in ENGINEERED_FEATURES if f.kind == "binary"]
    assert not out[flags].isna().any().any()


def test_every_engineered_feature_is_documented_and_produced():
    out = engineer_features(_std())
    for spec in ENGINEERED_FEATURES:
        assert spec.name in out
        assert len(spec.rationale) > 40 and spec.formula
    assert len(set(ENGINEERED_NAMES)) == len(ENGINEERED_NAMES)
