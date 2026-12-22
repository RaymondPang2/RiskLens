"""Value standardization and record-level cleaning."""

from collections import Counter

import numpy as np
import pandas as pd
import pytest

from risklens.preprocessing.cleaning import clean_records, implied_installment, standardize


def _raw(**overrides):
    row = {
        "id": 1, "loan_amnt": 10000.0, "funded_amnt": 10000.0, "term": " 36 months",
        "int_rate": 13.56, "installment": 339.65, "grade": "C", "sub_grade": "C1",
        "emp_length": "10+ years", "home_ownership": "MORTGAGE", "annual_inc": 55000.0,
        "verification_status": "Source Verified", "issue_d": pd.Timestamp("2015-12-01"),
        "purpose": "debt_consolidation", "addr_state": "CA", "dti": 18.5,
        "earliest_cr_line": pd.Timestamp("2003-08-01"), "fico_range_low": 675.0,
        "fico_range_high": 679.0, "revol_util": 54.3, "initial_list_status": "W",
        "application_type": "Individual",
    }
    row.update(overrides)
    return row


def _frame(*rows):
    return pd.DataFrame(list(rows))


def test_standardize_types_and_units():
    out = standardize(_frame(_raw()))
    r = out.iloc[0]
    assert r.term_months == 36
    assert r.sub_grade_num == 11  # A1..A5, B1..B5, C1
    assert r.emp_length_years == 10
    assert r.fico_score == 677
    assert r.int_rate == pytest.approx(0.1356, rel=1e-5)
    assert r.dti == pytest.approx(0.185, rel=1e-5)
    assert r.revol_util == pytest.approx(0.543, rel=1e-5)
    assert r.verification_status == "source_verified"
    assert r.initial_list_status == "w"
    assert r.application_type == "individual"
    for raw_col in ("term", "sub_grade", "emp_length", "fico_range_low", "fico_range_high"):
        assert raw_col not in out


@pytest.mark.parametrize("value,expected", [("< 1 year", 0), ("1 year", 1), ("5 years", 5),
                                            ("10+ years", 10)])
def test_emp_length_mapping(value, expected):
    assert standardize(_frame(_raw(emp_length=value)))["emp_length_years"].iloc[0] == expected


def test_emp_length_missing_and_unknown_become_nan():
    counts = Counter()
    out = standardize(_frame(_raw(emp_length=None), _raw(emp_length="n/a")), counts)
    assert out["emp_length_years"].isna().all()
    assert counts["emp_length: unrecognized -> missing"] == 1  # None was already missing


def test_home_ownership_rare_values_grouped():
    out = standardize(_frame(_raw(home_ownership="NONE"), _raw(home_ownership="ANY"),
                             _raw(home_ownership="RENT")))
    assert out["home_ownership"].tolist() == ["OTHER", "OTHER", "RENT"]


def test_invalid_values_become_missing_and_are_counted():
    counts = Counter()
    out = standardize(_frame(
        _raw(annual_inc=0.0), _raw(dti=-1.0), _raw(dti=999.0),
        _raw(earliest_cr_line=pd.Timestamp("2020-01-01")), _raw(revol_util=-5.0),
    ), counts)
    assert np.isnan(out["annual_inc"].iloc[0])
    assert out["dti"].iloc[[1, 2]].isna().all()
    assert pd.isna(out["earliest_cr_line"].iloc[3])
    assert np.isnan(out["revol_util"].iloc[4])
    assert counts["annual_inc <= 0 -> missing"] == 1
    assert counts["dti outside [0%, 100%] -> missing"] == 2
    assert counts["earliest_cr_line after issue_d -> missing"] == 1
    assert counts["revol_util < 0 -> missing"] == 1


def test_plausible_outliers_are_not_altered():
    """High but possible values are left for the train-fitted winsorizer."""
    out = standardize(_frame(_raw(annual_inc=8_900_000.0, revol_util=150.0)))
    assert out["annual_inc"].iloc[0] == 8_900_000
    assert out["revol_util"].iloc[0] == pytest.approx(1.5)


def test_blank_strings_become_missing():
    out = standardize(_frame(_raw(purpose="  ")))
    assert pd.isna(out["purpose"].iloc[0])


def test_standardize_is_row_independent():
    """Same row gives the same output whatever else is in the frame (no learned state)."""
    a = standardize(_frame(_raw(id=1)))
    b = standardize(_frame(_raw(id=2, annual_inc=1e6), _raw(id=1))).iloc[[1]]
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True),
                                  check_dtype=False)


def test_implied_installment_matches_lendingclub():
    # 10,000 at 13.56% over 36 months -> LendingClub shows 339.65
    v = implied_installment(pd.Series([10000.0]), pd.Series([0.1356]), pd.Series([36.0]))
    assert v.iloc[0] == pytest.approx(339.65, abs=0.05)


def test_clean_records_funnel():
    rows = [
        _raw(id=1),
        _raw(id=1),                         # duplicate id
        _raw(id=2, int_rate=None),           # missing critical field
        _raw(id=3, loan_amnt=0.0),           # impossible amount
        _raw(id=4, term=" 48 months"),       # impossible term
        _raw(id=5, installment=500.0),       # inconsistent with amortization
        _raw(id=6),
    ]
    out, steps = clean_records(standardize(_frame(*rows)))
    assert out["id"].tolist() == [1, 6]
    removed = [s.removed for s in steps]
    assert removed == [1, 0, 1, 2, 1]
    assert steps[0].rows_before == 7 and steps[-1].rows_after == 2
