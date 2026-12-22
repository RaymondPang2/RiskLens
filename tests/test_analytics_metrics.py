"""Unit tests for the Phase 4 analytics metrics, bands and SQL files (no database)."""

import itertools
import re

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.proportion import proportion_confint

from risklens.analytics import bands, metrics
from risklens.analytics.sql import DDL_DIR, QUERY_DIR, list_queries
from risklens.analytics.validation import derive

# ---------------------------------------------------------------------------
# Bands
# ---------------------------------------------------------------------------


def test_assign_band_edges_are_half_open_and_missing_is_labelled():
    s = pd.Series([0, 29_999.99, 30_000, 149_999, 150_000, 8e6, np.nan, -5])
    out = bands.assign_band(s, bands.INCOME_BANDS).tolist()
    assert out == ["<$30k", "<$30k", "$30k-50k", "$100k-150k", "$150k+", "$150k+",
                   bands.MISSING_LABEL, bands.MISSING_LABEL]


def test_invalid_income_and_dti_become_missing():
    assert bands.valid_income(pd.Series([0.0, -1.0, 50_000.0])).isna().tolist() == [
        True, True, False]
    assert bands.valid_dti(pd.Series([-1.0, 0.0, 100.0, 999.0])).isna().tolist() == [
        True, False, False, True]


@pytest.mark.parametrize("band_type", list(bands.BAND_TYPES))
def test_bands_are_contiguous_and_ordered(band_type):
    bs = sorted(bands.BAND_TYPES[band_type], key=lambda b: b.order)
    assert bs[0].lower == 0 and bs[-1].upper is None
    for a, b in itertools.pairwise(bs):
        assert a.upper == b.lower


def test_sql_dim_band_matches_python_bands():
    """The SQL reference table must define exactly the Python bands."""
    sql = (DDL_DIR / "01_reference_tables.sql").read_text(encoding="utf-8")
    rows = re.findall(r"\('(income|dti|loan_amount)',\s*(\d+),\s*'([^']+)',\s*(\d+),\s*(\d+|NULL)\)",
                      sql)
    sql_bands = {(t, int(o), label, float(lo), None if hi == "NULL" else float(hi))
                 for t, o, label, lo, hi in rows}
    py_bands = {(t, b.order, b.label, float(b.lower), None if b.upper is None else float(b.upper))
                for t, bs in bands.BAND_TYPES.items() for b in bs}
    assert sql_bands == py_bands


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k,n", [(0, 10), (3, 10), (10, 10), (83_668, 572_922), (1, 3)])
def test_wilson_interval_matches_statsmodels(k, n):
    low, high = metrics.wilson_interval(k, n)
    ref_low, ref_high = proportion_confint(k, n, alpha=0.05, method="wilson")
    assert low == pytest.approx(ref_low, abs=1e-6)
    assert high == pytest.approx(ref_high, abs=1e-6)


def test_wilson_interval_is_nan_for_empty_segment():
    low, high = metrics.wilson_interval([0], [0])
    assert np.isnan(low[0]) and np.isnan(high[0])


def test_default_rate_excludes_unresolved_loans():
    """Unresolved loans (flag missing) must not enter the denominator as non-defaults."""
    df = pd.DataFrame({"seg": ["a"] * 5, "default_flag": [1, 0, np.nan, np.nan, np.nan]})
    t = metrics.default_rate_table(df, "seg").iloc[0]
    assert t["eligible_loans"] == 2 and t["defaults"] == 1
    assert t["default_rate"] == 0.5  # not 1/5


def test_grade_adjusted_rate_removes_grade_mix():
    # Segment x has the same within-grade rates as y but a riskier grade mix.
    df = pd.DataFrame({
        "seg":   ["x"] * 10 + ["y"] * 10,
        "grade": ["A"] * 2 + ["B"] * 8 + ["A"] * 8 + ["B"] * 2,
        "default_flag": ([0, 0] + [1] * 4 + [0] * 4) + ([0] * 8 + [1, 0]),
    })
    raw = metrics.default_rate_table(df, "seg").set_index("seg")["default_rate"]
    assert raw["x"] == 0.4 and raw["y"] == 0.1
    adj = metrics.grade_adjusted_rate(df, "seg")
    # within-grade rates are A 0%, B 50% in both; overall mix is 50/50 -> 25% each
    assert adj["x"] == pytest.approx(0.25) and adj["y"] == pytest.approx(0.25)


def test_grade_adjusted_rate_renormalizes_missing_strata():
    df = pd.DataFrame({"seg": ["x", "x", "y", "y"], "grade": ["A", "A", "A", "B"],
                       "default_flag": [1, 0, 0, 1]})
    adj = metrics.grade_adjusted_rate(df, "seg")
    assert adj["x"] == pytest.approx(0.5)   # only grade A present -> its own rate


def test_concentration_indices():
    even = metrics.concentration(pd.Series([25.0, 25.0, 25.0, 25.0], index=list("abcd")))
    assert even["hhi"] == pytest.approx(0.25) and even["effective_segments"] == pytest.approx(4)
    skew = metrics.concentration(pd.Series([70.0, 20.0, 10.0], index=list("abc")))
    assert skew["hhi"] == pytest.approx(0.49 + 0.04 + 0.01)
    assert skew["top1_share"] == pytest.approx(0.7) and skew["largest_segment"] == "a"
    assert skew["top3_share"] == pytest.approx(1.0)


def test_portfolio_kpis_use_the_right_denominators():
    df = pd.DataFrame({
        "loan_amnt": [10_000.0, 20_000.0, 30_000.0, 40_000.0],
        "int_rate_pct": [10.0, 20.0, 10.0, 20.0],
        "dti_pct": [10.0, np.nan, 30.0, 20.0],
        "annual_inc": [50_000.0, 60_000.0, np.nan, 80_000.0],
        "outcome": ["default", "fully_paid", "unresolved", "default"],
        "out_prncp": [0.0, 0.0, 25_000.0, 0.0],
        "default_flag": [1.0, 0.0, np.nan, np.nan],  # last loan: immature, not eligible
    })
    k = metrics.portfolio_kpis(df)
    assert k["total_loans"] == 4 and k["total_originated_amount"] == 100_000
    assert k["avg_dti_pct"] == pytest.approx(20.0) and k["loans_with_valid_dti"] == 3
    assert k["amount_weighted_int_rate_pct"] == pytest.approx(16.0)
    assert k["eligible_loans"] == 2 and k["eligible_defaults"] == 1
    assert k["eligible_default_rate"] == 0.5
    assert k["eligible_amount_default_rate"] == pytest.approx(10_000 / 30_000)
    assert k["unresolved_loans"] == 1 and k["outstanding_principal"] == 25_000


def test_rolling_pooled_rate_weights_by_loans():
    d = pd.Series([1.0, 9.0, 0.0])
    n = pd.Series([10.0, 90.0, 100.0])
    r = metrics.rolling_pooled_rate(d, n, 2)
    assert r.tolist() == pytest.approx([0.1, 0.1, 9 / 190])


# ---------------------------------------------------------------------------
# Population flags (Python rebuild used for validation)
# ---------------------------------------------------------------------------


def _raw(**overrides):
    base = {"id": 1, "issue_d": pd.Timestamp("2014-01-01"), "term": " 36 months",
            "grade": "B", "sub_grade": "B1", "purpose": "credit_card", "addr_state": "CA",
            "home_ownership": "RENT", "verification_status": "Verified", "loan_amnt": 10_000.0,
            "funded_amnt": 10_000.0, "int_rate": 13.56, "installment": 339.65,
            "annual_inc": 55_000.0, "dti": 18.0, "loan_status": "Fully Paid", "out_prncp": 0.0}
    base.update(overrides)
    return base


def test_derive_population_status_follows_phase3_order():
    raw = pd.DataFrame([
        _raw(id=1),
        _raw(id=2, loan_status="Charged Off"),
        _raw(id=3, issue_d=pd.Timestamp("2018-06-01"), loan_status="Charged Off"),  # immature
        _raw(id=4, loan_status="Current"),                                         # unresolved
        _raw(id=5, installment=50.0),                                              # bad terms
        _raw(id=6, issue_d=pd.Timestamp("2009-01-01"),
             loan_status="Does not meet the credit policy. Status:Fully Paid"),
        _raw(id=7, home_ownership="ANY", annual_inc=0.0, dti=999.0),
    ])
    lb = derive(raw, pd.Timestamp("2019-03-01")).set_index("id")
    assert lb["population_status"].to_dict() == {
        1: "eligible", 2: "eligible", 3: "immature_cohort", 4: "unresolved_after_maturity",
        5: "inconsistent_loan_terms", 6: "policy_excluded", 7: "eligible"}
    assert lb.loc[[1, 2, 7], "default_flag"].tolist() == [0, 1, 0]
    assert lb.loc[[3, 4, 5, 6], "default_flag"].isna().all()
    assert lb.loc[7, "home_ownership"] == "OTHER"
    assert lb.loc[7, "income_band"] == lb.loc[7, "dti_band"] == bands.MISSING_LABEL


# ---------------------------------------------------------------------------
# SQL files
# ---------------------------------------------------------------------------


def _strip_comments(sql: str) -> str:
    return "\n".join(line.split("--")[0] for line in sql.splitlines())


def test_query_files_are_single_read_only_statements():
    names = list_queries()
    assert len(names) >= 18
    for name in names:
        sql = (QUERY_DIR / f"{name}.sql").read_text(encoding="utf-8")
        body = _strip_comments(sql).strip()
        assert body.count(";") == 1 and body.endswith(";"), name
        assert re.match(r"^(WITH|SELECT)\b", body, re.IGNORECASE), name
        assert not re.search(r"\b(INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|TRUNCATE)\b", body,
                             re.IGNORECASE), name


def test_query_files_document_population_and_are_schema_portable():
    for name in list_queries():
        sql = (QUERY_DIR / f"{name}.sql").read_text(encoding="utf-8")
        header = "\n".join(line for line in sql.splitlines() if line.startswith("--"))
        assert re.search(r"Population", header, re.IGNORECASE), f"{name} must state its population"
        body = _strip_comments(sql)
        assert not re.search(r"\b(raw|analytics)\.", body), f"{name} must not hard-code schemas"


def test_default_rates_in_sql_only_use_eligible_loans():
    """Every query computing a default rate must restrict to the eligible population."""
    for name in list_queries():
        body = _strip_comments((QUERY_DIR / f"{name}.sql").read_text(encoding="utf-8"))
        if "default_flag" in body:
            # default_flag is NULL outside the eligible population by construction;
            # a rate built on another column would need an explicit is_eligible filter.
            assert "outcome = 'default'" not in body or "is_eligible" in body, name
