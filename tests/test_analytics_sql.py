"""Integration tests for the SQL analytics layer (Phase 4).

Synthetic loans with hand-known outcomes are loaded with the real ingestion
pipeline into a throwaway schema; the analytics DDL and every query are then
run there and checked against hand-computed values and against the
independent pandas implementation. Skipped when PostgreSQL is not reachable.
"""

import json

import pandas as pd
import pytest
from sqlalchemy import text

from risklens import config
from risklens.analytics.sql import build_analytics_layer, list_queries, run_query, run_sql
from risklens.analytics.validation import COMPARISONS, compare, derive, python_results, read_raw
from risklens.ingestion.pipeline import run_ingestion
from risklens.preprocessing.cleaning import implied_installment
from tests.conftest import make_row, write_source

pytestmark = pytest.mark.integration

INST_60 = f"{implied_installment(pd.Series([10_000.0]), pd.Series([0.1356]), pd.Series([60])).iloc[0]:.2f}"

#: id -> (row overrides, expected population_status, expected default_flag)
LOANS = {
    1: ({"issue_d": "Jan-2014", "loan_status": "Fully Paid", "grade": "A", "sub_grade": "A1"},
        "eligible", 0),
    2: ({"issue_d": "Jan-2014", "loan_status": "Charged Off", "grade": "B", "sub_grade": "B2"},
        "eligible", 1),
    3: ({"issue_d": "Dec-2018", "loan_status": "Current"}, "immature_cohort", None),
    4: ({"issue_d": "Jun-2015", "loan_status": "Charged Off"}, "eligible", 1),
    5: ({"issue_d": "Jan-2013", "term": " 60 months", "installment": INST_60,
             "loan_status": "Fully Paid", "grade": "A", "sub_grade": "A3"}, "eligible", 0),
    # early default in a cohort that has not matured: must NOT be counted
    6: ({"issue_d": "Jan-2014", "term": " 60 months", "installment": INST_60,
             "loan_status": "Charged Off"}, "immature_cohort", None),
    7: ({"issue_d": "Jan-2014", "loan_status": "Current"}, "unresolved_after_maturity", None),
    8: ({"issue_d": "Jan-2010", "loan_status": "Does not meet the credit policy. Status:Fully Paid"},
        "policy_excluded", None),
    9: ({"issue_d": "Jan-2014", "installment": "50.00"}, "inconsistent_loan_terms", None),
    10: ({"issue_d": "Feb-2013", "term": " 60 months", "installment": INST_60,
              "loan_status": "Charged Off", "grade": "C", "sub_grade": "C3", "addr_state": "TX",
              "purpose": "small_business"}, "eligible", 1),
    11: ({"issue_d": "Feb-2013", "loan_status": "Fully Paid", "grade": "C", "sub_grade": "C3",
              "annual_inc": "0", "dti": "999", "home_ownership": "ANY"}, "eligible", 0),
}


def _rows():
    rows = []
    for i, (over, _, _) in LOANS.items():
        base = {"id": str(i), "addr_state": "CA", "purpose": "debt_consolidation", "dti": "18.5",
                    "home_ownership": "RENT", "verification_status": "Verified", "out_prncp": "0",
                    "last_pymnt_d": "Mar-2019" if i == 1 else "Jan-2016"}
        base.update(over)
        rows.append(make_row(**base))
    return rows


@pytest.fixture
def analytics_schema(engine, test_schema, tmp_path):
    src = write_source(tmp_path / "loans.csv.gz", _rows())
    summary = run_ingestion(src, engine, test_schema, chunksize=100, verify_checksum=False)
    assert summary.rows_inserted == len(LOANS)
    build_analytics_layer(engine, analytics_schema=test_schema, source_schema=test_schema)
    return test_schema


def _q(engine, schema, name):
    return run_query(engine, name, analytics_schema=schema, source_schema=schema)


def test_population_flags_match_hand_classification(engine, analytics_schema):
    lb = run_sql(engine, "SELECT id, population_status, default_flag, snapshot_month "
                         "FROM loan_base ORDER BY id", analytics_schema, analytics_schema)
    assert str(lb["snapshot_month"].iloc[0]) == "2019-03-01"
    got = {int(r.id): (r.population_status, None if pd.isna(r.default_flag)
                       else int(r.default_flag)) for r in lb.itertuples()}
    assert got == {i: (status, flag) for i, (_, status, flag) in LOANS.items()}


def test_kpis_use_eligible_denominator(engine, analytics_schema):
    k = _q(engine, analytics_schema, "01_portfolio_kpis").iloc[0]
    assert k["total_loans"] == 11
    assert k["total_originated_amount"] == 110_000
    assert k["eligible_loans"] == 6 and k["eligible_defaults"] == 3
    assert k["eligible_default_rate"] == pytest.approx(0.5)
    # dti 999 is invalid and excluded from the average and its denominator
    assert k["loans_with_valid_dti"] == 10 and k["avg_dti_pct"] == pytest.approx(18.5)
    assert k["unresolved_loans"] == 2  # ids 3 and 7


def test_every_query_runs_and_matches_python(engine, analytics_schema):
    raw, snapshot = read_raw(engine, analytics_schema)
    py = python_results(derive(raw, snapshot))
    for name in list_queries():
        sql = _q(engine, analytics_schema, name)
        assert len(sql) > 0, name
        if name in COMPARISONS:
            failed = [c for c in compare(name, sql, py[name]) if not c.passed]
            assert not failed, failed


def test_term_comparison_uses_common_window(engine, analytics_schema):
    t = _q(engine, analytics_schema, "12_term_comparison").set_index("term_months")
    # only Feb-2013 has eligible loans of both terms (ids 10 and 11)
    assert str(t.loc[36, "common_window_start"]) == "2013-02-01"
    assert t.loc[36, "eligible_loans_common_window"] == 1
    assert t.loc[60, "default_rate_common_window"] == 1.0
    assert t.loc[60, "eligible_loans"] == 2  # ids 5 and 10; id 6 is immature


def test_views_are_consistent(engine, analytics_schema):
    seg = run_sql(engine, "SELECT dimension, sum(eligible_loans) AS n FROM "
                          "vw_segment_default_rates GROUP BY dimension",
                  analytics_schema, analytics_schema)
    assert (seg["n"] == 6).all() and len(seg) == 10
    fact = run_sql(engine, "SELECT count(*) AS n, count(state_name) AS named FROM vw_loan_fact",
                   analytics_schema, analytics_schema).iloc[0]
    assert fact["n"] == fact["named"] == 11
    funnel = run_sql(engine, "SELECT population_status, loans FROM vw_population_funnel",
                     analytics_schema, analytics_schema).set_index("population_status")["loans"]
    assert funnel["eligible"] == 6 and funnel["immature_cohort"] == 2


def test_rebuild_is_idempotent(engine, analytics_schema):
    build_analytics_layer(engine, analytics_schema=analytics_schema,
                          source_schema=analytics_schema)
    n = run_sql(engine, "SELECT count(*) AS n FROM loan_base", analytics_schema,
                analytics_schema)["n"].iloc[0]
    assert n == len(LOANS)


# ---------------------------------------------------------------------------
# Production analytics layer (skipped unless scripts/run_analytics.py has run)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def production(engine):
    with engine.connect() as c:
        exists = c.execute(text("SELECT to_regclass('analytics.loan_base')")).scalar()
    if exists is None:
        pytest.skip("analytics layer not built (python scripts/run_analytics.py)")
    return engine


def test_production_population_matches_phase3(production):
    q = json.loads((config.PROJECT_ROOT / "reports/profiling/data_quality.json").read_text())
    k = run_query(production, "01_portfolio_kpis").iloc[0]
    assert k["total_loans"] == q["raw_rows"]
    assert k["eligible_loans"] == sum(s["loans"] for s in q["splits"])
    assert k["eligible_defaults"] == sum(s["defaults"] for s in q["splits"])
    funnel = run_query(production, "02_population_funnel").set_index("population_status")
    steps = {s["step"]: s["removed"] for s in q["funnel"]}
    assert funnel.loc["policy_excluded", "loans"] == steps[
        "Exclude 'does not meet the credit policy' loans"]
    assert funnel.loc["unresolved_after_maturity", "loans"] == steps[
        "Exclude loans still unresolved after maturity"]


def test_production_segment_rates_reconcile(production):
    k = run_query(production, "01_portfolio_kpis").iloc[0]
    for name in ("06_default_by_grade", "08_default_by_purpose", "09_default_by_income_band",
                 "10_default_by_dti_band", "11_default_by_loan_amount_band",
                 "12_term_comparison", "14_vintage_default_rates"):
        df = run_query(production, name)
        assert df["eligible_loans"].sum() == k["eligible_loans"], name
        assert df["defaults"].sum() == k["eligible_defaults"], name
        assert (df["default_rate"].dropna().between(0, 1)).all(), name


def test_production_grade_default_rates_increase(production):
    g = run_query(production, "06_default_by_grade").sort_values("grade")
    assert g["default_rate"].is_monotonic_increasing
