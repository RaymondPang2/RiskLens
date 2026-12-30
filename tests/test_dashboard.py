"""Phase 8: Power BI project files, model results loader and star schema."""

import json
import re

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score
from sqlalchemy import text

from risklens import config
from risklens.analytics.bands import PREDICTED_PD_BANDS
from risklens.analytics.sql import build_analytics_layer, run_sql
from risklens.dashboard import docs, model_results, report, semantic_model
from risklens.dashboard.measures import BY_NAME, MEASURES
from risklens.dashboard.validation import CHECKS, compare
from risklens.evaluation.calibration import PD_BAND_EDGES, PD_BAND_LABELS
from tests.conftest import HAS_REAL_RESULTS
from tests.test_analytics_sql import LOANS, analytics_schema  # noqa: F401  (fixture)

if not HAS_REAL_RESULTS:  # the report's captions quote them
    pytest.skip("real-data results are not published", allow_module_level=True)

PROJECT = config.PROJECT_ROOT / "dashboards" / "powerbi"
FILES = semantic_model.files() | report.files()


# ------------------------------------------------------------------ project files

def test_committed_project_matches_the_generator():
    """Edits belong in src/risklens/dashboard/, not in the generated files."""
    for rel, content in FILES.items():
        assert (PROJECT / rel).read_text(encoding="utf-8") == content, rel
    assert (config.PROJECT_ROOT / "docs/dax_measures.md").read_text(encoding="utf-8") == (
        docs.dax_markdown())


def test_project_holds_no_credentials_or_loan_ids():
    blob = "\n".join(FILES.values()).lower()
    assert "password" not in blob and "risklens_app" not in blob
    secret = config.get_database_url().password
    assert not secret or secret.lower() not in blob
    for table in ("Loans", "Test Predictions"):
        sources = {c.source for c in semantic_model.TABLE[table].cols}
        assert not sources & {"id", "loan_id", "annual_inc", "zip_code"}


def test_relationships_point_to_existing_keys():
    for fact, fc, dim, dc in semantic_model.RELATIONSHIPS:
        assert fc in {c.name for c in semantic_model.TABLE[fact].cols}
        assert next(c for c in semantic_model.TABLE[dim].cols if c.name == dc).key


def test_dax_references_exist():
    for m in MEASURES:
        for table, column in re.findall(r"'([^']+)'\[([^\]]+)\]", m.dax):
            assert column in {c.name for c in semantic_model.TABLE[table].cols}, m.name
        for name in re.findall(r"(?<!')\[([^\]]+)\]", re.sub(r"'[^']+'\[[^\]]+\]", "", m.dax)):
            assert name in BY_NAME, f"{m.name} uses unknown measure {name}"
        assert m.purpose and m.population and m.denominator


def test_every_measure_has_a_dax_check():
    used = " ".join(c.dax for c in CHECKS)
    assert [m.name for m in MEASURES if f"[{m.name}]" not in used] == []


def test_default_rates_use_the_mature_cohort_only():
    assert "Is Mature Cohort" in BY_NAME["Mature-Cohort Loans"].dax
    assert "Is Mature Cohort" in BY_NAME["Observed Defaults"].dax
    assert BY_NAME["Observed Default Rate"].dax == (
        "DIVIDE ( [Observed Defaults], [Mature-Cohort Loans] )")


def test_every_visual_fits_the_page_without_overlap():
    for key, _, build in report.PAGES:
        boxes = [(v["name"], v["position"]) for v in build()]
        for i, (name, a) in enumerate(boxes):
            assert a["x"] >= 0 and a["x"] + a["width"] <= report.WIDTH, (key, name)
            assert a["y"] >= 0 and a["y"] + a["height"] <= report.HEIGHT, (key, name)
            for other, b in boxes[i + 1:]:
                apart = (a["x"] + a["width"] <= b["x"] or b["x"] + b["width"] <= a["x"]
                         or a["y"] + a["height"] <= b["y"] or b["y"] + b["height"] <= a["y"])
                assert apart, (key, name, other)


def test_first_three_pages_share_the_same_slicers():
    groups = []
    for _, _, build in report.PAGES[:3]:
        groups.append({v["visual"]["syncGroup"]["groupName"] for v in build()
                       if v["visual"]["visualType"] == "slicer"})
    assert groups[0] == {"Issue date", "Grade", "Purpose", "Income", "Term"}
    assert groups[0] == groups[1] == groups[2]


# ------------------------------------------------------------------ model results

def test_pd_bands_match_phase7():
    assert tuple(b.label for b in PREDICTED_PD_BANDS) == PD_BAND_LABELS
    assert [b.lower / 100 for b in PREDICTED_PD_BANDS] == pytest.approx(PD_BAND_EDGES[:-1])


def test_curves_agree_with_sklearn():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.2, 20_000)
    p = np.clip(0.2 + 0.1 * y + rng.normal(0, 0.1, len(y)), 0, 1)
    grid = np.round(np.arange(0, 1001) / 1000, 3)
    assert np.trapezoid(model_results.roc_points(y, p, grid), grid) == pytest.approx(
        roc_auc_score(y, p), abs=1e-3)
    assert model_results.pr_points(y, p, grid[1:]).mean() == pytest.approx(
        average_precision_score(y, p), abs=2e-3)


def test_compare_rejects_wrong_values_blanks_and_missing_rows():
    check = next(c for c in CHECKS if c.name == "Concentration by grade")
    ref = pd.DataFrame({"segment": ["A", "B"], "share": [0.4, 0.6]})
    assert compare(check, ref[::-1], ref)["passed"]
    assert not compare(check, ref.assign(share=[0.4, 0.61]), ref)["passed"]
    assert not compare(check, ref.assign(share=[0.4, np.nan]), ref)["passed"]
    assert not compare(check, ref.head(1), ref)["passed"]


# ------------------------------------------------------------------ star schema (PostgreSQL)

@pytest.mark.integration
def test_star_schema_on_synthetic_loans(engine, analytics_schema):  # noqa: F811
    schema = analytics_schema
    with engine.begin() as conn:
        conn.execute(text(
            f"INSERT INTO {schema}.model_info VALUES ('m', 0.165, 2, '2015-05-01', '2015-09-01', "
            "0.7, 0.6, 0.8, 0.3, 0.3, 0.4, 0.1, 'sha')"))
        conn.execute(text(f"INSERT INTO {schema}.model_test_score VALUES (4, 0.165, 1), (1, 0.05, 0)"))
    fact = run_sql(engine, "SELECT * FROM vw_pbi_fact_loan", schema, schema)
    assert len(fact) == len(LOANS) and "id" not in fact
    eligible = fact["population_status"] == "eligible"
    assert eligible.sum() == 6
    assert fact["default_flag"].notna().equals(eligible)  # unresolved loans never get a 0
    # income 0 is invalid, so loan-to-income falls in the missing band
    assert (fact["loan_to_income_band_order"] == 99).sum() == 1
    scored = run_sql(engine, "SELECT * FROM vw_pbi_fact_test_score ORDER BY predicted_pd",
                     schema, schema)
    assert scored["model_flag"].tolist() == ["Not flagged", "Flagged"]  # threshold is inclusive
    assert scored["pd_band_order"].tolist() == [2, 4]  # bands are [lower, upper)
    # rebuilding the layer keeps the loaded model results
    build_analytics_layer(engine, analytics_schema=schema, source_schema=schema)
    assert int(run_sql(engine, "SELECT count(*) AS n FROM vw_pbi_fact_test_score", schema,
                       schema)["n"].iloc[0]) == 2


@pytest.mark.integration
def test_calendar_is_contiguous(engine, analytics_schema):  # noqa: F811
    d = run_sql(engine, "SELECT date FROM vw_pbi_dim_date ORDER BY date", analytics_schema,
                analytics_schema)["date"]
    dates = pd.to_datetime(d)
    assert (dates.diff().dropna() == pd.Timedelta(days=1)).all()
    assert (dates.iloc[0].month, dates.iloc[-1].month, dates.iloc[-1].day) == (1, 12, 31)


def test_report_json_is_valid():
    for rel, content in FILES.items():
        if rel.endswith((".json", ".pbip", ".pbir", ".pbism")):
            json.loads(content)
