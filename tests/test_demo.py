"""Phase 10: the synthetic demo data, and the app running on them without private files."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from risklens import config
from risklens.demo.build import DEMO_DIR, drop_tiny_cells
from risklens.demo.generate import SNAPSHOT, synthetic_loans
from risklens.preprocessing.cleaning import clean_records, standardize
from risklens.preprocessing.target import select_population
from risklens.webapp import borrower, build, data, scoring

APP = str(config.PROJECT_ROOT / "app" / "streamlit_app.py")
PAGES = ("portfolio", "risk", "prediction", "performance", "explainability", "about")


@pytest.fixture
def demo(monkeypatch):
    """Point the app at demo/, as the public deployment does."""
    st.cache_data.clear()
    st.cache_resource.clear()
    monkeypatch.setattr(config, "APP_ROOT", DEMO_DIR)
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def text(at: AppTest) -> str:
    return " ".join(x.value for x in [*at.markdown, *at.caption, *at.info, *at.warning])


def open_page(name: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    at = at if name == "portfolio" else at.switch_page(f"views/{name}.py").run()
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    return at


# ------------------------------------------------------------------ generator

@pytest.fixture(scope="module")
def loans() -> pd.DataFrame:
    return synthetic_loans(20_000)


def test_generator_is_reproducible_and_seeded(loans):
    pd.testing.assert_frame_equal(loans, synthetic_loans(20_000))
    assert not loans["loan_amnt"].equals(synthetic_loans(20_000, seed=1)["loan_amnt"])


def test_synthetic_loans_pass_the_real_pipeline_rules(loans):
    population, _ = select_population(loans, SNAPSHOT)
    clean, _ = clean_records(standardize(population))
    assert len(clean) == len(population) > 5_000  # no invalid record was invented
    assert not (population["loan_status"] == "Current").any()
    assert 0.10 < clean["default"].mean() < 0.22
    for part, whole in (("open_acc", "total_acc"), ("num_op_rev_tl", "num_rev_accts"),
                        ("num_bc_sats", "num_bc_tl"), ("pub_rec_bankruptcies", "pub_rec")):
        assert (loans[part] <= loans[whole]).all(), part


def test_synthetic_loans_hold_no_identifying_columns(loans):
    assert not {"member_id", "url", "zip_code", "addr_state", "emp_title", "title", "desc"} & set(loans)
    assert loans["id"].tolist() == list(range(1, len(loans) + 1))


def test_tiny_cells_are_dropped(loans):
    kept = drop_tiny_cells(loans)
    year = kept["issue_d"].dt.year.clip(lower=2009)
    assert kept.groupby([year, kept["grade"], kept["term"]]).size().min() >= build.MIN_LOANS


# ------------------------------------------------------------------ committed demo files

def test_demo_is_complete_labelled_and_consistent():
    tables = {n: data.load_table(n, DEMO_DIR) for n in data.TABLES}
    build.check_privacy({n: t for n, t in tables.items() if data.TABLES[n].startswith("app/data/")})
    assert data.is_synthetic(DEMO_DIR)
    k, t = tables["kpis"].iloc[0], data.totals(tables["cube"])
    assert (t["loans"], t["mature_loans"], t["defaults"]) == (
        k.total_loans, k.eligible_loans, k.eligible_defaults)
    grade = tables["risk_bands"].query("dimension == 'grade' and scope == 'all'")
    assert grade["loans"].sum() == k.eligible_loans
    income = tables["risk_bands"].query("dimension == 'income' and scope == 'all'")
    assert income["defaults"].sum() == k.eligible_defaults
    assert k.total_loans != 2_260_668


def test_demo_holds_no_real_result_but_the_summary():
    """Only real_results.json may repeat a figure of the real evaluation."""
    real = config.PROJECT_ROOT / data.TABLES["test_metrics"]
    if not real.exists():
        pytest.skip("real results are not in this copy")
    m = pd.read_csv(real).iloc[0]
    summary = json.loads((DEMO_DIR / "real_results.json").read_text(encoding="utf-8"))
    assert summary["roc_auc"] == m["roc_auc"] and summary["loans"] == m["loans"]
    assert all(np.isscalar(v) for v in summary.values()) and len(summary) < 15
    for name, path in data.TABLES.items():
        same = (config.PROJECT_ROOT / path).read_bytes() == (DEMO_DIR / path).read_bytes()
        assert not same, name


# ------------------------------------------------------------------ app

@pytest.mark.parametrize("page", PAGES)
def test_every_page_runs_and_says_it_is_synthetic(demo, page):
    at = open_page(page)
    assert any("Synthetic demo" in w.value for w in at.warning)
    assert "Not a lending decision system" in text(at)


def test_demo_predictions_match_the_demo_model(demo):
    at = open_page("prediction")
    model = scoring.load_frozen_model()
    seen = []
    for name, profile in borrower.PROFILES.items():
        at.selectbox(key="profile").set_value(name).run()
        s = scoring.score(model, profile)
        assert {m.label: m.value for m in at.metric}["Probability of default"] == f"{s.probability:.1%}"
        assert s.base_log_odds + s.contributions["shap_value"].sum() == pytest.approx(
            s.log_odds, abs=1e-4)
        seen.append(s.probability)
    assert seen == sorted(seen)


def test_about_page_quotes_the_real_results_only_in_the_demo(demo):
    at = open_page("about")
    r = data.real_results()
    assert {m.label: m.value for m in at.metric}["ROC-AUC"] == f"{r['roc_auc']:.4f}"
    assert "Results on the real data" in [h.value for h in at.header]


def test_demo_portfolio_filters(demo):
    at = open_page("portfolio")
    at.multiselect(key="portfolio_grade").set_value(["A"]).run()
    expected = data.totals(data.filter_cube(data.load_table("cube"), grade=["A"]))
    assert {m.label: m.value for m in at.metric}["Total loans"] == f"{expected['loans']:,}"
