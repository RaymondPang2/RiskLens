"""Phase 9: run every Streamlit page and use its controls."""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from risklens import config
from risklens.webapp import borrower, data, scoring

APP = str(config.PROJECT_ROOT / "app" / "streamlit_app.py")
PAGES = ("portfolio", "risk", "prediction", "performance", "explainability", "about")
MODEL_PAGES = ("prediction", "explainability")
has_models = (config.MODEL_DIR / "final_model.joblib").exists()
needs_models = pytest.mark.skipif(not has_models, reason="frozen models not installed")


def open_page(name: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    return at if name == "portfolio" else at.switch_page(f"views/{name}.py").run()


def ok(at: AppTest) -> AppTest:
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    return at


def cards(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def text(at: AppTest) -> str:
    return " ".join(x.value for x in [*at.markdown, *at.caption, *at.info, *at.warning])


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    if page in MODEL_PAGES and not has_models:
        pytest.skip("frozen models not installed")
    at = ok(open_page(page))
    assert len(at.title) == 1
    assert "Not a lending decision system" in text(at)


@pytest.mark.real_results
def test_portfolio_filters_reset_and_empty_states():
    at = ok(open_page("portfolio"))
    assert cards(at) == {"Total loans": "2,260,668", "Amount originated": "$34.02bn",
                         "Average loan": "$15,047", "Default rate (mature)": "14.60%",
                         "Mature share": "25.3%"}
    at.multiselect(key="portfolio_grade").set_value(["A"]).run()
    expected = data.totals(data.filter_cube(data.load_table("cube"), grade=["A"]))
    assert cards(ok(at))["Total loans"] == f"{expected['loans']:,}"
    assert cards(at)["Default rate (mature)"] == f"{expected['default_rate']:.2%}"
    # recent loans have volume but no default rate
    at.multiselect(key="portfolio_issue_year").set_value(["2018"]).run()
    assert cards(ok(at))["Default rate (mature)"] == "n/a"
    assert "No loan in this selection has matured" in text(at)
    at.multiselect(key="portfolio_issue_year").set_value(["2007-09"])
    at.multiselect(key="portfolio_term_months").set_value([60]).run()  # not offered then
    assert "No loans match" in text(ok(at))
    next(b for b in at.button if b.label == "Reset filters").click().run()
    assert cards(ok(at))["Total loans"] == "2,260,668"
    at.toggle(key="portfolio_monthly").set_value(True).run()
    ok(at)


@pytest.mark.real_results
def test_risk_page_controls():
    at = ok(open_page("risk"))
    assert "572,922 loans, 14.6% defaulted" in text(at)
    at.segmented_control(key="risk_scope").set_value("60").run()
    v = data.load_table("cube").query("term_months == 60")
    assert f"{v.mature_loans.sum():,} loans" in text(ok(at))
    for factor in ("dti", "loan_to_income", "revol_util", "purpose"):
        ok(at.selectbox(key="risk_factor").set_value(factor).run())


@needs_models
def test_prediction_profiles_edits_and_reset():
    at = ok(open_page("prediction"))
    model = scoring.load_frozen_model()

    def expected(inputs):
        return f"{scoring.score(model, inputs).probability:.1%}"

    for name, profile in borrower.PROFILES.items():
        at.selectbox(key="profile").set_value(name).run()
        assert cards(ok(at))["Probability of default"] == expected(profile)
    at.number_input(key="input_annual_inc").set_value(90_000)
    at.selectbox(key="input_purpose").set_value("credit_card").run()
    changed = profile | {"annual_inc": 90_000, "purpose": "credit_card"}
    assert cards(ok(at))["Probability of default"] == expected(changed)
    # the entries survive a visit to another page
    at.switch_page("views/about.py").run()
    at.switch_page("views/prediction.py").run()
    assert cards(ok(at))["Probability of default"] == expected(changed)
    next(b for b in at.button if b.label == "Reset to profile").click().run()
    assert cards(ok(at))["Probability of default"] == expected(profile)
    page = text(at).lower()
    assert "fixed at 36 months" in page
    assert "approved for" not in page and "we recommend" not in page


@needs_models
def test_prediction_handles_invalid_and_blank_inputs():
    at = ok(open_page("prediction"))
    at.number_input(key="input_annual_inc").set_value(None).run()
    assert not at.exception and "Annual income is required" in at.error[0].value
    assert not at.metric  # no estimate without the required inputs
    at.number_input(key="input_annual_inc").set_value(62_000)
    at.number_input(key="input_open_acc").set_value(40).run()
    assert "cannot exceed" in at.error[0].value
    at.number_input(key="input_open_acc").set_value(11)
    at.number_input(key="input_mort_acc").set_value(None).run()
    ok(at)
    assert any("1 model input is missing" in w.value for w in at.warning)


def test_prediction_refuses_out_of_range_values_with_a_reason():
    """The browser must not hold back such a value and leave the old estimate on screen."""
    at = open_page("prediction")
    at.number_input(key="input_fico_score").set_value(600).run()
    assert "FICO score must be between 660 and 850" in at.error[0].value
    assert not at.metric
    assert not any(n.proto.has_min or n.proto.has_max for n in at.number_input)


@pytest.mark.real_results
def test_performance_page_shows_phase7_and_other_thresholds():
    at = ok(open_page("performance"))
    m = data.frozen_metrics()
    assert cards(at) == {"ROC-AUC": f"{m.roc_auc:.4f}", "Precision-recall AUC": f"{m.pr_auc:.4f}",
                         "Brier score": f"{m.brier:.4f}", "Recall": f"{m.recall:.1%}",
                         "Precision": f"{m.precision:.1%}", "Test loans": "114,159"}
    assert cards(at)["ROC-AUC"] == "0.7082" and cards(at)["Recall"] == "61.9%"
    at.segmented_control(key="perf_threshold").set_value("0.5").run()
    assert "Recall 0.6%" in text(ok(at))
    for metric in ("pr_auc", "brier", "log_loss"):
        ok(at.selectbox(key="perf_metric").set_value(metric).run())
    for segment in ("income", "loan_amount", "purpose", "issue_month"):
        ok(at.selectbox(key="perf_segment").set_value(segment).run())


@needs_models
def test_explainability_page_controls():
    at = ok(open_page("explainability"))
    for feature in ("purpose", "annual_inc", "int_rate"):
        ok(at.selectbox(key="xai_feature").set_value(feature).run())
    # interest rate does not exist in the second model, so the page falls back to another input
    at.segmented_control(key="xai_model").set_value("independent").run()
    assert ok(at).selectbox(key="xai_feature").value != "int_rate"
    for name in borrower.PROFILES:
        ok(at.segmented_control(key="xai_profile").set_value(name).run())
    assert "not** 0.7 percentage points" in text(at)


@pytest.mark.real_results
def test_missing_files_give_a_plain_message(monkeypatch, tmp_path):
    import streamlit as st

    st.cache_data.clear()
    st.cache_resource.clear()
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path)
    try:
        at = open_page("prediction")
        assert not at.exception and "is not installed" in at.error[0].value
        monkeypatch.setitem(data.TABLES, "cube", "app/data/none.csv")
        st.cache_data.clear()
        at = open_page("portfolio")
        assert not at.exception and "missing" in at.error[0].value
    finally:
        st.cache_data.clear()
        st.cache_resource.clear()
