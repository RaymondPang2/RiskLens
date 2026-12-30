"""Phase 9: borrower inputs, frozen-model scoring, app data and its privacy rules."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from risklens import config
from risklens.dashboard.labels import FINAL, MODEL_LABELS
from risklens.evaluation.calibration import expit, logit
from risklens.preprocessing.pipeline import FeatureSet
from risklens.webapp import borrower, build, charts, data, scoring
from risklens.webapp.labels import FEATURE_LABELS, format_value, sub_grade_name

ROOT = config.PROJECT_ROOT
VALIDATION = config.PROCESSED_DATA_DIR / "validation.parquet"
needs_models = pytest.mark.skipif(not (config.MODEL_DIR / "final_model.joblib").exists(),
                                  reason="frozen models not installed")
DEFAULT = borrower.PROFILES[borrower.DEFAULT_PROFILE]


@pytest.fixture(scope="module")
def models():
    return {n: scoring.load_frozen_model(n) for n in (FINAL, scoring.INDEPENDENT)}


# ------------------------------------------------------------------ inputs

def test_profiles_are_complete_valid_and_consistent():
    ranges, rates = data.load_table("input_ranges"), data.load_table("sub_grade_rates")
    assert len(borrower.PROFILES) == 3
    for name, p in borrower.PROFILES.items():
        assert set(p) == set(borrower.BY_NAME), name
        assert borrower.errors(p) == [], name
        assert borrower.warnings(p, ranges, rates) == [], name


@pytest.mark.skipif(not VALIDATION.exists(), reason="Phase 3 datasets not built")
def test_no_profile_matches_a_real_loan():
    cols = ["loan_amnt", "annual_inc", "int_rate", "revol_bal", "total_acc", "fico_score"]
    for split in ("train", "validation", "test"):
        # only origination inputs are read, never an outcome
        real = pd.read_parquet(config.PROCESSED_DATA_DIR / f"{split}.parquet", columns=cols)
        for p in borrower.PROFILES.values():
            same = np.ones(len(real), dtype=bool)
            for c in cols:
                value = p[c] / 100 if c == "int_rate" else p[c]
                same &= np.isclose(real[c].astype("float64"), value, atol=1e-6)
            assert not same.any()


def test_inputs_cover_every_model_feature():
    fs = FeatureSet.from_json(config.MODEL_DIR / "feature_set.json") \
        if (config.MODEL_DIR / "feature_set.json").exists() else None
    X = borrower.model_features(DEFAULT)
    assert set(FEATURE_LABELS) <= set(X.columns)
    if fs:
        assert set(fs.all) == set(FEATURE_LABELS)
    assert X["term_months"].iloc[0] == 36


@pytest.mark.parametrize("change, message", [
    ({"annual_inc": None}, "required"), ({"annual_inc": 0}, "between"),
    ({"loan_amnt": 36_000}, "between"), ({"loan_amnt": 500}, "between"),
    ({"dti": 41.0}, "between"), ({"fico_score": 640}, "between"),
    ({"purpose": "wedding"}, "not a supported"), ({"sub_grade": "H1"}, "not a supported"),
    ({"int_rate": float("inf")}, "must be a number"), ({"open_acc": "many"}, "must be a number"),
    ({"open_acc": 30}, "cannot exceed"), ({"pub_rec_bankruptcies": 2}, "cannot exceed"),
    ({"term": 60}, "Unknown inputs")])
def test_invalid_inputs_are_refused(change, message):
    inputs = DEFAULT | change
    assert any(message in e for e in borrower.errors(inputs))
    with pytest.raises(ValueError):
        borrower.model_features(inputs)


def test_unusual_or_contradictory_inputs_are_flagged():
    ranges, rates = data.load_table("input_ranges"), data.load_table("sub_grade_rates")

    def flagged(**change):
        return " ".join(borrower.warnings(DEFAULT | change, ranges, rates))

    assert "outside the range" in flagged(annual_inc=900_000)
    assert "does not fit sub-grade A1" in flagged(sub_grade="A1")
    assert "delinquencies in the last 2 years" in flagged(delinq_2yrs=1)
    assert "imply" in flagged(revol_util=95.0)


def test_features_follow_the_phase3_formulas():
    X = borrower.model_features(DEFAULT).iloc[0]
    assert X["loan_to_income"] == pytest.approx(10_000 / 62_000)
    r = 0.1275 / 12
    payment = 10_000 * r / (1 - (1 + r) ** -36)
    assert X["installment"] == pytest.approx(payment, abs=0.01)
    assert X["dti_incl_loan"] == pytest.approx(0.185 + payment / (62_000 / 12), abs=1e-5)
    assert X["credit_history_months"] == 14 * 12
    assert X["dti_band"] == "dti_10_20" and X["sub_grade_num"] == 11
    assert X["ever_delinquent_flag"] == 1 and X["major_derog_flag"] == 0


# ------------------------------------------------------------------ scoring

@needs_models
def test_score_equals_the_frozen_pipeline_and_shap_adds_up(models):
    p = scoring.frozen_decisions()["calibration"]["params"]
    for inputs in borrower.PROFILES.values():
        for name, model in models.items():
            s = scoring.score(model, inputs)
            X = borrower.model_features(inputs)[scoring.feature_names(model)]
            assert s.probability == model.predict_proba(X)[0, 1]
            assert s.base_log_odds + s.contributions["shap_value"].sum() == pytest.approx(
                s.log_odds, abs=1e-4)
            assert expit(s.log_odds) == pytest.approx(s.uncalibrated, abs=1e-6)
            assert s.calibrated == (name == FINAL)
            if s.calibrated:
                assert s.probability == pytest.approx(float(expit(
                    p["intercept"] + p["slope"] * logit(s.uncalibrated))), abs=1e-9)
    order = [scoring.score(models[FINAL], borrower.PROFILES[n]).probability for n in (
        "Established homeowner", "Mid-career renter", "Stretched borrower")]
    assert order == sorted(order)


@needs_models
def test_blank_inputs_are_reported_with_the_training_median(models):
    blank = DEFAULT | {"mort_acc": None, "bc_util": None, "mths_since_last_delinq": None}
    s = scoring.score(models[FINAL], blank)
    t = scoring.imputed_inputs(models[FINAL], s.features).set_index("feature")["median"]
    # a blank delinquency date means "none on file" and is not an imputed input
    assert set(t.index) == {"mort_acc", "bc_util"}
    assert t["mort_acc"] >= 0 and 0 < t["bc_util"] < 1
    assert s.features["ever_delinquent_flag"].iloc[0] == 0


@needs_models
def test_changed_or_missing_model_files_are_refused(tmp_path):
    with pytest.raises(data.ArtifactError, match="not installed"):
        scoring.load_frozen_model(FINAL, tmp_path)
    (tmp_path / "final_model.joblib").write_bytes(b"something else")
    with pytest.raises(data.ArtifactError, match="not the frozen"):
        scoring.load_frozen_model(FINAL, tmp_path)
    with pytest.raises(data.ArtifactError, match="not one of the frozen"):
        scoring.load_frozen_model("other")


@pytest.mark.real_results
def test_risk_categories_use_the_phase7_bands():
    assert [scoring.risk_category(p) for p in (0, 0.0999, 0.10, 0.2, 0.3, 1.0)] == [
        "Lower", "Lower", "Moderate", "Elevated", "High", "High"]
    bands = data.load_table("pd_bands")
    t = scoring.category_table(bands)
    assert t["loans"].sum() == bands["loans"].sum() == 114_159
    assert t["defaults"].sum() == bands["defaults"].sum()
    assert t["loans"].iloc[0] == bands["loans"].iloc[:2].sum()
    assert t["observed_rate"].is_monotonic_increasing


@needs_models
@pytest.mark.integration
def test_app_scores_raw_validation_loans_like_the_frozen_model(engine, models):
    """Whole path on real raw values: app inputs -> features -> probability."""
    if not VALIDATION.exists():
        pytest.skip("Phase 3 datasets not built")
    from risklens.analytics.sql import run_sql

    val = pd.read_parquet(VALIDATION).sample(400, random_state=7).set_index("id")
    names = [f.name for f in borrower.FIELDS if f.name not in ("fico_score", "credit_history_years")]
    ids = ", ".join(str(int(i)) for i in val.index)
    raw = run_sql(engine, f"SELECT id, {', '.join(names)}, fico_range_low, fico_range_high "
                          f"FROM loans WHERE id IN ({ids})")
    assert len(raw) == len(val)
    model, rows, keep = models[FINAL], [], []
    for r in raw.to_dict("records"):
        i = r.pop("id")
        inputs = {k: (None if pd.isna(v) else v) for k, v in r.items()}
        inputs["fico_score"] = (inputs.pop("fico_range_low") + inputs.pop("fico_range_high")) / 2
        inputs["credit_history_years"] = val.loc[type(val.index[0])(i), "credit_history_months"] / 12
        if borrower.errors(inputs):
            continue
        rows.append(borrower.model_features(inputs))
        keep.append(type(val.index[0])(i))
    assert len(rows) > 370  # nearly every loan is inside the app's limits
    X = pd.concat(rows)[scoring.feature_names(model)]
    expected = model.predict_proba(val.loc[keep, scoring.feature_names(model)])[:, 1]
    gap = np.abs(model.predict_proba(X)[:, 1] - expected)
    # The app computes the monthly payment, rounded up like LendingClub's. On all 80,176 validation
    # loans, 23 recorded payments still differ, and only 5 estimates change (by 0.0029 at most).
    assert (gap > 1e-6).mean() < 0.005 and gap.max() < 0.01


def test_payment_is_rounded_up_to_the_cent():
    inputs = DEFAULT | {"loan_amnt": 10_000, "int_rate": 13.56}
    assert borrower.monthly_payment(inputs) == 339.65  # exact value 339.6468...
    exact = 10_000 * (r := 0.1275 / 12) / (1 - (1 + r) ** -36)
    paid = borrower.monthly_payment(DEFAULT)
    assert 0 <= paid - exact < 0.01


# ------------------------------------------------------------------ tables

def test_every_table_loads_and_has_no_loan_records():
    tables = {n: data.load_table(n) for n in data.TABLES}
    assert all(len(t) for t in tables.values())
    build.check_privacy({n: t for n, t in tables.items()
                         if data.TABLES[n].startswith("app/data/")})
    assert not any("local_profiles" in p for p in data.TABLES.values())
    with pytest.raises(ValueError):
        build.check_privacy({"x": pd.DataFrame({"loans": [9]})})
    with pytest.raises(ValueError):
        build.check_privacy({"x": pd.DataFrame({"id": [1], "loans": [90]})})


def test_missing_and_broken_tables_raise_a_clear_error(tmp_path):
    with pytest.raises(data.ArtifactError, match="missing"):
        data.load_table("cube", tmp_path)
    (tmp_path / "app" / "data").mkdir(parents=True)
    (tmp_path / data.TABLES["cube"]).write_text("")
    with pytest.raises(data.ArtifactError, match="cannot be read"):
        data.load_table("cube", tmp_path)
    with pytest.raises(data.ArtifactError):
        data.manifest(tmp_path)


@pytest.mark.real_results
def test_cube_matches_phase4_reports():
    cube, k = data.load_table("cube"), data.load_table("kpis").iloc[0]
    t = data.totals(cube)
    assert (t["loans"], t["mature_loans"], t["defaults"]) == (
        k.total_loans, k.eligible_loans, k.eligible_defaults)
    assert t["amount"] == pytest.approx(k.total_originated_amount, rel=1e-9)
    assert t["default_rate"] == pytest.approx(k.eligible_default_rate, abs=1e-9)
    grade = pd.read_csv(ROOT / "reports/analytics/06_default_by_grade.csv")
    g = data.by_group(cube, "grade")
    for a, b in (("loans", "loans"), ("mature_loans", "eligible_loans"), ("defaults", "defaults")):
        assert g[a].tolist() == grade[b].tolist()
    np.testing.assert_allclose(g["ci_low"], grade["default_rate_ci_low"], atol=1e-8)
    v = pd.read_csv(ROOT / "reports/analytics/14_vintage_default_rates.csv")
    v = v[(v["issue_year"] > 2009) & (v["eligible_loans"] > 0)]
    mine = data.by_group(cube, ["issue_year", "term_months"])
    mine = mine[mine["issue_year"].ne("2007-09") & (mine["mature_loans"] > 0)]
    assert mine["defaults"].tolist() == v.sort_values(["issue_year", "term_months"])[
        "defaults"].tolist()


@pytest.mark.real_results
def test_risk_bands_match_phase4_reports():
    bands = data.load_table("risk_bands")
    whole = bands[bands["scope"] == "all"]
    for dimension, file, key in (("income", "09_default_by_income_band", "income_band"),
                                 ("dti", "10_default_by_dti_band", "dti_band"),
                                 ("purpose", "08_default_by_purpose", "purpose"),
                                 ("grade", "06_default_by_grade", "grade")):
        ref = pd.read_csv(ROOT / f"reports/analytics/{file}.csv").set_index(key)
        mine = whole[whole["dimension"] == dimension].set_index("segment")
        assert len(mine) >= 6
        assert (mine["defaults"] == ref.loc[mine.index, "defaults"]).all()
        assert (mine["loans"] == ref.loc[mine.index, "eligible_loans"]).all()
        np.testing.assert_allclose(mine["ci_high"], ref.loc[mine.index, "default_rate_ci_high"],
                                   atol=1e-8)
    terms = bands[bands["scope"].isin(["36", "60"]) & (bands["dimension"] == "loan_to_income")]
    lti = whole[whole["dimension"] == "loan_to_income"]
    assert terms["loans"].sum() == lti["loans"].sum()


@pytest.mark.integration
def test_filtered_cube_matches_the_database(engine):
    from risklens.analytics.sql import run_sql

    db = run_sql(engine, "SELECT count(*) n, sum(loan_amnt)::float8 a, count(default_flag) m, "
                         "sum(default_flag) d FROM loan_base WHERE issue_year IN (2012, 2013) AND "
                         "grade IN ('B', 'C') AND term_months = 60 AND purpose = 'credit_card'")
    t = data.totals(data.filter_cube(
        data.load_table("cube"), issue_year=["2012", "2013"], grade=["B", "C"], term_months=[60],
        purpose=["credit_card"]))
    r = db.iloc[0]
    assert (t["loans"], t["amount"], t["mature_loans"], t["defaults"]) == (r.n, r.a, r.m, r.d)


def test_pooling_keeps_totals_and_hides_small_groups():
    raw = pd.DataFrame({"issue_year": "2012", "grade": "G", "term_months": 36,
                        "purpose": ["car", "house", "other", "medical"], "loans": [3, 4, 12, 50],
                        "amount": [1.0, 2.0, 3.0, 4.0], "mature_loans": [3, 4, 12, 50],
                        "defaults": [1, 0, 5, 9]})
    out = build.pool_small_groups(raw)
    assert set(out["purpose"]) == {"medical", data.POOLED}
    assert out[["loans", "amount", "defaults"]].sum().tolist() == [69, 10, 15]
    build.check_privacy({"cube": out})


def test_empty_selection_gives_no_rate():
    t = data.totals(data.load_table("cube").head(0))
    assert t["loans"] == 0 and np.isnan(t["default_rate"]) and np.isnan(t["avg_amount"])
    with pytest.raises(KeyError):
        data.filter_cube(data.load_table("cube"), state=["CA"])


@pytest.mark.real_results
def test_model_results_match_phase7():
    m = data.frozen_metrics()
    assert (round(m.roc_auc, 4), round(m.pr_auc, 4), round(m.brier, 4)) == (0.7082, 0.2888, 0.1173)
    assert (round(m.recall, 3), round(m.precision, 3), int(m.loans)) == (0.619, 0.252, 114_159)
    assert data.comparison().label.tolist() == list(MODEL_LABELS.values())
    curves = data.load_table("curves")
    auc = data.comparison().set_index("model")["roc_auc"]
    for name, d in curves[curves["curve"] == "roc"].groupby("model"):
        # trapezoids on a 1% grid of a concave curve lose a little area
        assert np.trapezoid(d["y"], d["x"]) == pytest.approx(auc[name], abs=1e-3)
        assert d["y"].is_monotonic_increasing
    manifest = data.manifest()
    assert manifest["final_model_sha256"] == scoring.frozen_decisions()[
        "artifacts_sha256"]["final_model.joblib"]


@pytest.mark.real_results
def test_shap_tables_agree_with_phase7():
    dep, dist = data.load_table("shap_dependence"), data.load_table("shap_distribution")
    assert set(dep["model"]) == {"full", "independent"}
    sub_grade = dep[(dep["model"] == "full") & (dep["feature"] == "sub_grade_num")]
    assert sub_grade["mean_shap"].iloc[-1] > 0 > sub_grade["mean_shap"].iloc[0]
    levels = pd.read_csv(ROOT / "reports/explainability/shap_categories.csv")
    mine = dep[(dep["model"] == "full") & (dep["feature"] == "purpose")].set_index("category")
    ref = levels[(levels["feature"] == "purpose") & (levels["loans"] >= 10)].set_index("level")
    np.testing.assert_allclose(mine["mean_shap"], ref.loc[mine.index, "mean_shap"], atol=1e-8)
    assert "sub_grade_num" not in set(dep.loc[dep["model"] == "independent", "feature"])
    assert (dist["loans"] >= 10).all()


# ------------------------------------------------------------------ display and deployment

def test_formats():
    assert sub_grade_name(1) == "A1" and sub_grade_name(35) == "G5"
    assert format_value("int_rate", np.float32(0.1275)) == "12.75%"
    assert format_value("annual_inc", 62_000) == "$62,000"
    assert format_value("has_recent_inquiry", 1) == "yes"
    assert format_value("bc_util", float("nan")) == "not provided"
    assert format_value("purpose", "credit_card") == "Credit card refinancing"


@needs_models
def test_waterfall_ends_at_the_model_output(models):
    s = scoring.score(models[FINAL], DEFAULT)
    bars, ends = charts.waterfall(s.contributions, s.base_log_odds).data
    assert bars.base[0] == pytest.approx(s.base_log_odds)
    assert bars.base[-1] + bars.x[-1] == pytest.approx(s.log_odds, abs=1e-4)
    assert ends.x[1] == pytest.approx(s.log_odds, abs=1e-4)


def test_app_needs_no_database_packages():
    """Everything the app imports works with the database and statistics packages absent."""
    code = ("import sys\n"
            "for m in ('sqlalchemy', 'psycopg2', 'statsmodels', 'matplotlib', 'seaborn'):\n"
            "    sys.modules[m] = None\n"
            "from risklens.webapp import borrower, charts, data, scoring, ui\n"
            "from risklens.statistics import MATERIAL_RATE_DIFF\n"
            "assert 'risklens.db' not in sys.modules\n"
            "[data.load_table(n) for n in data.TABLES]\n")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT, timeout=120)


def test_deployment_requirements_are_pinned_to_the_tested_versions():
    from importlib.metadata import version

    lines = [x.split("#")[0].strip() for x in (ROOT / "app/requirements.txt").read_text(
        encoding="utf-8").splitlines()]
    pins = dict(x.split("==") for x in lines if x)
    assert {"streamlit", "xgboost", "scikit-learn", "shap", "plotly"} <= set(pins)
    assert {p: version(p) for p in pins} == pins
    assert not {"sqlalchemy", "psycopg2-binary"} & {p.lower() for p in pins}


def test_committed_app_files_hold_no_credentials_or_ids():
    env = ROOT / ".env"
    secrets = []
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if "PASSWORD" in key and len(value.strip()) > 3:
                secrets.append(value.strip().strip("\"'"))
    files = [p for d in ("app", ".streamlit") for p in (ROOT / d).rglob("*")
             if p.is_file() and p.suffix != ".pyc"]
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert not any(s in text for s in secrets), p.name
        assert "get_engine" not in text and "local_profiles" not in text, p.name
    assert json.loads((config.APP_ROOT / "app/data/manifest.json").read_text())["min_loans_per_group"] >= 10
