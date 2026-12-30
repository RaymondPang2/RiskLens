"""Phase 7 explanations: additivity, column-to-feature mapping, importance
measures, profile selection. Saved-result tests are skipped until
``scripts/evaluate_model.py`` has been run."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from risklens import config
from risklens.evaluation.calibration import CalibratedPipeline, PlattCalibrator, expit
from risklens.explainability import importance as imp
from risklens.explainability import shap_values as sv
from risklens.modeling.data import make_feature_set
from risklens.modeling.models import build_pipeline
from risklens.preprocessing.pipeline import FeatureSet
from risklens.webapp import borrower

FS = FeatureSet(numeric=["x", "noise"], log_numeric=["amount"], binary=["flag"],
                categorical=["cat", "cat_b"])


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 4000
    X = pd.DataFrame({"x": rng.normal(size=n), "noise": rng.normal(size=n),
                      "amount": rng.lognormal(9, 0.5, n), "flag": rng.integers(0, 2, n),
                      "cat": rng.choice(["a", "b", "c"], n), "cat_b": rng.choice(["u", "v"], n)})
    y = pd.Series((rng.uniform(size=n) < expit(-2 + 1.2 * X.x + 0.8 * (X.cat == "c"))).astype(int))
    X.loc[::20, "x"] = np.nan
    return X, y


@pytest.fixture(scope="module")
def models(data):
    params = {"xgboost": {"model__n_estimators": 60}, "tree": {"model__max_depth": 4},
              "forest": {"model__n_estimators": 10, "model__max_depth": 4}, "logreg": None}
    return {m: build_pipeline(m, FS, p).fit(*data) for m, p in params.items()}


def test_source_feature_mapping():
    f = ["x", "cat", "cat_b"]
    assert sv.source_feature("num__x", f) == "x"
    assert sv.source_feature("num__missingindicator_x", f) == "x"
    assert sv.source_feature("cat__cat_a", f) == "cat"
    assert sv.source_feature("cat__cat_b_u", f) == "cat_b"  # longest match wins
    assert sv.source_feature("cat__cat_infrequent_sklearn", f) == "cat"
    with pytest.raises(ValueError):
        sv.source_feature("num__other", f)


@pytest.mark.parametrize("name", ["xgboost", "logreg", "tree", "forest"])
def test_shap_values_add_up_to_the_model_output(models, data, name):
    X, _ = data
    pipe, sample = models[name], X.head(300)
    ex = sv.explain(pipe, sample, X.sample(200, random_state=0) if name == "logreg" else None)
    assert ex.additivity_error() < 1e-4
    assert list(ex.values.columns) == FS.all
    p = pipe.predict_proba(sample)[:, 1]
    np.testing.assert_allclose(expit(ex.output) if ex.space == "log-odds" else ex.output, p, atol=1e-5)
    assert ex.importance().index[0] == "x" and ex.importance()["x"] > 5 * ex.importance()["noise"]


def test_interventional_background_agrees_on_the_main_driver(models, data):
    X, _ = data
    ex = sv.explain(models["xgboost"], X.head(200), X.sample(150, random_state=1))
    assert ex.additivity_error() < 1e-4 and ex.importance().index[0] == "x"
    with pytest.raises(ValueError, match="background"):
        sv.explain(models["logreg"], X.head(5))


def test_calibrated_pipeline_is_explained_through_its_base_model(models, data):
    X, y = data
    base = models["xgboost"]
    p = base.predict_proba(X)[:, 1]
    c = PlattCalibrator().fit(p, y)
    wrapped = CalibratedPipeline(base, c)
    np.testing.assert_allclose(wrapped.predict_proba(X)[:, 1], c.transform(p))
    np.testing.assert_allclose(wrapped.predict_proba(X).sum(axis=1), 1)
    a, b = sv.explain(wrapped, X.head(50)), sv.explain(base, X.head(50))
    pd.testing.assert_frame_equal(a.values, b.values)
    # Platt scaling is linear in the log-odds, so it only rescales the explanation
    margin = c.intercept_ + c.slope_ * a.output
    np.testing.assert_allclose(expit(margin), wrapped.predict_proba(X.head(50))[:, 1], atol=1e-6)


def test_direction_and_category_tables(models, data):
    X, _ = data
    ex = sv.explain(models["xgboost"], X.head(2000))
    d = sv.direction_table(ex).set_index("feature")
    assert d.loc["x", "spearman_value_vs_shap"] > 0.9
    assert d.loc["x", "mean_shap_lowest_bin"] < 0 < d.loc["x", "mean_shap_highest_bin"]
    assert sv.category_table(ex, "cat").level.iloc[0] == "c"


def test_contributions_add_up(models, data):
    X, _ = data
    ex = sv.explain(models["xgboost"], X.head(500))
    p = models["xgboost"].predict_proba(X.head(500))[:, 1]
    riskiest = int(p.argmax())
    t = sv.contribution_table(ex, riskiest)
    assert t.shap_value.abs().is_monotonic_decreasing
    assert expit(t.running_output.iloc[-1]) == pytest.approx(p[riskiest], abs=1e-5)


def test_gain_permutation_and_concepts(models, data):
    X, y = data
    gain = imp.gain_importance(models["xgboost"])
    assert gain.sum() == pytest.approx(1) and gain.index[0] == "x"
    with pytest.raises(TypeError):
        imp.gain_importance(models["logreg"])
    groups = {"x": ("x",), "noise": ("noise",), "absent": ("zzz",)}
    a = imp.permutation_importance(models["xgboost"], X, y, groups, seed=1)
    pd.testing.assert_frame_equal(a, imp.permutation_importance(models["xgboost"], X, y, groups, seed=1))
    assert list(a.name) == ["x", "noise"] and a.auc_drop[0] > 0.1
    total = imp.concept_shap(sv.explain(models["xgboost"], X.head(100)))
    assert total.share.sum() == pytest.approx(1)


def test_concept_groups_are_disjoint_model_inputs():
    if not (config.MODEL_DIR / "feature_set.json").exists():
        pytest.skip("run scripts/build_features.py first")
    cols = [c for group in imp.CONCEPTS.values() for c in group]
    assert len(cols) == len(set(cols)) and set(cols) <= set(make_feature_set("full").all)


EXP = config.PROJECT_ROOT / "reports" / "explainability"


def test_saved_explanations_are_additive_and_consistent():
    if not (EXP / "manifest.json").exists():
        pytest.skip("run scripts/evaluate_model.py first")
    if not (config.MODEL_DIR / "feature_set.json").exists():
        pytest.skip("run scripts/build_features.py first")
    checks = pd.read_csv(EXP / "shap_checks.csv").set_index("check").value
    assert (checks[checks.index.str.startswith("additivity")] < 1e-3).all()
    prof = pd.read_csv(EXP / "local_profiles.csv")
    for _, g in prof.groupby("profile"):
        assert g.base_value.iloc[0] + g.shap_value.sum() == pytest.approx(g.model_output.iloc[0], abs=1e-3)
    # the published examples are the invented borrowers, never loans from the data
    invented = [f"{p['annual_inc']:.6g}" for p in borrower.PROFILES.values()]
    assert prof[prof.feature == "annual_inc"].value.astype(float).map("{:.6g}".format).tolist() == invented
    top = pd.read_csv(EXP / "shap_importance_full.csv")
    assert set(top.feature) == set(make_feature_set("full").all)
