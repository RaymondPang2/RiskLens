"""Phase 6 modelling: data guards, feature sets, chronological CV, pipelines,
class-imbalance handling, tuning, metrics, selection and persistence.

Most tests use small synthetic data with a known signal. Tests at the end
check the saved artifacts against the real validation split and are skipped
until ``scripts/train_models.py`` has been run.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import cross_validate

from risklens import config
from risklens.evaluation.metrics import (
    calibration_table,
    paired_bootstrap_diff,
    probability_metrics,
    rank_threshold,
    threshold_metrics,
)
from risklens.modeling import cv
from risklens.modeling.data import (
    LENDINGCLUB_RISK_FEATURES,
    ModelData,
    check_feature_consistency,
    check_feature_set,
    lendingclub_derived,
    load_split,
    make_feature_set,
    phase3_feature_set,
)
from risklens.modeling.imbalance import (
    UnderSampledClassifier,
    scale_pos_weight,
    undersample_indices,
)
from risklens.modeling.models import MODEL_NAMES, SPECS, build_pipeline
from risklens.modeling.persistence import load_model, save_model
from risklens.modeling.selection import select_candidate
from risklens.modeling.training import config_id, fit_and_evaluate
from risklens.modeling.tuning import tune, tune_with_checkpoint
from risklens.preprocessing.pipeline import FeatureSet

FS = FeatureSet(numeric=["x"], log_numeric=["amount"], binary=["flag"], categorical=["cat"])
SRC = config.PROJECT_ROOT / "src" / "risklens" / "modeling"


def _synthetic(n=3000, seed=0, start="2013-01-01", months=24):
    """Loans with a known logistic signal in x, flag and cat; about 15% defaults."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "x": rng.normal(0, 1, n),
        "amount": rng.lognormal(9, 0.8, n),
        "flag": rng.integers(0, 2, n),
        "cat": rng.choice(["a", "b", "c"], n),
        "issue_d": pd.to_datetime(start) + pd.to_timedelta(
            np.sort(rng.integers(0, months, n)) * 30.5, unit="D"),
    })
    df["issue_d"] = df["issue_d"].dt.to_period("M").dt.to_timestamp()
    logit = -2.0 + 1.0 * df.x + 0.6 * df.flag + 0.5 * (df.cat == "c")
    df["default"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    df.loc[df.sample(frac=0.05, random_state=seed).index, "x"] = np.nan
    return df


def _model_data(n=3000):
    tr, va = _synthetic(n, 0), _synthetic(n // 3, 1, start="2015-01-01", months=4)
    return ModelData("full", "all", FS, tr[FS.all], tr["default"], tr["issue_d"],
                     va[FS.all], va["default"])


# --------------------------------------------------------------- data guards

def test_load_split_refuses_test_split(tmp_path):
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "test.parquet")
    with pytest.raises(PermissionError, match="Phase 7"):
        load_split("test", tmp_path)


def test_load_split_checks_issue_window_and_outcome(tmp_path):
    ok = pd.DataFrame({"issue_d": pd.to_datetime(["2015-01-01", "2015-04-01"]),
                       "default": [0, 1]})
    ok.to_parquet(tmp_path / "validation.parquet")
    assert len(load_split("validation", tmp_path)) == 2
    late = ok.assign(issue_d=pd.to_datetime(["2015-01-01", "2015-05-01"]))
    late.to_parquet(tmp_path / "validation.parquet")
    with pytest.raises(ValueError, match="outside"):
        load_split("validation", tmp_path)
    ok.assign(default=[0.0, np.nan]).to_parquet(tmp_path / "validation.parquet")
    with pytest.raises(ValueError, match="final outcome"):
        load_split("validation", tmp_path)


def test_modeling_code_never_names_the_test_file():
    files = list(SRC.glob("*.py")) + [config.PROJECT_ROOT / "scripts" / "train_models.py"]
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert "test.parquet" not in text, f.name
        if f.name != "data.py":
            assert "read_parquet" not in text, f"{f.name} must read data through load_split"


# --------------------------------------------------------------- feature sets

BASE = FeatureSet(
    numeric=["loan_amnt", "int_rate", "installment", "dti", "sub_grade_num", "fico_score",
             "term_months", "loan_to_income", "installment_to_income", "dti_incl_loan"],
    log_numeric=["annual_inc"], binary=["has_recent_inquiry"],
    categorical=["purpose", "dti_band"])


def test_lendingclub_derived_follows_engineered_inputs():
    derived = set(lendingclub_derived(BASE.all))
    # installment_to_income uses installment; dti_incl_loan uses installment_to_income
    assert derived == {"int_rate", "sub_grade_num", "installment", "installment_to_income",
                       "dti_incl_loan"}
    assert "loan_to_income" not in derived and "dti_band" not in derived


def test_independent_and_36_month_feature_sets():
    full = make_feature_set("full", base=BASE)
    ind = make_feature_set("independent", base=BASE)
    assert full.all == BASE.all
    assert not set(ind.all) & set(lendingclub_derived(BASE.all))
    assert set(ind.all) == set(BASE.all) - set(lendingclub_derived(BASE.all))
    t36 = make_feature_set("independent", "36", base=BASE)
    assert "term_months" not in t36.all and "term_months" in ind.all
    with pytest.raises(ValueError):
        make_feature_set("other", base=BASE)


@pytest.mark.parametrize("bad", ["grade", "sub_grade", "addr_state", "zip_code", "out_prncp",
                                 "total_pymnt", "default", "issue_d"])
def test_check_feature_set_rejects_disallowed_inputs(bad):
    with pytest.raises(ValueError, match="not allowed"):
        check_feature_set(FeatureSet(numeric=["loan_amnt", bad]))


def test_saved_phase3_feature_set_split_into_full_and_independent():
    if not (config.MODEL_DIR / "feature_set.json").exists():
        pytest.skip("run scripts/build_features.py first")
    base = phase3_feature_set()
    full, ind = make_feature_set("full"), make_feature_set("independent")
    assert full.all == base.all and len(full.all) == 76
    assert set(full.all) - set(ind.all) == {"int_rate", "sub_grade_num", "installment",
                                             "installment_to_income", "dti_incl_loan"}
    assert not set(ind.all) & set(LENDINGCLUB_RISK_FEATURES)


def test_feature_consistency_detects_problems():
    tr, va = _synthetic(200, 0), _synthetic(100, 1)
    info = check_feature_consistency(tr, va.assign(cat=va.cat.replace("c", "new")), FS)
    assert info["unseen_categories"] == {"cat": ["new"]}
    with pytest.raises(ValueError, match="missing"):
        check_feature_consistency(tr, va.drop(columns="x"), FS)
    with pytest.raises(ValueError, match="dtype"):
        check_feature_consistency(tr, va.assign(flag=va.flag.astype(float)), FS)


# --------------------------------------------------------------- chronological CV

def test_chronological_folds_train_strictly_before_validation():
    df = _synthetic(2000)
    blocks = (("2014-01", "2014-04"), ("2014-05", "2014-08"), ("2014-09", "2014-12"))
    folds = cv.chronological_folds(df.issue_d, blocks)
    assert len(folds) == 3
    previous_train = 0
    for (tr, va), (first, last) in zip(folds, blocks):
        assert not set(tr) & set(va)
        assert df.issue_d.iloc[tr].max() < df.issue_d.iloc[va].min()
        assert df.issue_d.iloc[va].min() >= pd.Timestamp(first)
        assert df.issue_d.iloc[va].max() <= pd.Period(last, "M").to_timestamp()
        assert len(tr) > previous_train  # expanding window
        previous_train = len(tr)
    table = cv.describe_folds(folds, df.issue_d, df["default"])
    assert list(table.validation_first) == ["2014-01", "2014-05", "2014-09"]


def test_chronological_folds_reject_bad_blocks():
    df = _synthetic(500)
    with pytest.raises(ValueError):
        cv.chronological_folds(df.issue_d, (("2014-05", "2014-08"), ("2014-01", "2014-04")))
    with pytest.raises(ValueError):
        cv.chronological_folds(df.issue_d, (("2020-01", "2020-04"),))


def test_preprocessing_is_refitted_inside_each_fold():
    df = _synthetic(2000)
    folds = cv.chronological_folds(df.issue_d)
    out = cross_validate(build_pipeline("logreg", FS), df[FS.all], df["default"], cv=folds,
                         scoring="roc_auc", return_estimator=True)
    for est, (tr, _) in zip(out["estimator"], folds):
        num = est.named_steps["preprocess"].named_transformers_["num"]
        clipped = num.named_steps["winsorize"].transform(df[["x"]].iloc[tr])
        assert num.named_steps["impute"].statistics_[0] == pytest.approx(np.nanmedian(clipped))
    medians = [e.named_steps["preprocess"].named_transformers_["num"]
               .named_steps["impute"].statistics_[0] for e in out["estimator"]]
    assert len(set(np.round(medians, 12))) == len(folds)  # each fold learned its own


# --------------------------------------------------------------- pipelines

@pytest.mark.parametrize("model", MODEL_NAMES)
def test_each_model_learns_the_signal(model):
    d = _model_data()
    params = {"forest": {"model__n_estimators": 50, "model__min_samples_leaf": 20},
              "xgboost": {"model__n_estimators": 50},
              # an unpruned tree memorizes the sample; depth and leaf size are tuned in practice
              "tree": {"model__max_depth": 4, "model__min_samples_leaf": 50}}.get(model)
    pipe = build_pipeline(model, FS, params).fit(d.X_train, d.y_train)
    p = pipe.predict_proba(d.X_val)[:, 1]
    assert p.shape == (len(d.X_val),) and np.all((p >= 0) & (p <= 1))
    assert roc_auc_score(d.y_val, p) > 0.65


def test_dummy_has_no_discrimination():
    d = _model_data()
    p = build_pipeline("dummy", FS).fit(d.X_train, d.y_train).predict_proba(d.X_val)[:, 1]
    assert np.allclose(p, d.y_train.mean())
    assert roc_auc_score(d.y_val, p) == 0.5


def test_linear_model_is_scaled_and_trees_are_not():
    assert "scale" in build_pipeline("logreg", FS).named_steps["preprocess"] \
        .transformers[0][1].named_steps
    for model in ("tree", "forest", "xgboost"):
        assert "scale" not in build_pipeline(model, FS).named_steps["preprocess"] \
            .transformers[0][1].named_steps


def test_every_spec_is_documented():
    for name in ("dummy", *MODEL_NAMES):
        s = SPECS[name]
        for text in (s.methodology, s.hyperparameters, s.advantages, s.disadvantages,
                     s.suitability):
            assert len(text) > 10, name
    for name in MODEL_NAMES:
        assert SPECS[name].param_distributions and SPECS[name].n_iter > 0


# --------------------------------------------------------------- class imbalance

def test_class_weight_settings():
    y = pd.Series([0] * 85 + [1] * 15)
    assert scale_pos_weight(y) == pytest.approx(85 / 15)
    xgb = build_pipeline("xgboost", FS, imbalance="class_weight", y=y)
    assert xgb.named_steps["model"].scale_pos_weight == pytest.approx(85 / 15)
    for model in ("logreg", "tree", "forest"):
        pipe = build_pipeline(model, FS, imbalance="class_weight", y=y)
        assert pipe.named_steps["model"].class_weight == "balanced"
    with pytest.raises(ValueError):
        build_pipeline("xgboost", FS, imbalance="class_weight")
    with pytest.raises(ValueError):
        build_pipeline("logreg", FS, imbalance="smote")


def test_undersampling_resamples_training_data_only():
    y = np.array([0] * 900 + [1] * 100)
    idx = undersample_indices(y, 1.0, seed=1)
    assert y[idx].sum() == 100 and len(idx) == 200
    assert np.array_equal(idx, undersample_indices(y, 1.0, seed=1))  # reproducible
    d = _model_data()
    pipe = build_pipeline("logreg", FS, imbalance="undersample").fit(d.X_train, d.y_train)
    wrapper = pipe.named_steps["model"]
    assert isinstance(wrapper, UnderSampledClassifier)
    assert wrapper.n_resampled_ == 2 * d.y_train.sum()
    assert wrapper.resampled_positive_share_ == pytest.approx(0.5)
    # preprocessing saw every training loan; prediction scores every row
    assert pipe.named_steps["preprocess"].n_features_in_ == len(FS.all)
    assert len(pipe.predict_proba(d.X_val)) == len(d.X_val)


def test_weighting_inflates_probabilities_but_keeps_ranking_quality():
    d = _model_data(6000)
    plain = build_pipeline("logreg", FS).fit(d.X_train, d.y_train)
    weighted = build_pipeline("logreg", FS, imbalance="class_weight").fit(d.X_train, d.y_train)
    p0, p1 = plain.predict_proba(d.X_val)[:, 1], weighted.predict_proba(d.X_val)[:, 1]
    assert abs(p0.mean() - d.y_train.mean()) < 0.03
    assert p1.mean() > 0.4
    assert abs(roc_auc_score(d.y_val, p0) - roc_auc_score(d.y_val, p1)) < 0.01
    assert log_loss(d.y_val, p1) > log_loss(d.y_val, p0)


# --------------------------------------------------------------- tuning

def test_tune_records_every_candidate_and_picks_best_auc():
    df = _synthetic(2500)
    folds = cv.chronological_folds(df.issue_d)
    r = tune("tree", FS, df[FS.all], df["default"], folds, n_iter=3, feature_set_name="full",
             n_jobs=1)
    t = r.results
    assert len(t) == 3 and set(t["rank"]) == {1, 2, 3}
    for col in ("cv_roc_auc", "cv_log_loss", "cv_brier", "cv_pr_auc", "mean_fit_seconds",
                "seed", "max_depth"):
        assert col in t
    assert (t["cv_log_loss"] > 0).all() and (t["cv_brier"] > 0).all()
    assert r.best_row()["cv_roc_auc"] == t["cv_roc_auc"].max()
    assert set(r.best_params) <= set(SPECS["tree"].param_distributions)
    again = tune("tree", FS, df[FS.all], df["default"], folds, n_iter=3, n_jobs=1)
    assert again.best_params == r.best_params  # seeded


def test_tuning_checkpoint_is_reused_only_for_identical_inputs(tmp_path):
    df = _synthetic(1500)
    folds = cv.chronological_folds(df.issue_d)
    args = ("tree", FS, df[FS.all], df["default"], folds, 2, "full")
    first, reused = tune_with_checkpoint(tmp_path, *args)
    assert not reused
    second, reused = tune_with_checkpoint(tmp_path, *args)
    assert reused
    pd.testing.assert_frame_equal(first.results, second.results)
    _, reused = tune_with_checkpoint(tmp_path, "tree", FS, df[FS.all], 1 - df["default"],
                                     folds, 2, "full")
    assert not reused  # different target


# --------------------------------------------------------------- metrics

def test_probability_metrics_match_sklearn():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 500)
    p = np.clip(0.3 * y + rng.uniform(0, 0.7, 500), 0, 1)
    m = probability_metrics(y, p)
    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, p))
    assert m["pr_auc"] == pytest.approx(average_precision_score(y, p))
    assert m["log_loss"] == pytest.approx(log_loss(y, p))
    assert m["brier"] == pytest.approx(brier_score_loss(y, p))
    assert m["calibration_gap"] == pytest.approx(p.mean() - y.mean())


def test_threshold_metrics_by_hand():
    y = np.array([1, 1, 0, 0, 0, 1])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.3, 0.6])
    m = threshold_metrics(y, p, 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 2)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["accuracy"] == pytest.approx(4 / 6) and m["flagged_share"] == pytest.approx(0.5)


def test_rank_threshold_flags_the_training_share():
    p_train = np.linspace(0, 1, 1001)
    t = rank_threshold(p_train, 0.144)
    assert (p_train >= t).mean() == pytest.approx(0.144, abs=0.002)
    with pytest.raises(ValueError):
        rank_threshold(p_train, 1.2)


def test_paired_bootstrap_and_calibration_table():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 400)
    good, noise = y + rng.normal(0, 0.8, 400), rng.normal(0, 1, 400)
    same = paired_bootstrap_diff(y, good, good, n_boot=50)
    assert same["diff"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0
    better = paired_bootstrap_diff(y, good, noise, n_boot=200)
    assert better["ci_low"] > 0
    cal = calibration_table(y, rng.uniform(size=400), n_bins=4)
    assert cal["loans"].sum() == 400 and len(cal) == 4


# --------------------------------------------------------------- selection

def _row(model, auc, ll, brier=0.12, gap=0.0, fs="full", term="all", imb="none"):
    return {"config_id": config_id(model, fs, term, imb), "model": model, "label": model,
            "feature_set": fs, "term": term, "imbalance": imb, "roc_auc": auc,
            "log_loss": ll, "brier": brier, "calibration_gap": gap}


def test_selection_rules():
    table = pd.DataFrame([
        _row("dummy", 0.5, 0.43, 0.13),
        _row("logreg", 0.700, 0.400),
        _row("xgboost", 0.7095, 0.398),
        _row("forest", 0.7100, 0.399),                       # tied with xgboost, worse log loss
        _row("xgboost", 0.7300, 0.60, 0.21, 0.30, imb="class_weight"),  # inflated PDs
        _row("tree", 0.7500, 0.398, term="36"),              # sensitivity run only
        _row("logreg", 0.690, 0.402, fs="independent"),
        _row("xgboost", 0.680, 0.45, 0.14, fs="independent"),  # worse than dummy
    ])
    chosen, pool = select_candidate(table)
    assert chosen["config_id"] == "xgboost__full__all__none"
    assert set(pool.loc[pool.contender, "config_id"]) == {"xgboost__full__all__none",
                                                          "forest__full__all__none"}
    assert not pool.set_index("config_id").loc["xgboost__full__all__class_weight", "passes_gate"]
    assert "tree__full__36__none" not in set(pool.config_id)
    ind, _ = select_candidate(table, feature_set="independent")
    assert ind["config_id"] == "logreg__independent__all__none"


# --------------------------------------------------------------- training + persistence

def test_fit_and_evaluate_reports_all_metrics():
    r = fit_and_evaluate("logreg", _model_data())
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "log_loss",
                "brier", "tn", "fp", "fn", "tp", "threshold", "accuracy_at_0_5"):
        assert key in r.metrics
    m = r.metrics
    assert m["tn"] + m["fp"] + m["fn"] + m["tp"] == len(r.p_val)
    assert r.config_id == "logreg__full__all__none" and r.fit_seconds > 0
    assert r.row()["train_loans"] == 3000


def test_save_and_load_roundtrip(tmp_path):
    d = _model_data()
    pipe = build_pipeline("xgboost", FS, {"model__n_estimators": 30}).fit(d.X_train, d.y_train)
    meta = save_model(pipe, tmp_path, "m", {"feature_set": "full"})
    side = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    assert side["input_features"] == FS.all
    assert side["environment"]["packages"]["xgboost"]
    assert side["artifact_sha256"] == meta["artifact_sha256"]
    again = load_model(tmp_path / "m.joblib")
    np.testing.assert_array_equal(pipe.predict_proba(d.X_val), again.predict_proba(d.X_val))
    with open(tmp_path / "m.joblib", "ab") as f:  # tamper with the artifact
        f.write(b"0")
    with pytest.raises(ValueError, match="hash"):
        load_model(tmp_path / "m.joblib")


def test_refit_is_deterministic():
    d = _model_data()
    for model in ("forest", "xgboost"):
        pipe = build_pipeline(model, FS, {"model__n_estimators": 30})
        a = clone(pipe).fit(d.X_train, d.y_train).predict_proba(d.X_val)
        b = clone(pipe).fit(d.X_train, d.y_train).predict_proba(d.X_val)
        np.testing.assert_array_equal(a, b)


# --------------------------------------------------------------- saved artifacts

REPORTS = config.PROJECT_ROOT / "reports" / "modeling"
CANDIDATES = ("candidate_model", "candidate_model_independent")


def _need(path: Path):
    if not path.exists():
        pytest.skip("run scripts/train_models.py first")


@pytest.mark.parametrize("name", CANDIDATES)
def test_saved_candidate_reproduces_validation_metrics(name):
    path = config.MODEL_DIR / f"{name}.joblib"
    _need(path)
    _need(REPORTS / "validation_metrics.csv")
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    pipe = load_model(path)  # verifies the sha256
    val = load_split("validation")
    p = pipe.predict_proba(val[meta["input_features"]])[:, 1]
    saved = pd.read_csv(REPORTS / "validation_metrics.csv").set_index("config_id") \
        .loc[meta["config_id"]]
    m = probability_metrics(val["default"], p)
    for key in ("roc_auc", "pr_auc", "log_loss", "brier"):
        assert m[key] == pytest.approx(saved[key], abs=1e-9), key
    if meta["feature_set"] == "independent":
        assert not set(meta["input_features"]) & set(lendingclub_derived(phase3_feature_set().all))
    check_feature_set(FeatureSet(**meta["feature_groups"]))


def test_manifest_records_data_and_environment():
    _need(REPORTS / "manifest.json")
    man = json.loads((REPORTS / "manifest.json").read_text(encoding="utf-8"))
    assert set(man["data_files_sha256"]) == {"train", "validation"}
    assert man["plan"]["seed"] == config.RANDOM_SEED
    assert man["environment"]["packages"]["scikit-learn"]
    assert man["data_summaries"]["full__all"]["train_loans"] == 378_587
    assert man["data_summaries"]["full__all"]["validation_loans"] == 80_176
