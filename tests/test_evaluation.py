"""Phase 7 evaluation: metrics, bootstrap, calibration, thresholds, freeze gate,
segments and drift. Saved-result tests at the end are skipped until
``scripts/evaluate_model.py`` has been run."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from risklens import config
from risklens.evaluation import bootstrap as bs
from risklens.evaluation import calibration as cal
from risklens.evaluation import holdout, segments, thresholds
from risklens.evaluation.metrics import confusion_rates, full_metrics, ks_statistic
from risklens.modeling.persistence import file_sha256, load_model


@pytest.fixture(scope="module")
def scored():
    """True PDs and outcomes drawn from them: perfectly calibrated by construction."""
    rng = np.random.default_rng(0)
    p = cal.expit(rng.normal(-1.9, 0.8, 40_000))
    return p, (rng.uniform(size=len(p)) < p).astype(int)


# ------------------------------------------------------------------ metrics and bootstrap

def test_ks_matches_scipy(scored):
    p, y = scored
    assert ks_statistic(y, p) == pytest.approx(ks_2samp(p[y == 1], p[y == 0]).statistic, abs=1e-12)
    assert ks_statistic([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1
    assert ks_statistic([0, 1, 0, 1], [0.5] * 4) == 0


def test_confusion_rates_and_full_metrics_by_hand():
    r = confusion_rates(tn=70, fp=10, fn=5, tp=15)
    assert r == pytest.approx({"sensitivity": 0.75, "specificity": 0.875,
                               "false_positive_rate": 0.125, "false_negative_rate": 0.25})
    m = full_metrics([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1], 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    assert m["sensitivity"] == m["recall"] and m["roc_auc"] == 0.75


@pytest.mark.parametrize("ties", [False, True])
def test_bootstrap_scorer_matches_sklearn(scored, ties):
    p, y = scored
    p = np.round(p, 2) if ties else p
    m = bs.point_metrics(y, p)
    q = np.clip(p, 1e-15, 1 - 1e-15)
    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, p), abs=1e-12)
    assert m["pr_auc"] == pytest.approx(average_precision_score(y, p), abs=1e-12)
    assert m["ks"] == pytest.approx(ks_statistic(y, p), abs=1e-12)
    assert m["log_loss"] == pytest.approx(log_loss(y, q), abs=1e-12)
    assert m["brier"] == pytest.approx(brier_score_loss(y, p), abs=1e-12)


def test_bootstrap_counts_equal_explicit_resampling(scored):
    p, y = scored[0][:2000], scored[1][:2000]
    draws = bs.bootstrap_draws(y, p, 3, seed=7)
    rng = np.random.default_rng(7)
    for auc in draws.roc_auc:
        idx = rng.integers(0, len(y), len(y))
        assert auc == pytest.approx(roc_auc_score(y[idx], p[idx]), abs=1e-12)


def test_confidence_intervals_are_paired_and_cover_the_estimate(scored):
    p, y = scored[0][:5000], scored[1][:5000]
    ci = bs.metric_cis(y, p, 100)
    for m in bs.METRICS:
        assert ci[f"{m}_ci_low"] < ci[m] < ci[f"{m}_ci_high"]
    # a strictly monotone transform cannot change the ranking in any paired resample
    a, b = bs.bootstrap_draws(y, p, 20, 1), bs.bootstrap_draws(y, p ** 2, 20, 1)
    np.testing.assert_allclose(a.roc_auc, b.roc_auc, atol=1e-12)
    t = bs.threshold_cis(700, 100, 80, 120)
    assert t["recall"][0] < 0.6 < t["recall"][1] and t["accuracy"][0] < 0.82 < t["accuracy"][1]


# ------------------------------------------------------------------ calibration

def test_calibration_fit_matches_statsmodels(scored):
    p, y = scored[0][:8000], scored[1][:8000]
    z = cal.logit(p)
    free = sm.Logit(y, sm.add_constant(z)).fit(disp=0)
    fixed = sm.GLM(y, np.ones(len(y)), family=sm.families.Binomial(), offset=z).fit()
    f = cal.calibration_fit(y, p)
    assert f["calibration_slope"] == pytest.approx(free.params[1], abs=1e-6)
    assert f["calibration_intercept"] == pytest.approx(fixed.params[0], abs=1e-6)
    assert f["calibration_slope_ci_high"] == pytest.approx(free.params[1] + 1.96 * free.bse[1],
                                                           abs=1e-5)


def test_calibrated_scores_look_calibrated_and_distorted_ones_do_not(scored):
    p, y = scored
    good, bad = cal.calibration_fit(y, p), cal.calibration_fit(y, cal.expit(2 * cal.logit(p) + 1))
    assert good["calibration_slope"] == pytest.approx(1, abs=0.06)
    assert good["calibration_intercept"] == pytest.approx(0, abs=0.06)
    assert bad["calibration_slope"] == pytest.approx(0.5, abs=0.03)
    assert cal.expected_calibration_error(y, p) < 0.01


def test_platt_recovers_a_known_distortion_and_keeps_ranking(scored):
    p, y = scored
    warped = cal.expit(2 * cal.logit(p) + 1)  # so logit(p) = 0.5 * logit(warped) - 0.5
    c = cal.PlattCalibrator().fit(warped, y)
    assert c.slope_ == pytest.approx(0.5, abs=0.03) and c.intercept_ == pytest.approx(-0.5, abs=0.06)
    assert np.abs(c.transform(warped) - p).mean() < 0.01
    assert roc_auc_score(y, c.transform(warped)) == pytest.approx(roc_auc_score(y, warped), abs=1e-9)


def test_isotonic_is_monotone_and_bounded(scored):
    p, y = scored
    c = cal.IsotonicCalibrator().fit(p ** 2, y)
    out = c.transform(np.linspace(0, 1, 500))
    assert (np.diff(out) >= 0).all() and out.min() >= 0.001 and out.max() <= 0.999
    assert abs(c.transform(p ** 2).mean() - y.mean()) < 1e-3


def test_prior_correction_undoes_a_known_weight(scored):
    p, _ = scored
    weight = 5.9
    inflated = weight * p / (weight * p + 1 - p)
    np.testing.assert_allclose(cal.prior_correction(inflated, weight), p, atol=1e-9)
    with pytest.raises(ValueError):
        cal.prior_correction(p, 0)


def test_band_and_reliability_tables_count_every_loan(scored):
    p, y = scored
    for t in (cal.reliability_table(y, p), cal.pd_band_table(y, p)):
        assert t.loans.sum() == len(y) and t.defaults.sum() == y.sum()
        assert ((t.observed_ci_low <= t.observed_rate) & (t.observed_rate <= t.observed_ci_high)).all()
    edge = cal.pd_band_table([0, 1, 1], [0.05, 0.0, 1.0])
    assert list(edge.band) == ["0-5%", "5-10%", "40%+"]


def _months(n):
    return pd.Series(np.resize(pd.to_datetime(["2015-01-01", "2015-02-01", "2015-03-01",
                                               "2015-04-01"]).to_numpy(), n))


def test_adoption_rule_rejects_needless_and_accepts_needed_calibration(scored):
    p, y = scored
    table, preds, late = cal.assess_calibrators(p, y, _months(len(p)))
    assert cal.choose_calibrator(table, preds, y[late])[0] == "none"
    assert table.fit_loans.iloc[0] == (~late).sum() and table.assessment_loans.iloc[0] == late.sum()
    table, preds, late = cal.assess_calibrators(cal.expit(2 * cal.logit(p) + 1), y, _months(len(p)))
    assert cal.choose_calibrator(table, preds, y[late])[0] == "platt"


def test_calibrators_are_assessed_on_later_months_only(scored):
    p, y = scored
    months = _months(len(p))
    _, a, late = cal.assess_calibrators(p, y, months)
    assert months[late].min() == pd.Timestamp("2015-03-01")
    flipped = np.where(late, 1 - y, y)  # later outcomes must not influence the calibrators
    _, b, _ = cal.assess_calibrators(p, flipped, months)
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])


def test_cross_fitting_never_uses_a_loans_own_outcome(scored):
    p, y = scored[0][:1000], scored[1][:1000]
    out = cal.cross_fitted("platt", p, y)
    assert out.shape == p.shape and not np.allclose(out, cal.PlattCalibrator().fit(p, y).transform(p),
                                                    atol=1e-12)
    np.testing.assert_array_equal(out, cal.cross_fitted("platt", p, y))
    np.testing.assert_array_equal(cal.cross_fitted("none", p, y), p)


# ------------------------------------------------------------------ thresholds

def test_scenario_cost_by_hand():
    s = thresholds.Scenario("s", loss_rate=0.5, margin_rate=0.1, description="")
    y, p, amount = [1, 1, 0, 0], [0.9, 0.1, 0.8, 0.2], [100, 200, 300, 400]
    c = thresholds.scenario_cost(y, p, amount, 0.5, s)
    assert c["missed_default_cost"] == pytest.approx(0.5 * 200 / 1000)
    assert c["forgone_margin_cost"] == pytest.approx(0.1 * 300 / 1000)
    assert c["total_cost"] == pytest.approx(0.13)
    assert s.theoretical_threshold == pytest.approx(1 / 6)


def test_threshold_table_is_monotone_and_choice_is_near_theory(scored):
    p, y = scored
    t = thresholds.threshold_table(y, p, np.ones(len(y)))
    assert (t.recall.diff().dropna() <= 0).all() and (t.specificity.diff().dropna() >= 0).all()
    np.testing.assert_allclose(t.false_positive_rate, 1 - t.specificity)
    chosen = thresholds.choose_threshold(t)
    assert t.loc[t.threshold == chosen, "cost_base"].iloc[0] == t.cost_base.min()
    assert chosen == pytest.approx(1 / 6, abs=0.04)  # calibrated PDs, equal amounts
    s = thresholds.scenario_summary(y, p, np.ones(len(y)), t).set_index("scenario")
    assert s.loc["severe", "best_threshold"] < s.loc["mild", "best_threshold"]
    assert (s.cost_at_best <= s[["cost_flag_none", "cost_flag_all"]].min(axis=1)).all()


# ------------------------------------------------------------------ freeze gate

@pytest.fixture
def frozen_dirs(tmp_path):
    models, reports, data = tmp_path / "models", tmp_path / "reports", tmp_path / "data"
    for d in (models, reports, data):
        d.mkdir()
    (models / "m.joblib").write_bytes(b"model")
    pd.DataFrame({"issue_d": pd.to_datetime(["2015-05-01", "2015-09-01"]), "default": [0, 1]}) \
        .to_parquet(data / "test.parquet")
    decisions = {"threshold": 0.2, "artifacts_sha256": {"m.joblib": file_sha256(models / "m.joblib")}}
    return models, reports, data, decisions


def test_test_split_is_locked_until_decisions_are_frozen(frozen_dirs):
    models, reports, data, decisions = frozen_dirs
    with pytest.raises(PermissionError, match="freeze"):
        holdout.load_test_split(reports, data, models)
    holdout.write_frozen(decisions, reports)
    assert len(holdout.load_test_split(reports, data, models)) == 2
    (models / "m.joblib").write_bytes(b"another model")
    with pytest.raises(PermissionError, match="differs from the frozen artifact"):
        holdout.load_test_split(reports, data, models)


def test_frozen_decisions_cannot_change_after_test_results(frozen_dirs):
    _, reports, _, decisions = frozen_dirs
    first = holdout.write_frozen(decisions, reports)
    holdout.write_frozen(decisions | {"threshold": 0.25}, reports)  # allowed: test not read yet
    holdout.write_frozen(decisions, reports)
    (reports / holdout.TEST_RESULTS_FILE).write_text("x")
    assert holdout.write_frozen(decisions, reports)["decisions"] == first["decisions"]
    with pytest.raises(PermissionError, match="threshold"):
        holdout.write_frozen(decisions | {"threshold": 0.3}, reports)


def test_only_the_holdout_module_reads_the_test_file():
    src = config.PROJECT_ROOT / "src" / "risklens"
    for folder in ("evaluation", "explainability", "modeling"):
        for f in (src / folder).glob("*.py"):
            if f.name != "holdout.py":
                assert "test.parquet" not in f.read_text(encoding="utf-8"), f.name


# ------------------------------------------------------------------ segments and drift

def _loans(n=6000, seed=3):
    rng = np.random.default_rng(seed)
    p = cal.expit(rng.normal(-1.7, 0.7, n))
    return p, pd.DataFrame({
        "default": (rng.uniform(size=n) < p).astype(int), "annual_inc": rng.lognormal(11, 0.5, n),
        "loan_amnt": rng.integers(1, 36, n) * 1000.0, "grade": rng.choice(list("ABC"), n),
        "purpose": np.where(rng.uniform(size=n) < 0.01, "wedding", "car"),
        "issue_d": rng.choice(pd.to_datetime(["2015-05-01", "2015-06-01"]), n)})


def test_segments_partition_the_loans_and_suppress_small_groups():
    p, df = _loans()
    t = segments.segment_performance(df, p, 0.2, n_boot=20)
    assert (t.groupby("dimension").loans.sum() == len(df)).all()
    assert (t.groupby("dimension").defaults.sum() == df["default"].sum()).all()
    small = t[t.segment == "wedding"].iloc[0]
    assert not small.enough_defaults and np.isnan(small.roc_auc)
    a = t[(t.dimension == "grade") & (t.segment == "A")].iloc[0]
    mask = (df.grade == "A").to_numpy()
    assert a.roc_auc == pytest.approx(roc_auc_score(df["default"][mask], p[mask]))
    assert a.default_rate_ci_low < a.default_rate < a.default_rate_ci_high


def test_feature_drift_separates_missingness_from_value_shift():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"x": rng.normal(size=20_000)})
    ref.loc[:3_999, "x"] = np.nan
    row = segments.feature_drift(ref, {"new": pd.DataFrame({"x": rng.normal(size=20_000)})}, ["x"]).iloc[0]
    assert row.psi_new > 0.25
    assert row.psi_recorded_new < 0.01
    assert row.missing_reference == pytest.approx(0.2) and row.missing_new == 0


def test_psi():
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(size=20_000))
    assert segments.psi(x, x) == 0
    assert segments.psi(x, rng.normal(size=20_000)) < 0.01
    assert segments.psi(x, rng.normal(1, 1, 20_000)) > 0.25
    assert segments.psi(pd.Series(["a", "b"] * 50), pd.Series(["a"] * 90 + ["b"] * 10)) \
        == pytest.approx(0.4 * np.log(1.8) + (-0.4) * np.log(0.2))
    assert segments.psi(x, x.where(x > 0)) > 0.25  # missing values are their own bin


# ------------------------------------------------------------------ saved results

OUT = holdout.EVALUATION_DIR


def _need(path):
    if not path.exists():
        pytest.skip("run scripts/evaluate_model.py first")
    return path


def test_final_model_reproduces_the_reported_test_metrics():
    reported = pd.read_csv(_need(OUT / "test_metrics.csv"))
    _need(config.MODEL_DIR / "final_model.joblib")
    frozen = holdout.read_frozen()
    test = holdout.load_test_split()
    pipe = load_model(config.MODEL_DIR / "final_model.joblib")
    features = list(pipe.named_steps["preprocess"].feature_names_in_)
    p = pipe.predict_proba(test[features])[:, 1]
    r = reported[reported.threshold_name == "frozen"].iloc[0]
    assert r.threshold == frozen["decisions"]["threshold"]["value"]
    m = full_metrics(test["default"], p, r.threshold)
    for k, v in m.items():
        assert v == pytest.approx(r[k], abs=1e-9), k
    # one loan at a time gives the same PD as the whole batch
    single = [pipe.predict_proba(test[features].iloc[[i]])[0, 1] for i in range(5)]
    np.testing.assert_allclose(single, p[:5], atol=1e-6)


def test_frozen_threshold_and_calibration_follow_their_rules():
    _need(OUT / "test_metrics.csv")
    d = holdout.read_frozen()["decisions"]
    assert d["threshold"]["value"] == thresholds.choose_threshold(
        pd.read_csv(OUT / "threshold_table.csv"))
    a = pd.read_csv(OUT / "calibration_assessment.csv").set_index("calibrator")
    chosen = a.index[a.chosen].item()
    assert chosen == d["calibration"]["strategy"]
    if chosen != "none":
        assert a.loc[chosen, "log_loss_change_ci_high"] < 0
    else:
        assert not ((a.log_loss_change_ci_high < 0) & (a.brier_change <= 0)).any()
    v = pd.read_csv(OUT / "phase6_verification.csv")
    assert v.reproduced.all()


def test_frozen_before_test_results_and_segments_add_up():
    _need(OUT / "test_metrics.csv")
    frozen, man = holdout.read_frozen(), json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    assert man["frozen_at"] == frozen["frozen_at"]
    seg = pd.read_csv(OUT / "test_segments.csv")
    assert (seg.groupby("dimension").loans.sum() == man["test_loans"]).all()
    assert (seg.groupby("dimension").defaults.sum() == man["test_defaults"]).all()
