"""Phase 5 statistics: formulas checked against hand calculations and reference libraries.

Synthetic data only, except the last tests, which read the real training
split when it exists (skipped otherwise).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

from risklens import config
from risklens.features.engineering import ENGINEERED_NAMES
from risklens.features.registry import CONVERSIONS, POST_ORIGINATION_COLUMNS, column_decisions
from risklens.statistics import descriptive as desc
from risklens.statistics import hypothesis as ht
from risklens.statistics import inference as inf
from risklens.statistics import research

TRAIN = config.PROCESSED_DATA_DIR / "train.parquet"
RNG = np.random.default_rng(7)


# =========================================================================== descriptive
def test_describe_matches_hand_calculation():
    d = desc.describe([1, 2, 3, 4, 5, np.nan])
    assert d["n"] == 5 and d["missing"] == 1
    assert d["mean"] == 3 and d["median"] == 3
    assert d["variance"] == pytest.approx(2.5)  # sample variance, n - 1
    assert d["std"] == pytest.approx(np.sqrt(2.5))
    assert (d["q1"], d["q3"], d["iqr"]) == (2, 4, 2)
    assert d["skewness"] == pytest.approx(0)


def test_conditional_default_rates_exclude_unknown_outcomes():
    df = pd.DataFrame({"seg": ["a"] * 4 + ["b"] * 4,
                       "default": [1, 0, 0, np.nan, 1, 1, 0, 0]})
    out = desc.conditional_default_rates(df, "seg").set_index("seg")
    assert out.loc["a", "loans"] == 3  # the unknown outcome is not a non-default
    assert out.loc["a", "default_rate"] == pytest.approx(1 / 3)
    assert out.loc["b", "default_rate"] == pytest.approx(0.5)
    overall = 3 / 7
    assert out.loc["b", "lift"] == pytest.approx(0.5 / overall)
    assert out["share"].sum() == pytest.approx(1)
    assert (out["ci_low"] < out["default_rate"]).all()
    assert (out["ci_high"] > out["default_rate"]).all()


def test_quantile_default_rates_cover_every_loan():
    df = pd.DataFrame({"x": RNG.normal(size=1000), "default": RNG.integers(0, 2, 1000)})
    out = desc.quantile_default_rates(df, "x", q=4)
    assert len(out) == 4 and out["loans"].sum() == 1000
    assert out["defaults"].sum() == df["default"].sum()
    assert out["median_value"].is_monotonic_increasing


def test_correlation_with_target_is_point_biserial():
    y = RNG.integers(0, 2, 2000)
    x = y * 0.5 + RNG.normal(size=2000)
    df = pd.DataFrame({"x": x, "default": y})
    row = desc.correlation_with_target(df, ["x"]).iloc[0]
    r_pb, _ = stats.pointbiserialr(y, x)
    assert row["pearson_r"] == pytest.approx(r_pb)
    assert row["spearman_rho"] == pytest.approx(stats.spearmanr(x, y)[0])
    assert row["pearson_ci_low"] < row["pearson_r"] < row["pearson_ci_high"]


def test_pearson_ci_fisher_z():
    lo, hi = desc.pearson_ci(0.5, 103)
    se = 1 / np.sqrt(100)
    assert lo == pytest.approx(np.tanh(np.arctanh(0.5) - 1.959964 * se))
    assert hi == pytest.approx(np.tanh(np.arctanh(0.5) + 1.959964 * se))


# =========================================================================== numeric tests
def test_cohens_d_known_value():
    d, se = ht.cohens_d([1, 2, 3], [3, 4, 5])
    assert d == pytest.approx(-2.0)  # mean difference 2, pooled SD 1
    assert se > 0


def test_welch_matches_hand_formula():
    x, y = RNG.normal(1, 2, 300), RNG.normal(0, 1, 900)
    r = ht.welch_t_test(x, y)
    v1, v2 = x.var(ddof=1) / x.size, y.var(ddof=1) / y.size
    t = (x.mean() - y.mean()) / np.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1 ** 2 / (x.size - 1) + v2 ** 2 / (y.size - 1))
    assert r.statistic == pytest.approx(t)
    assert r.dof == pytest.approx(df)
    assert r.p_value == pytest.approx(2 * stats.t.sf(abs(t), df))
    half = stats.t.ppf(0.975, df) * np.sqrt(v1 + v2)
    assert r.estimate_ci_low == pytest.approx(r.estimate - half)
    assert r.estimate_ci_high == pytest.approx(r.estimate + half)
    assert r.effect_ci_low < r.effect < r.effect_ci_high
    assert {"var_ratio", "brown_forsythe_p", "skew1"} <= set(r.assumptions)


def test_welch_ignores_missing_values():
    r = ht.welch_t_test([1.0, 2.0, np.nan, 3.0], [2.0, 3.0, 4.0, np.inf])
    assert (r.n1, r.n2) == (3, 3)


def test_mann_whitney_effect_is_probability_of_superiority():
    x, y = RNG.integers(0, 10, 200).astype(float), RNG.integers(2, 12, 300).astype(float)
    r = ht.mann_whitney_u(x, y)
    brute = ((x[:, None] > y[None, :]).sum() + 0.5 * (x[:, None] == y[None, :]).sum()) / (
        x.size * y.size)
    assert r.extra["auc"] == pytest.approx(brute)
    assert r.effect == pytest.approx(2 * brute - 1)
    assert r.extra["auc_ci_low"] < r.extra["auc"] < r.extra["auc_ci_high"]
    assert r.p_value == pytest.approx(
        stats.mannwhitneyu(x, y, method="asymptotic").pvalue)


# =========================================================================== proportions
def test_two_proportion_z_matches_hand_formula():
    k1, n1, k2, n2 = 150, 1000, 100, 1000
    r = ht.two_proportion_z_test(k1, n1, k2, n2)
    p = (k1 + k2) / (n1 + n2)
    z = (0.15 - 0.10) / np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    assert r.statistic == pytest.approx(z)
    assert r.p_value == pytest.approx(2 * stats.norm.sf(z))
    assert r.estimate == pytest.approx(0.05)
    assert r.estimate_ci_low < 0.05 < r.estimate_ci_high
    assert r.extra["risk_ratio"] == pytest.approx(1.5)
    assert r.extra["odds_ratio"] == pytest.approx((0.15 / 0.85) / (0.10 / 0.90))
    assert r.effect == pytest.approx(2 * np.arcsin(np.sqrt(0.15)) - 2 * np.arcsin(np.sqrt(0.1)))


def test_chi_square_2x2_equals_z_squared():
    k1, n1, k2, n2 = 150, 1000, 100, 1000
    z = ht.two_proportion_z_test(k1, n1, k2, n2).statistic
    chi = ht.chi_square_independence(pd.DataFrame([[k1, n1 - k1], [k2, n2 - k2]]), n_boot=50)
    assert chi.statistic == pytest.approx(z ** 2)
    assert chi.effect == pytest.approx(abs(z) / np.sqrt(n1 + n2))  # V = phi for 2x2


def test_cramers_v_extremes_and_bootstrap_interval():
    perfect = ht.chi_square_independence(pd.DataFrame([[50, 0], [0, 50], [0, 0.0001]]),
                                         n_boot=50)
    assert perfect.effect == pytest.approx(1, abs=1e-3)
    flat = ht.chi_square_independence(pd.DataFrame([[100, 400], [100, 400], [100, 400]]),
                                      n_boot=200)
    assert flat.effect == pytest.approx(0)
    assert flat.p_value == pytest.approx(1)
    assert 0 <= flat.effect_ci_low <= flat.effect_ci_high
    assert flat.assumptions["cells_expected_lt5"] == 0


def test_adjusted_residuals_flag_the_deviating_cell():
    table = pd.DataFrame([[100, 900], [100, 900], [300, 700]], index=["a", "b", "c"],
                         columns=["default", "paid"])
    res = ht.chi_square_independence(table, n_boot=20).extra["adjusted_residuals"]
    assert res.loc["c", "default"] > 10 and res.loc["a", "default"] < 0


def test_ordinal_trend_test_detects_monotone_rates():
    rates = [0.05, 0.10, 0.15, 0.20]
    table = np.array([[r * 1000, (1 - r) * 1000] for r in rates])
    r = ht.ordinal_trend_test(table)
    assert r.p_value < 1e-10 and r.statistic < 0  # default (column 0) rises with the row
    flat = ht.ordinal_trend_test(np.array([[100, 900]] * 4))
    assert flat.p_value == pytest.approx(1)


def test_cmh_identical_strata():
    t = np.array([[30, 70], [15, 85]])
    r = ht.cmh_test([t, t, t])
    assert r.estimate == pytest.approx((30 * 85) / (70 * 15))
    assert r.assumptions["breslow_day_p"] == pytest.approx(1)
    assert r.p_value < 0.001
    assert research.mh_risk_difference([t, t]) == pytest.approx(0.15)


@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
def test_cmh_removes_confounding_by_stratum():
    # Within each stratum the groups have equal rates; pooled, they differ.
    s1 = np.array([[10, 90], [40, 360]])     # both 10%
    s2 = np.array([[160, 240], [40, 60]])    # both 40%
    pooled = s1 + s2
    raw = ht.two_proportion_z_test(pooled[0, 0], pooled[0].sum(), pooled[1, 0],
                                   pooled[1].sum())
    assert raw.p_value < 1e-10
    cmh = ht.cmh_test([s1, s2])
    assert cmh.estimate == pytest.approx(1)
    assert cmh.p_value == pytest.approx(1)


# =========================================================================== utilities
def test_holm_and_bh_known_values():
    p = [0.01, 0.04, 0.03]
    np.testing.assert_allclose(ht.adjust_pvalues(p, "holm"), [0.03, 0.06, 0.06])
    np.testing.assert_allclose(ht.adjust_pvalues(p, "fdr_bh"), [0.03, 0.04, 0.04])


def test_minimum_detectable_difference():
    m = ht.minimum_detectable_difference(0.15, 1000, 1000)
    z = stats.norm.isf(0.025) + stats.norm.ppf(0.8)
    assert m == pytest.approx(z * np.sqrt(0.15 * 0.85 * 2 / 1000))
    assert ht.minimum_detectable_difference(0.15, 100_000, 100_000) < m / 9


@pytest.mark.parametrize("d,label", [(0.1, "negligible"), (-0.3, "small"), (0.6, "medium"),
                                     (0.9, "large")])
def test_cohens_d_labels(d, label):
    assert ht.label_cohens_d(d) == label


def test_cramers_v_label_scales_with_dof():
    assert ht.label_cramers_v(0.12, 1) == "small"
    assert ht.label_cramers_v(0.06, 6) == "small"  # threshold 0.1 / sqrt(6) = 0.041
    assert ht.label_cramers_v(0.03, 6) == "negligible"


def test_results_frame_adds_corrections():
    tests = [ht.two_proportion_z_test(150, 1000, 100, 1000),
             ht.two_proportion_z_test(101, 1000, 100, 1000)]
    df = ht.results_frame(tests)
    assert (df["p_holm"] >= df["p_value"]).all()
    assert list(df["significant_holm"]) == [True, False]


# =========================================================================== inference
def _simulated_logit(n=20_000, seed=3):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.integers(0, 2, n)
    grp = rng.choice(["a", "b", "c"], n)
    eta = -1.5 + 0.7 * x1 - 0.5 * x2 + np.where(grp == "b", 0.4, 0) + np.where(grp == "c",
                                                                               -0.3, 0)
    y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    return pd.DataFrame({"default": y, "x1": x1, "x2": x2, "grp": grp,
                         "issue_month": rng.integers(0, 40, n)})


def test_logit_recovers_known_odds_ratios():
    df = _simulated_logit()
    f = "default ~ x1 + x2 + C(grp, Treatment('a'))"
    for cluster in (None, "issue_month"):
        res = inf.fit_logit(df, f, cluster=cluster)
        ors = inf.odds_ratio_table(res).set_index("term")
        assert "Intercept" not in ors.index
        for term, true in [("x1", 0.7), ("x2", -0.5), ("C(grp, Treatment('a'))[T.b]", 0.4)]:
            row = ors.loc[term]
            assert row.or_ci_low < np.exp(true) < row.or_ci_high
    assert inf.term_label("C(grp, Treatment('a'))[T.b]") == "grp: b (vs a)"


def test_model_comparison_lr_test():
    df = _simulated_logit()
    res = {"base": inf.fit_logit(df, "default ~ x2", cluster=None),
           "full": inf.fit_logit(df, "default ~ x1 + x2", cluster=None)}
    cmp_ = inf.model_comparison(res, base="base").set_index("model")
    assert cmp_.loc["full", "lr_df"] == 1
    assert cmp_.loc["full", "lr_vs_base"] == pytest.approx(
        2 * (res["full"].llf - res["base"].llf))
    assert cmp_.loc["full", "lr_p"] < 1e-10


def test_vif_matches_statsmodels_and_detects_collinearity():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=2000), rng.normal(size=2000)
    c = a + 0.1 * rng.normal(size=2000)
    X = pd.DataFrame({"Intercept": 1.0, "a": a, "b": b, "c": c})
    v = inf.vif_table(X).set_index("column")["vif"]
    for i, col in enumerate(X.columns):
        if col != "Intercept":
            assert v[col] == pytest.approx(variance_inflation_factor(X.to_numpy(), i), rel=1e-6)
    assert v["b"] < 1.05 and v["a"] > 50


def test_gvif_single_column_equals_vif():
    df = _simulated_logit(n=3000)
    X = inf.design_matrix(df, "default ~ x1 + x2 + C(grp, Treatment('a'))")
    g = inf.gvif_table(X).set_index("term")
    v = inf.vif_table(X).set_index("column")["vif"]
    assert g.loc["x1", "gvif"] == pytest.approx(v["x1"])
    assert g.loc["C(grp, Treatment('a'))", "df"] == 2


def _training_like(n=4000, seed=11) -> pd.DataFrame:
    """Synthetic loans with every column the Phase 5 code reads."""
    rng = np.random.default_rng(seed)
    months = pd.period_range("2009-01", "2014-12", freq="M").to_timestamp()
    issue = pd.Series(rng.choice(months, n))
    term = np.where((issue <= "2013-09-01") & (rng.random(n) < 0.3), 60.0, 36.0)
    grade = rng.choice(list("ABCDEFG"), n, p=[.2, .3, .25, .13, .07, .04, .01])
    gnum = pd.Series(grade).map({g: i for i, g in enumerate("ABCDEFG")}).to_numpy()
    eta = -2.6 + 0.35 * gnum + 0.5 * (term == 60)
    df = pd.DataFrame({
        "id": np.arange(n), "issue_d": issue, "grade": grade,
        "default": rng.binomial(1, 1 / (1 + np.exp(-eta))).astype("int8"),
        "int_rate": 0.06 + 0.03 * gnum + rng.normal(0, 0.005, n),
        "sub_grade_num": gnum * 5 + rng.integers(1, 6, n),
        "dti": rng.uniform(0, 0.4, n), "annual_inc": rng.lognormal(11, 0.5, n),
        "revol_util": rng.uniform(0, 1.1, n), "loan_amnt": rng.uniform(1000, 35000, n),
        "installment": rng.uniform(30, 1300, n), "term_months": term,
        "fico_score": rng.uniform(660, 820, n), "credit_history_months": rng.uniform(36, 500, n),
        "inq_last_6mths": rng.integers(0, 6, n).astype(float),
        "delinq_2yrs": rng.choice([0, 0, 0, 1, 2, 4], n).astype(float),
        "pub_rec": rng.integers(0, 2, n).astype(float),
        "open_acc": rng.integers(2, 30, n).astype(float),
        "total_acc": rng.integers(30, 60, n).astype(float),
        "mort_acc": rng.integers(0, 5, n).astype(float),
        "emp_length_years": np.where(rng.random(n) < 0.05, np.nan, rng.integers(0, 11, n)),
        "loan_to_income": rng.uniform(0, 0.5, n), "installment_to_income": rng.uniform(0, .2, n),
        "revol_bal_to_income": rng.uniform(0, 1, n),
        "purpose": rng.choice(["debt_consolidation", "credit_card", "small_business", "car"],
                              n, p=[.55, .3, .1, .05]),
        "home_ownership": rng.choice(["MORTGAGE", "RENT", "OWN"], n),
        "verification_status": rng.choice(["not_verified", "verified", "source_verified"], n),
    })
    df.loc[:4, "revol_util"] = np.nan
    df["delinq_2yrs_flag"] = (df["delinq_2yrs"] > 0).astype("int8")
    df["ever_delinquent_flag"] = (df["delinq_2yrs_flag"] | (rng.random(n) < 0.3)).astype("int8")
    df["high_revol_util_flag"] = (df["revol_util"] >= 0.75).astype("int8")
    df["public_record_flag"] = (df["pub_rec"] > 0).astype("int8")
    return df


def test_prepare_inference_frame_units_and_audit():
    df = _training_like()
    frame, audit = inf.prepare_inference_frame(df)
    assert audit["dropped_incomplete"] == 5 and audit["model_rows"] == len(df) - 5
    lo, hi = audit["clip_bounds"]["dti"]
    assert frame["dti_10pp"].between(lo * 10 - 1e-9, hi * 10 + 1e-9).all()
    assert frame["emp_length"].notna().all()
    assert frame["emp_length_missing"].sum() == df.loc[5:, "emp_length_years"].isna().sum()
    assert set(frame["vintage"]) <= {"2007-2009", "2010", "2011", "2012", "2013", "2014"}
    assert set(frame["term_60"]) == {0, 1}


def test_model_formulas_are_nested_and_exclude_proxies():
    a, b, c = inf.MODEL_FORMULAS.values()
    assert "grade" not in a and "int_rate" not in a
    assert b.startswith(a) and c.startswith(a)
    for f in (a, b, c):
        assert "addr_state" not in f and "zip_code" not in f


def test_run_all_on_synthetic_training_data():
    analysis = research.run_all(_training_like())
    r = analysis.results
    assert len(r) == 16 and list(r["question"].unique()) == list(research.QUESTIONS)
    assert (r["p_holm"] >= r["p_value"] - 1e-15).all()
    assert (r["material"] == (r["significant_holm"]
                              & (r["rate_gap"].abs() >= ht.MATERIAL_RATE_DIFF))).all()
    assert r["interpretation"].str.len().gt(20).all()
    assert r[["h0", "h1", "why_this_test"]].notna().all().all()


def test_comparable_term_cohort_keeps_months_with_both_terms():
    df = pd.DataFrame({"issue_d": pd.to_datetime(["2010-01-01", "2010-01-01", "2010-02-01",
                                                  "2014-01-01"]),
                       "term_months": [36.0, 60.0, 36.0, 36.0]})
    out = research.comparable_term_cohort(df)
    assert len(out) == 2 and set(out["term_months"]) == {36.0, 60.0}


# =========================================================================== data integrity
def test_loader_refuses_other_splits(tmp_path):
    for name in ("test.parquet", "validation.parquet"):
        with pytest.raises(ValueError, match="only train.parquet"):
            research.load_training_data(tmp_path / name)


def test_loader_rejects_loans_after_training_window(tmp_path):
    df = _training_like(n=50)
    df.loc[0, "issue_d"] = pd.Timestamp("2015-05-01")
    path = tmp_path / "train.parquet"
    df.to_parquet(path)
    with pytest.raises(ValueError, match="after 2014-12"):
        research.load_training_data(path)


def test_analysis_reads_only_origination_columns():
    decisions = column_decisions()
    allowed = ({c for c, d in decisions.items() if d.decision in {"candidate", "metadata"}}
               | set(CONVERSIONS.values()) | set(ENGINEERED_NAMES) | {"id", "issue_d",
                                                                      "default"})
    assert not set(research.ANALYSIS_COLUMNS) & set(POST_ORIGINATION_COLUMNS)
    assert set(research.ANALYSIS_COLUMNS) <= allowed
    assert not {"addr_state", "zip_code"} & set(inf.INFERENCE_SOURCE_COLUMNS)


@pytest.mark.skipif(not TRAIN.exists(), reason="training split not built")
def test_real_training_split_and_saved_grade_test():
    df = research.load_training_data()
    assert len(df) == 378_587
    assert df["issue_d"].max() <= pd.Timestamp("2014-12-01")
    saved = config.PROJECT_ROOT / "reports" / "statistics" / "hypothesis_tests.csv"
    if saved.exists():
        row = pd.read_csv(saved).set_index("test_id").loc["T04"]
        tab = pd.crosstab(df["grade"], df["default"])
        chi2 = stats.chi2_contingency(tab.to_numpy(), correction=False)[0]
        assert row["statistic"] == pytest.approx(chi2)
