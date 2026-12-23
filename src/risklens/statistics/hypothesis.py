"""Hypothesis tests with effect sizes, confidence intervals and assumption checks.

Each test returns a :class:`TestResult` that holds the sample sizes, statistic,
p-value, a standardized effect size with its 95% confidence interval and a
business-scale estimate (a difference in means or in default rates) with its
own interval. The p-value answers "is there any difference?"; the effect size
and estimate answer "how large is it?". With hundreds of thousands of loans,
tiny differences are statistically significant, so conclusions rest on the
effect sizes.

Conventions: group 1 is the risk group under study (defaulters, a segment,
60-month loans) and group 2 the comparison, so positive differences mean
"higher in group 1". All tests are two-sided.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable, Table
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

from risklens.analytics.metrics import Z_95

ALPHA = 0.05

#: Smallest absolute difference in default rates treated as material for credit
#: decisions (2 percentage points, about one seventh of the 14.4% training base
#: rate). A business convention, fixed before the analysis, not a statistical one.
MATERIAL_RATE_DIFF = 0.02


@dataclass
class TestResult:
    """Outcome of one hypothesis test."""

    test: str
    variable: str
    group1: str
    group2: str
    n1: int
    n2: int
    statistic_name: str
    statistic: float
    p_value: float
    dof: float = np.nan
    effect_name: str = ""
    effect: float = np.nan
    effect_ci_low: float = np.nan
    effect_ci_high: float = np.nan
    magnitude: str = ""
    estimate_name: str = ""
    estimate: float = np.nan
    estimate_ci_low: float = np.nan
    estimate_ci_high: float = np.nan
    assumptions: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["assumptions"] = "; ".join(f"{k}={_fmt(v)}" for k, v in self.assumptions.items())
        d.pop("extra")
        return d


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}"
    return str(v)


# --------------------------------------------------------------------------- magnitude labels
def label_cohens_d(d: float) -> str:
    """Cohen (1988): 0.2 small, 0.5 medium, 0.8 large."""
    a = abs(d)
    return "negligible" if a < 0.2 else "small" if a < 0.5 else "medium" if a < 0.8 else "large"


label_cohens_h = label_cohens_d  # same thresholds for Cohen's h


def label_rank_biserial(r: float) -> str:
    """Thresholds 0.1 / 0.3 / 0.5, as for a correlation."""
    a = abs(r)
    return "negligible" if a < 0.1 else "small" if a < 0.3 else "medium" if a < 0.5 else "large"


def label_cramers_v(v: float, df_star: int) -> str:
    """Cohen's thresholds for w scaled by sqrt(min(r, c) - 1)."""
    k = np.sqrt(max(df_star, 1))
    return ("negligible" if v < 0.1 / k else "small" if v < 0.3 / k
            else "medium" if v < 0.5 / k else "large")


# --------------------------------------------------------------------------- numeric: two groups
def cohens_d(x, y) -> tuple[float, float]:
    """Cohen's d (pooled SD) and its large-sample standard error."""
    x, y = _clean(x), _clean(y)
    n1, n2 = x.size, y.size
    sp = np.sqrt(((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (n1 + n2 - 2))
    d = (x.mean() - y.mean()) / sp
    se = np.sqrt((n1 + n2) / (n1 * n2) + d * d / (2 * (n1 + n2)))
    return float(d), float(se)


def numeric_assumptions(x, y) -> dict:
    """Checks relevant to a two-sample comparison of means.

    Normality tests (Shapiro, D'Agostino) reject trivially at this sample size
    and are not used; skewness and kurtosis show how far each group is from
    normal, and the central limit theorem covers the sampling distribution of
    the mean at these group sizes. Brown-Forsythe (median-centred Levene)
    tests equal variances; Welch's test does not need them.
    """
    x, y = _clean(x), _clean(y)
    bf = stats.levene(x, y, center="median")
    return {
        "n1": x.size, "n2": y.size,
        "skew1": float(stats.skew(x)), "skew2": float(stats.skew(y)),
        "kurt1": float(stats.kurtosis(x)), "kurt2": float(stats.kurtosis(y)),
        "var_ratio": float(x.var(ddof=1) / y.var(ddof=1)),
        "brown_forsythe_p": float(bf.pvalue),
    }


def welch_t_test(x, y, variable: str = "", group1: str = "Default",
                 group2: str = "Fully paid") -> TestResult:
    """Welch's two-sample t-test for a difference in means (unequal variances)."""
    x, y = _clean(x), _clean(y)
    res = stats.ttest_ind(x, y, equal_var=False)
    ci = res.confidence_interval(0.95)
    d, se = cohens_d(x, y)
    return TestResult(
        test="Welch t-test", variable=variable, group1=group1, group2=group2,
        n1=x.size, n2=y.size, statistic_name="t", statistic=float(res.statistic),
        p_value=float(res.pvalue), dof=float(res.df),
        effect_name="Cohen's d", effect=d, effect_ci_low=d - Z_95 * se,
        effect_ci_high=d + Z_95 * se, magnitude=label_cohens_d(d),
        estimate_name="difference in means", estimate=float(x.mean() - y.mean()),
        estimate_ci_low=float(ci.low), estimate_ci_high=float(ci.high),
        assumptions=numeric_assumptions(x, y),
        extra={"mean1": float(x.mean()), "mean2": float(y.mean())})


def mann_whitney_u(x, y, variable: str = "", group1: str = "Default",
                   group2: str = "Fully paid") -> TestResult:
    """Mann-Whitney U test (normal approximation with tie correction).

    Effect sizes: the probability of superiority A = P(X > Y) + 0.5 P(X = Y)
    (equal to U / n1 n2, and to the AUC of the variable as a classifier of the
    two groups) and the rank-biserial correlation 2A - 1. The interval for A
    uses the Hanley-McNeil (1982) standard error.
    """
    x, y = _clean(x), _clean(y)
    n1, n2 = x.size, y.size
    res = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")
    auc = float(res.statistic) / (n1 * n2)
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    se = np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2)
                  + (n2 - 1) * (q2 - auc ** 2)) / (n1 * n2))
    lo, hi = auc - Z_95 * se, auc + Z_95 * se
    rb = 2 * auc - 1
    # z statistic recovered from the two-sided p-value, signed like the rank-biserial
    z = float(np.sign(rb) * stats.norm.isf(res.pvalue / 2)) if res.pvalue > 0 else np.inf
    return TestResult(
        test="Mann-Whitney U", variable=variable, group1=group1, group2=group2,
        n1=n1, n2=n2, statistic_name="U", statistic=float(res.statistic),
        p_value=float(res.pvalue),
        effect_name="rank-biserial r", effect=rb, effect_ci_low=2 * lo - 1,
        effect_ci_high=2 * hi - 1, magnitude=label_rank_biserial(rb),
        estimate_name="difference in medians", estimate=float(np.median(x) - np.median(y)),
        assumptions={"n1": n1, "n2": n2, "tie_share": _tie_share(x, y)},
        extra={"auc": auc, "auc_ci_low": lo, "auc_ci_high": hi, "z": z,
               "median1": float(np.median(x)), "median2": float(np.median(y))})


# --------------------------------------------------------------------------- proportions
def two_proportion_z_test(k1: int, n1: int, k2: int, n2: int, variable: str = "",
                          group1: str = "group 1", group2: str = "group 2") -> TestResult:
    """Two-proportion z-test (pooled variance under H0).

    Reports the difference in default rates with a Newcombe hybrid-score
    interval, the risk ratio and odds ratio with log-scale intervals, and
    Cohen's h with a delta-method interval.
    """
    z, p = proportions_ztest([k1, k2], [n1, n2], alternative="two-sided")
    p1, p2 = k1 / n1, k2 / n2
    dlo, dhi = confint_proportions_2indep(k1, n1, k2, n2, method="newcomb", compare="diff")
    rlo, rhi = confint_proportions_2indep(k1, n1, k2, n2, method="log", compare="ratio")
    olo, ohi = confint_proportions_2indep(k1, n1, k2, n2, method="logit",
                                          compare="odds-ratio")
    h = 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))
    se_h = np.sqrt(1 / n1 + 1 / n2)
    return TestResult(
        test="Two-proportion z-test", variable=variable, group1=group1, group2=group2,
        n1=int(n1), n2=int(n2), statistic_name="z", statistic=float(z), p_value=float(p),
        effect_name="Cohen's h", effect=float(h), effect_ci_low=float(h - Z_95 * se_h),
        effect_ci_high=float(h + Z_95 * se_h), magnitude=label_cohens_h(h),
        estimate_name="difference in default rates", estimate=p1 - p2,
        estimate_ci_low=float(dlo), estimate_ci_high=float(dhi),
        assumptions={"min_expected_cell": _min_expected_2x2(k1, n1, k2, n2)},
        extra={"rate1": p1, "rate2": p2, "defaults1": int(k1), "defaults2": int(k2),
               "risk_ratio": p1 / p2, "rr_ci_low": float(rlo), "rr_ci_high": float(rhi),
               "odds_ratio": (p1 / (1 - p1)) / (p2 / (1 - p2)),
               "or_ci_low": float(olo), "or_ci_high": float(ohi)})


def chi_square_independence(table: pd.DataFrame, variable: str = "",
                            n_boot: int = 500, seed: int = 42) -> TestResult:
    """Pearson chi-square test of independence for an r x c contingency table.

    No continuity correction. Cramér's V is the effect size; its interval is a
    parametric bootstrap (multinomial resampling of the table with the
    observed cell probabilities, percentile method). Adjusted standardized
    residuals (``extra["adjusted_residuals"]``) show which cells drive the result.
    """
    obs = np.asarray(table, dtype="float64")
    chi2, p, dof, expected = stats.chi2_contingency(obs, correction=False)
    n = obs.sum()
    k = min(obs.shape) - 1
    v = float(np.sqrt(chi2 / (n * k)))

    rng = np.random.default_rng(seed)
    draws = rng.multinomial(int(n), (obs / n).ravel(), size=n_boot).reshape(n_boot, *obs.shape)
    boot = []
    for t in draws:
        t = t[t.sum(axis=1) > 0][:, t.sum(axis=0) > 0]
        boot.append(np.sqrt(stats.chi2_contingency(t, correction=False)[0] / (t.sum() * k)))
    lo, hi = np.percentile(boot, [2.5, 97.5])

    row_p = obs.sum(axis=1, keepdims=True) / n
    col_p = obs.sum(axis=0, keepdims=True) / n
    adj = (obs - expected) / np.sqrt(expected * (1 - row_p) * (1 - col_p))
    resid = pd.DataFrame(adj, index=getattr(table, "index", None),
                         columns=getattr(table, "columns", None))
    return TestResult(
        test="Chi-square test of independence", variable=variable,
        group1=f"{obs.shape[0]} categories", group2="default / fully paid",
        n1=int(n), n2=np.nan, statistic_name="chi2", statistic=float(chi2), p_value=float(p),
        dof=float(dof), effect_name="Cramér's V", effect=v, effect_ci_low=float(lo),
        effect_ci_high=float(hi), magnitude=label_cramers_v(v, k),
        assumptions={"min_expected": float(expected.min()),
                     "cells_expected_lt5": int((expected < 5).sum())},
        extra={"adjusted_residuals": resid, "expected": expected})


def ordinal_trend_test(table: pd.DataFrame, variable: str = "") -> TestResult:
    """Linear-by-linear association test for ordered rows x ordered columns.

    For an ordered factor against a binary outcome this is the
    Cochran-Armitage trend test with equally spaced scores. It asks whether
    default rates move monotonically across the ordered categories, which is a
    sharper question than the chi-square test's "do any rates differ".
    """
    obs = np.asarray(table, dtype="float64")
    res = Table(obs).test_ordinal_association()
    return TestResult(
        test="Linear-by-linear trend test", variable=variable,
        group1=f"{obs.shape[0]} ordered categories", group2="default / fully paid",
        n1=int(obs.sum()), n2=np.nan, statistic_name="z", statistic=float(res.zscore),
        p_value=float(res.pvalue))


def cmh_test(tables: list[np.ndarray], variable: str = "", group1: str = "group 1",
             group2: str = "group 2", strata: str = "") -> TestResult:
    """Cochran-Mantel-Haenszel test of conditional independence across strata.

    Each table is 2 x 2: rows = (group 1, group 2), columns = (default, fully paid).
    Reports the Mantel-Haenszel common odds ratio with its interval and the
    Breslow-Day test of homogeneous odds ratios across strata (an assumption
    for interpreting a single common odds ratio).
    """
    tabs = [np.asarray(t, dtype="float64") for t in tables]
    st = StratifiedTable(tabs)
    res = st.test_null_odds(correction=False)
    lo, hi = st.oddsratio_pooled_confint()
    bd = st.test_equal_odds()
    n1 = int(sum(t[0].sum() for t in tabs))
    n2 = int(sum(t[1].sum() for t in tabs))
    return TestResult(
        test="Cochran-Mantel-Haenszel", variable=variable, group1=group1, group2=group2,
        n1=n1, n2=n2, statistic_name="chi2_MH", statistic=float(res.statistic),
        p_value=float(res.pvalue), dof=1.0,
        estimate_name="Mantel-Haenszel common odds ratio",
        estimate=float(st.oddsratio_pooled), estimate_ci_low=float(lo),
        estimate_ci_high=float(hi),
        assumptions={"strata": len(tabs), "breslow_day_p": float(bd.pvalue)},
        extra={"strata_label": strata})


# --------------------------------------------------------------------------- utilities
def adjust_pvalues(p_values, method: str = "holm") -> np.ndarray:
    """Family-wise (``holm``) or false-discovery-rate (``fdr_bh``) adjusted p-values."""
    p = np.asarray(p_values, dtype="float64")
    return multipletests(p, alpha=ALPHA, method=method)[1]


def minimum_detectable_difference(p0: float, n1: int, n2: int, alpha: float = ALPHA,
                                  power: float = 0.8) -> float:
    """Smallest difference in default rates a two-sided z-test detects with ``power``.

    Normal approximation with both groups at base rate ``p0``. It shows how
    small an effect becomes "significant" at a given sample size.
    """
    z = stats.norm.isf(alpha / 2) + stats.norm.ppf(power)
    return float(z * np.sqrt(p0 * (1 - p0) * (1 / n1 + 1 / n2)))


def results_frame(results: list[TestResult]) -> pd.DataFrame:
    """Results as a DataFrame with Holm and Benjamini-Hochberg adjusted p-values."""
    df = pd.DataFrame([r.to_dict() for r in results])
    if len(df):
        df["p_holm"] = adjust_pvalues(df["p_value"], "holm")
        df["p_bh"] = adjust_pvalues(df["p_value"], "fdr_bh")
        df["significant_holm"] = df["p_holm"] < ALPHA
    return df


def _clean(x) -> np.ndarray:
    a = np.asarray(x, dtype="float64")
    return a[np.isfinite(a)]


def _tie_share(x: np.ndarray, y: np.ndarray) -> float:
    """Share of pooled observations that share their value with another one."""
    _, counts = np.unique(np.concatenate([x, y]), return_counts=True)
    return float(counts[counts > 1].sum() / counts.sum())


def _min_expected_2x2(k1, n1, k2, n2) -> float:
    p = (k1 + k2) / (n1 + n2)
    return float(min(n1 * p, n1 * (1 - p), n2 * p, n2 * (1 - p)))
