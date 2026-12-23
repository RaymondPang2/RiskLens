"""Phase 5 research questions: tests, supporting tables and interpretation.

Everything here runs on the Phase 3 **training split** (eligible mature cohort,
issued 2007-06 to 2014-12). Validation and test splits are never read:
:func:`load_training_data` refuses any other file and checks the date range.

Each research question produces a family of *primary* tests (one row each in
the results table). Holm and Benjamini-Hochberg corrections are applied across
all primary tests together; post-hoc pairwise comparisons form their own
families and are corrected within them.

Practical significance uses a business scale: the difference in default rates
between the contrasted groups. Two-proportion tests use their own groups; the
CMH test uses its stratum-adjusted difference; numeric variables use the
highest versus the lowest quartile; categorical variables the highest- versus
lowest-rate segment. A result is
called *material* when it is significant after Holm correction **and** that
difference is at least :data:`~risklens.statistics.hypothesis.MATERIAL_RATE_DIFF`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from risklens import config
from risklens.analytics import bands
from risklens.analytics.metrics import wilson_interval
from risklens.features.engineering import HIGH_UTILIZATION
from risklens.statistics import descriptive as desc
from risklens.statistics import hypothesis as ht
from risklens.statistics.inference import INFERENCE_SOURCE_COLUMNS

TARGET = "default"
TRAIN_FILE = "train.parquet"
TRAIN_LAST_ISSUE = pd.Timestamp("2014-12-01")
GRADES = list("ABCDEFG")
MIN_SEGMENT_LOANS = 1_000  # segments smaller than this are left out of the rate spread

#: Numeric origination variables used for correlation analysis.
CORRELATION_COLUMNS = (
    "int_rate", "sub_grade_num", "fico_score", "dti", "annual_inc", "revol_util",
    "loan_amnt", "installment", "term_months", "credit_history_months", "inq_last_6mths",
    "delinq_2yrs", "pub_rec", "open_acc", "total_acc", "mort_acc", "emp_length_years",
    "loan_to_income", "installment_to_income", "revol_bal_to_income",
)

#: Every column of the training split this module reads.
ANALYSIS_COLUMNS = tuple(dict.fromkeys(
    INFERENCE_SOURCE_COLUMNS + CORRELATION_COLUMNS
    + ("delinq_2yrs", "ever_delinquent_flag", "high_revol_util_flag")))

QUESTIONS = {
    "Q1": "Do borrowers who default have higher debt-to-income ratios?",
    "Q2": "Is loan purpose associated with loan default?",
    "Q3": "Do default rates differ significantly across credit grades?",
    "Q4": "Is annual income associated with loan default?",
    "Q5": "How does revolving credit utilization relate to default risk?",
    "Q6": "Are previous delinquencies associated with higher default rates?",
    "Q7": "How do default rates differ between 36- and 60-month loans in comparable "
          "mature cohorts?",
}


@dataclass
class Hypothesis:
    null: str
    alternative: str
    rationale: str


@dataclass
class QuestionResult:
    key: str
    question: str
    tests: list[tuple[str, ht.TestResult, Hypothesis]]
    rate_gap: ht.TestResult  # business-scale contrast shared by the question's tests
    rate_gap_definition: str
    posthoc: pd.DataFrame | None = None
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)


# --------------------------------------------------------------------------- data
def load_training_data(path: Path | None = None,
                       columns: tuple[str, ...] = ANALYSIS_COLUMNS) -> pd.DataFrame:
    """Read the Phase 3 training split (only the listed columns).

    Raises if asked for any other file, or if the data contains loans issued
    after the training window, so the held-out test split cannot be used by
    mistake.
    """
    path = Path(path or config.PROCESSED_DATA_DIR / TRAIN_FILE)
    if path.name != TRAIN_FILE:
        raise ValueError(f"Phase 5 analyses read only {TRAIN_FILE}, not {path.name}")
    df = pd.read_parquet(path, columns=list(columns))
    if df["issue_d"].max() > TRAIN_LAST_ISSUE:
        raise ValueError("training data contains loans issued after 2014-12")
    if df[TARGET].isna().any():
        raise ValueError("training data contains loans without a final outcome")
    return df


def add_analysis_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Readable units and bands used by the tests (percent scales, log income)."""
    out = df.copy()
    out["dti_pct"] = out["dti"].astype("float64") * 100
    out["revol_util_pct"] = out["revol_util"].astype("float64") * 100
    out["log_annual_inc"] = np.log(out["annual_inc"].astype("float64"))
    out["income_band"] = bands.assign_band(out["annual_inc"], bands.INCOME_BANDS)
    out["dti_band_p4"] = bands.assign_band(out["dti_pct"], bands.DTI_BANDS)
    out["delinq_2yrs_cat"] = pd.cut(out["delinq_2yrs"], [-0.5, 0.5, 1.5, 2.5, np.inf],
                                    labels=["0", "1", "2", "3+"]).astype(str)
    out["term"] = out["term_months"].map({36.0: "36-month", 60.0: "60-month"})
    out["issue_year"] = out["issue_d"].dt.year
    return out


# --------------------------------------------------------------------------- helpers
def _outcome_split(df: pd.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray]:
    d = df.loc[df[col].notna()]
    return (d.loc[d[TARGET] == 1, col].to_numpy("float64"),
            d.loc[d[TARGET] == 0, col].to_numpy("float64"))


def _rate_z(df: pd.DataFrame, mask1: pd.Series, mask2: pd.Series, variable: str,
            g1: str, g2: str) -> ht.TestResult:
    y = df[TARGET]
    return ht.two_proportion_z_test(int(y[mask1].sum()), int(mask1.sum()),
                                    int(y[mask2].sum()), int(mask2.sum()),
                                    variable=variable, group1=g1, group2=g2)


def quartile_contrast(df: pd.DataFrame, col: str, variable: str) -> ht.TestResult:
    """Default rate in the top quartile minus the bottom quartile of ``col``."""
    d = df.loc[df[col].notna()]
    q1, q3 = d[col].quantile([0.25, 0.75])
    return _rate_z(d, d[col] >= q3, d[col] <= q1, variable,
                   f"top quartile (>= {q3:.4g})", f"bottom quartile (<= {q1:.4g})")


def _crosstab(df: pd.DataFrame, col: str, order: list | None = None) -> pd.DataFrame:
    t = pd.crosstab(df[col], df[TARGET]).reindex(columns=[1, 0], fill_value=0)
    t.columns = ["default", "fully_paid"]
    if order is not None:
        t = t.reindex([o for o in order if o in t.index])
    return t


def _pairwise(df: pd.DataFrame, col: str, pairs: list[tuple[str, str]] | None = None,
              one_vs_rest: bool = False) -> pd.DataFrame:
    """Post-hoc two-proportion z-tests with Holm and BH adjustment within the family."""
    tests = []
    if one_vs_rest:
        for level in sorted(df[col].unique()):
            m = df[col] == level
            tests.append(_rate_z(df, m, ~m, col, level, "all other loans"))
    else:
        for a, b in pairs:
            tests.append(_rate_z(df, df[col] == a, df[col] == b, col, a, b))
    out = ht.results_frame(tests)
    out["rate1"] = [t.extra["rate1"] for t in tests]
    out["rate2"] = [t.extra["rate2"] for t in tests]
    out["risk_ratio"] = [t.extra["risk_ratio"] for t in tests]
    out["material"] = out["significant_holm"] & (out["estimate"].abs() >= ht.MATERIAL_RATE_DIFF)
    return out


def _spread_contrast(rates: pd.DataFrame, df: pd.DataFrame, col: str) -> ht.TestResult:
    """Highest- versus lowest-rate segment among segments with enough loans."""
    big = rates.loc[rates["loans"] >= MIN_SEGMENT_LOANS]
    hi = big.loc[big["default_rate"].idxmax(), col]
    lo = big.loc[big["default_rate"].idxmin(), col]
    return _rate_z(df, df[col] == hi, df[col] == lo, col, str(hi), str(lo))


# --------------------------------------------------------------------------- questions
def q1_dti(df: pd.DataFrame) -> QuestionResult:
    x, y = _outcome_split(df, "dti_pct")
    welch = ht.welch_t_test(x, y, variable="DTI (%)")
    mwu = ht.mann_whitney_u(x, y, variable="DTI (%)")
    return QuestionResult(
        "Q1", QUESTIONS["Q1"],
        tests=[
            ("Mean DTI, defaulted vs fully paid", welch, Hypothesis(
                "Mean DTI is the same for defaulted and fully paid loans.",
                "Mean DTI differs between defaulted and fully paid loans.",
                "Compares means of a continuous variable between two independent groups; "
                "Welch's version does not assume equal variances or equal group sizes "
                "(the groups are 14% / 86% of loans).")),
            ("DTI distribution, defaulted vs fully paid", mwu, Hypothesis(
                "DTI of a random defaulted loan is equally likely to be above or below that "
                "of a random fully paid loan (P(X > Y) = 0.5).",
                "P(X > Y) differs from 0.5.",
                "Rank-based check that does not depend on means or normality; its effect size "
                "(probability of superiority) is the variable's stand-alone AUC.")),
        ],
        rate_gap=quartile_contrast(df, "dti_pct", "DTI (%)"),
        rate_gap_definition="default rate, top DTI quartile minus bottom quartile",
        tables={
            "descriptive": desc.describe_by_outcome(df, ["dti_pct"]),
            "by_band": desc.conditional_default_rates(
                df, "dti_band_p4", order=bands.band_labels(bands.DTI_BANDS)),
            "by_decile": desc.quantile_default_rates(df, "dti_pct"),
        })


def q2_purpose(df: pd.DataFrame) -> QuestionResult:
    tab = _crosstab(df, "purpose")
    chi = ht.chi_square_independence(tab, variable="purpose")
    rates = desc.conditional_default_rates(df, "purpose").sort_values(
        "default_rate", ascending=False, ignore_index=True)
    return QuestionResult(
        "Q2", QUESTIONS["Q2"],
        tests=[("Purpose x default", chi, Hypothesis(
            "Loan purpose and default are independent (every purpose has the same default "
            "rate).",
            "Default rates differ across at least two purposes.",
            "Two categorical variables (14 purposes x 2 outcomes): the chi-square test of "
            "independence is the standard test; every expected cell count is large."))],
        rate_gap=_spread_contrast(rates, df, "purpose"),
        rate_gap_definition=(f"highest- minus lowest-rate purpose (purposes with at least "
                             f"{MIN_SEGMENT_LOANS:,} loans)"),
        posthoc=_pairwise(df, "purpose", one_vs_rest=True),
        tables={"by_purpose": rates,
                "residuals": chi.extra["adjusted_residuals"].reset_index()})


def q3_grade(df: pd.DataFrame) -> QuestionResult:
    tab = _crosstab(df, "grade", GRADES)
    chi = ht.chi_square_independence(tab, variable="grade")
    trend = ht.ordinal_trend_test(tab, variable="grade (A-G)")
    return QuestionResult(
        "Q3", QUESTIONS["Q3"],
        tests=[
            ("Grade x default", chi, Hypothesis(
                "Default rates are the same in every grade.",
                "Default rates differ between at least two grades.",
                "Categorical grade against a binary outcome: chi-square test of "
                "independence.")),
            ("Trend across grades A-G", trend, Hypothesis(
                "No linear trend in default rates across the ordered grades.",
                "Default rates change monotonically from A to G.",
                "Grades are ordered; the linear-by-linear (Cochran-Armitage) test uses the "
                "ordering and tests the specific dose-response pattern.")),
        ],
        rate_gap=_rate_z(df, df["grade"] == "G", df["grade"] == "A", "grade", "G", "A"),
        rate_gap_definition="default rate, grade G minus grade A",
        posthoc=_pairwise(df, "grade", pairs=list(zip(GRADES[1:], GRADES[:-1]))),
        tables={"by_grade": desc.conditional_default_rates(df, "grade", order=GRADES)})


def q4_income(df: pd.DataFrame) -> QuestionResult:
    xl, yl = _outcome_split(df, "log_annual_inc")
    welch = ht.welch_t_test(xl, yl, variable="log annual income")
    welch.extra["geometric_mean_ratio"] = float(np.exp(welch.estimate))
    welch.extra["gmr_ci_low"] = float(np.exp(welch.estimate_ci_low))
    welch.extra["gmr_ci_high"] = float(np.exp(welch.estimate_ci_high))
    x, y = _outcome_split(df, "annual_inc")
    mwu = ht.mann_whitney_u(x, y, variable="annual income ($)")
    return QuestionResult(
        "Q4", QUESTIONS["Q4"],
        tests=[
            ("Mean log income, defaulted vs fully paid", welch, Hypothesis(
                "Mean log income is the same for defaulted and fully paid loans "
                "(equal geometric means).",
                "Mean log income differs between the groups.",
                "Income is extremely right-skewed (a few incomes in the millions); on the log "
                "scale it is close to symmetric, so a Welch t-test of log income compares "
                "geometric means and is not dominated by outliers.")),
            ("Income distribution, defaulted vs fully paid", mwu, Hypothesis(
                "P(income of a defaulted loan > income of a fully paid loan) = 0.5.",
                "That probability differs from 0.5.",
                "Rank-based and unaffected by the extreme right tail, so it is run on raw "
                "income (ranks are the same on any monotone scale).")),
        ],
        rate_gap=quartile_contrast(df, "annual_inc", "annual income ($)"),
        rate_gap_definition="default rate, top income quartile minus bottom quartile",
        tables={
            "descriptive": desc.describe_by_outcome(df, ["annual_inc", "log_annual_inc"]),
            "by_band": desc.conditional_default_rates(
                df, "income_band", order=bands.band_labels(bands.INCOME_BANDS)),
            "by_decile": desc.quantile_default_rates(df, "annual_inc"),
        })


def q5_revol_util(df: pd.DataFrame) -> QuestionResult:
    x, y = _outcome_split(df, "revol_util_pct")
    welch = ht.welch_t_test(x, y, variable="revolving utilization (%)")
    mwu = ht.mann_whitney_u(x, y, variable="revolving utilization (%)")
    d = df.loc[df["revol_util"].notna()]
    hi = d["high_revol_util_flag"] == 1
    z = _rate_z(d, hi, ~hi, f"revolving utilization >= {HIGH_UTILIZATION:.0%}",
                f">= {HIGH_UTILIZATION:.0%}", f"< {HIGH_UTILIZATION:.0%}")
    return QuestionResult(
        "Q5", QUESTIONS["Q5"],
        tests=[
            ("Mean utilization, defaulted vs fully paid", welch, Hypothesis(
                "Mean revolving utilization is the same for defaulted and fully paid loans.",
                "Mean utilization differs between the groups.",
                "Continuous, bounded and roughly symmetric variable in two independent "
                "groups of unequal size: Welch t-test.")),
            ("Utilization distribution, defaulted vs fully paid", mwu, Hypothesis(
                "P(utilization of a defaulted loan > that of a fully paid loan) = 0.5.",
                "That probability differs from 0.5.",
                "Rank-based complement to the t-test (utilization has a spike at 0% and a "
                "tail above 100%).")),
            (f"Default rate, utilization >= {HIGH_UTILIZATION:.0%} vs below", z, Hypothesis(
                "Borrowers at or above 75% utilization default at the same rate as "
                "borrowers below it.",
                "The two default rates differ.",
                "Compares two independent proportions at the Phase 3 high-utilization "
                "threshold, which is how a credit policy rule would use the variable.")),
        ],
        rate_gap=quartile_contrast(df, "revol_util_pct", "revolving utilization (%)"),
        rate_gap_definition="default rate, top utilization quartile minus bottom quartile",
        tables={
            "descriptive": desc.describe_by_outcome(df, ["revol_util_pct"]),
            "by_decile": desc.quantile_default_rates(df, "revol_util_pct"),
        })


def q6_delinquency(df: pd.DataFrame) -> QuestionResult:
    f = df["delinq_2yrs_flag"] == 1
    z2 = _rate_z(df, f, ~f, "delinquency in last 2 years", "1+ delinquencies", "none")
    e = df["ever_delinquent_flag"] == 1
    ze = _rate_z(df, e, ~e, "any delinquency on file", "delinquency on file", "none on file")
    order = ["0", "1", "2", "3+"]
    tab = _crosstab(df, "delinq_2yrs_cat", order)
    chi = ht.chi_square_independence(tab, variable="delinquencies in last 2 years (0-3+)")
    trend = ht.ordinal_trend_test(tab, variable="delinquencies in last 2 years (0-3+)")
    return QuestionResult(
        "Q6", QUESTIONS["Q6"],
        tests=[
            ("Default rate, 2-year delinquency vs none", z2, Hypothesis(
                "Borrowers with a 30+ day delinquency in the last 2 years default at the same "
                "rate as borrowers without one.",
                "The two default rates differ.",
                "Two independent proportions with large counts in every cell: two-proportion "
                "z-test (equivalent to a 2x2 chi-square test).")),
            ("Delinquency count (0/1/2/3+) x default", chi, Hypothesis(
                "Default rate is the same for 0, 1, 2 and 3+ recent delinquencies.",
                "Default rates differ between at least two count groups.",
                "Checks whether the count, not just its presence, is associated with "
                "default; the 3+ group pools a sparse tail.")),
            ("Trend across delinquency counts", trend, Hypothesis(
                "No linear trend in default rates across 0, 1, 2, 3+ delinquencies.",
                "Default rates change monotonically with the count.",
                "Ordered categories: linear-by-linear trend test.")),
            ("Default rate, any delinquency on file vs none", ze, Hypothesis(
                "Borrowers with any delinquency on file default at the same rate as "
                "borrowers with none.",
                "The two default rates differ.",
                "Same design as the 2-year test, on the broader 'ever delinquent' flag "
                "(45.6% of training loans).")),
        ],
        rate_gap=z2,
        rate_gap_definition="default rate, 1+ delinquencies in 2 years minus none",
        tables={
            "by_count": desc.conditional_default_rates(df, "delinq_2yrs_cat", order=order),
            "by_flag": desc.conditional_default_rates(df, "delinq_2yrs_flag"),
            "by_ever_flag": desc.conditional_default_rates(df, "ever_delinquent_flag"),
        })


def comparable_term_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Loans issued in months in which both 36- and 60-month loans were issued."""
    month = df["issue_d"].dt.to_period("M")
    both = df.groupby(month)["term_months"].nunique()
    months = both.index[both == 2]
    return df.loc[month.isin(months)]


def mh_risk_difference(tables: list[np.ndarray]) -> float:
    """Mantel-Haenszel weighted difference in default rates across 2x2 strata."""
    num = den = 0.0
    for t in tables:
        t = np.asarray(t, dtype="float64")
        n1, n2 = t[0].sum(), t[1].sum()
        w = n1 * n2 / (n1 + n2)
        num += w * (t[0, 0] / n1 - t[1, 0] / n2)
        den += w
    return num / den


def q7_term(df: pd.DataFrame) -> QuestionResult:
    c = comparable_term_cohort(df)
    long = c["term"] == "60-month"
    z = _rate_z(c, long, ~long, "term", "60-month", "36-month")
    tables, labels = [], []
    for (g, yr), s in c.groupby(["grade", "issue_year"]):
        t = _crosstab(s, "term", ["60-month", "36-month"])
        if len(t) == 2:
            tables.append(t.to_numpy())
            labels.append(f"{g}-{yr}")
    cmh = ht.cmh_test(tables, variable="term", group1="60-month", group2="36-month",
                      strata="grade x issue year")
    cmh.extra["mh_risk_difference"] = mh_risk_difference(tables)
    by_grade = (c.groupby(["grade", "term"])[TARGET]
                .agg(loans="size", defaults="sum").reset_index())
    by_grade["default_rate"] = by_grade["defaults"] / by_grade["loans"]
    by_grade["ci_low"], by_grade["ci_high"] = wilson_interval(
        by_grade["defaults"], by_grade["loans"])
    rates_int = c.groupby(["grade", "term"])["int_rate"].mean().rename("mean_int_rate")
    by_grade = by_grade.merge(rates_int.reset_index(), on=["grade", "term"])
    first, last = c["issue_d"].min(), c["issue_d"].max()
    return QuestionResult(
        "Q7", QUESTIONS["Q7"],
        tests=[
            ("Default rate, 60- vs 36-month (same issue months)", z, Hypothesis(
                "60-month and 36-month loans issued in the same months default at the same "
                "rate.",
                "The two default rates differ.",
                "Two independent proportions. Restricting both terms to the months in which "
                "both were issued (and both fully matured) removes differences in vintage "
                "and maturity between the groups.")),
            ("60- vs 36-month within grade x issue year (CMH)", cmh, Hypothesis(
                "Within every grade x issue-year stratum, term and default are independent "
                "(common odds ratio = 1).",
                "The common odds ratio differs from 1.",
                "60-month loans are concentrated in lower grades. The Cochran-Mantel-Haenszel "
                "test compares terms within strata of grade and vintage, so the grade mix "
                "and the economic cycle cannot explain the difference.")),
        ],
        rate_gap=z,
        rate_gap_definition="default rate, 60-month minus 36-month (same issue months)",
        tables={"by_grade": by_grade,
                "cohort": pd.DataFrame([{
                    "first_issue_month": first.strftime("%Y-%m"),
                    "last_issue_month": last.strftime("%Y-%m"),
                    "loans": len(c), "loans_60": int(long.sum()),
                    "loans_36": int((~long).sum()), "cmh_strata": len(tables)}])})


QUESTION_FUNCS = (q1_dti, q2_purpose, q3_grade, q4_income, q5_revol_util, q6_delinquency,
                  q7_term)


# --------------------------------------------------------------------------- results table
def interpret(test: ht.TestResult) -> str:
    """Plain-language description of a result, built from its own numbers."""
    e = test.extra
    if test.test == "Welch t-test":
        if "geometric_mean_ratio" in e:
            return (f"Geometric mean income of defaulted loans is "
                    f"{e['geometric_mean_ratio']:.3f} times that of fully paid loans "
                    f"(95% CI {e['gmr_ci_low']:.3f}-{e['gmr_ci_high']:.3f}); "
                    f"Cohen's d = {test.effect:.3f} ({test.magnitude}).")
        return (f"Mean {test.variable}: {e['mean1']:.2f} (default) vs {e['mean2']:.2f} "
                f"(fully paid), difference {test.estimate:+.2f} (95% CI "
                f"{test.estimate_ci_low:+.2f} to {test.estimate_ci_high:+.2f}); "
                f"Cohen's d = {test.effect:.3f} ({test.magnitude}).")
    if test.test == "Mann-Whitney U":
        return (f"A random defaulted loan has the higher {test.variable} with probability "
                f"{e['auc']:.3f} (0.5 = no difference); medians {e['median1']:.4g} vs "
                f"{e['median2']:.4g}; rank-biserial r = {test.effect:.3f} ({test.magnitude}).")
    if test.test == "Two-proportion z-test":
        return (f"Default rate {e['rate1']:.2%} ({test.group1}, n = {test.n1:,}) vs "
                f"{e['rate2']:.2%} ({test.group2}, n = {test.n2:,}): "
                f"{test.estimate * 100:+.2f} pp (95% CI {test.estimate_ci_low * 100:+.2f} to "
                f"{test.estimate_ci_high * 100:+.2f}), risk ratio {e['risk_ratio']:.2f}; "
                f"Cohen's h = {test.effect:.3f} ({test.magnitude}).")
    if test.test == "Chi-square test of independence":
        return (f"Cramér's V = {test.effect:.3f} (95% CI {test.effect_ci_low:.3f}-"
                f"{test.effect_ci_high:.3f}, {test.magnitude}).")
    if test.test == "Linear-by-linear trend test":
        direction = "rise" if test.statistic < 0 else "fall"
        return (f"Default rates {direction} steadily along the ordering "
                f"(z = {test.statistic:.1f}).")
    if test.test == "Cochran-Mantel-Haenszel":
        return (f"Within {test.assumptions['strata']} grade x issue-year strata, the common "
                f"odds ratio of default for 60- vs 36-month loans is {test.estimate:.2f} "
                f"(95% CI {test.estimate_ci_low:.2f}-{test.estimate_ci_high:.2f}); "
                f"Mantel-Haenszel rate difference {e['mh_risk_difference'] * 100:+.2f} pp; "
                f"Breslow-Day homogeneity p = {test.assumptions['breslow_day_p']:.3g}.")
    return ""


def results_table(questions: list[QuestionResult]) -> pd.DataFrame:
    """One row per primary test, with multiple-comparison corrections and verdicts."""
    rows, tests = [], []
    for q in questions:
        for label, t, h in q.tests:
            tests.append(t)
            # A test of two proportions carries its own gap; the CMH test its
            # stratum-adjusted gap; the other tests share the question's contrast.
            if t.test == "Two-proportion z-test":
                gap = (t.estimate, t.estimate_ci_low, t.estimate_ci_high,
                       f"default rate, {t.group1} minus {t.group2}")
            elif t.test == "Cochran-Mantel-Haenszel":
                gap = (t.extra["mh_risk_difference"], np.nan, np.nan,
                       (f"Mantel-Haenszel weighted difference in default rates, {t.group1} "
                       f"minus {t.group2}, within {t.extra['strata_label']} strata"))
            else:
                g = q.rate_gap
                gap = (g.estimate, g.estimate_ci_low, g.estimate_ci_high,
                       q.rate_gap_definition)
            rows.append({"question": q.key, "comparison": label,
                         "h0": h.null, "h1": h.alternative, "why_this_test": h.rationale,
                         "rate_gap": gap[0], "rate_gap_ci_low": gap[1],
                         "rate_gap_ci_high": gap[2], "rate_gap_definition": gap[3],
                         "interpretation": interpret(t)})
    out = pd.concat([pd.DataFrame(rows), ht.results_frame(tests)], axis=1)
    out.insert(0, "test_id", [f"T{i:02d}" for i in range(1, len(out) + 1)])
    out["material"] = out["significant_holm"] & (out["rate_gap"].abs()
                                                 >= ht.MATERIAL_RATE_DIFF)
    out["verdict"] = np.select(
        [out["material"], out["significant_holm"]],
        ["significant and material", "significant, below materiality threshold"],
        "not significant after Holm correction")
    return out


@dataclass
class StatisticalAnalysis:
    questions: list[QuestionResult]
    results: pd.DataFrame
    correlation_with_target: pd.DataFrame
    pearson: pd.DataFrame
    spearman: pd.DataFrame
    mde: pd.DataFrame
    data_summary: dict


def minimum_detectable_table(df: pd.DataFrame) -> pd.DataFrame:
    """Detectable default-rate difference at 80% power for this and smaller samples."""
    p0 = df[TARGET].mean()
    rows = []
    for n in (1_000, 10_000, 100_000, len(df)):
        n1 = n2 = n // 2
        rows.append({"total_loans": n, "per_group": n1,
                     "min_detectable_diff": ht.minimum_detectable_difference(p0, n1, n2)})
    return pd.DataFrame(rows)


def run_all(df: pd.DataFrame) -> StatisticalAnalysis:
    """Run every research question and the correlation analysis."""
    data = add_analysis_columns(df)
    questions = [f(data) for f in QUESTION_FUNCS]
    cols = list(CORRELATION_COLUMNS)
    return StatisticalAnalysis(
        questions=questions,
        results=results_table(questions),
        correlation_with_target=desc.correlation_with_target(data, cols),
        pearson=desc.correlation_matrix(data, cols + [TARGET], "pearson"),
        spearman=desc.correlation_matrix(data, cols + [TARGET], "spearman"),
        mde=minimum_detectable_table(data),
        data_summary={
            "file": TRAIN_FILE, "loans": len(data), "defaults": int(data[TARGET].sum()),
            "default_rate": float(data[TARGET].mean()),
            "first_issue_month": data["issue_d"].min().strftime("%Y-%m"),
            "last_issue_month": data["issue_d"].max().strftime("%Y-%m"),
        })
