"""Cross-check the dashboard against the Phase 4 and Phase 7 results.

Every :class:`Check` holds the same question in two forms: SQL on the star
schema and DAX on the open Power BI model. Both are compared with a reference
that uses neither: the published Phase 4 and Phase 7 tables, or a pandas
calculation from ``raw.loans``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from risklens import config
from risklens.analytics import bands
from risklens.analytics.validation import derive, read_raw
from risklens.dashboard.measures import MEASURES
from risklens.dashboard.model_results import EXPLAINABILITY_DIR, PREDICTIONS, build_curves
from risklens.dashboard.semantic_model import RELATIONSHIPS
from risklens.evaluation.holdout import EVALUATION_DIR

PHASE4 = config.PROJECT_ROOT / "reports" / "analytics"
TOLERANCE = 1e-6  # relative; 0.0001% of the value
MATURE = "count(default_flag)"


@dataclass(frozen=True)
class Check:
    name: str
    keys: tuple[str, ...]
    values: tuple[str, ...]
    sql: str
    dax: str
    reference: Callable[[], pd.DataFrame]
    source: str


def _phase4(name: str, rename: dict[str, str]) -> Callable[[], pd.DataFrame]:
    # select before renaming: some files hold both "loans" and "eligible_loans"
    return lambda: pd.read_csv(PHASE4 / f"{name}.csv")[list(rename)].rename(columns=rename)


def _segment_check(name: str, join: str, sql_key: str, dax_key: str, query: str, key: str) -> Check:
    reference = _phase4(query, {key: "segment", "eligible_loans": "loans", "defaults": "defaults",
                                "default_rate": "rate"})
    return Check(
        name, ("segment",), ("loans", "defaults", "rate"),
        f"SELECT {sql_key} AS segment, {MATURE} AS loans, sum(default_flag) AS defaults, "
        f"avg(default_flag) AS rate FROM vw_pbi_fact_loan f JOIN {join} "
        f"WHERE f.default_flag IS NOT NULL GROUP BY 1",
        f"EVALUATE FILTER ( SUMMARIZECOLUMNS ( {dax_key}, \"loans\", [Mature-Cohort Loans], "
        '"defaults", [Observed Defaults], "rate", [Observed Default Rate] ), [loans] > 0 )',
        # a segment without mature loans has no default rate, so it has no row
        lambda: reference().query("loans > 0"), f"Phase 4 query {query}")


def _band_join(band_type: str, fk: str) -> str:
    return f"vw_pbi_dim_band b ON b.band_type = '{band_type}' AND b.band_order = f.{fk}"


def _totals_reference() -> pd.DataFrame:
    k = pd.read_csv(PHASE4 / "01_portfolio_kpis.csv").iloc[0]
    return pd.DataFrame([{
        "loans": k.total_loans, "amount": k.total_originated_amount, "avg_amount": k.avg_loan_amount,
        "avg_rate": k.avg_int_rate_pct / 100, "weighted_rate": k.amount_weighted_int_rate_pct / 100,
        "avg_dti": k.avg_dti_pct / 100, "outstanding": k.outstanding_principal,
        "unresolved": k.unresolved_loans, "mature": k.eligible_loans,
        "defaults": k.eligible_defaults, "default_rate": k.eligible_default_rate,
        "ci_low": k.eligible_default_rate_ci_low, "ci_high": k.eligible_default_rate_ci_high}])


def _model_reference() -> pd.DataFrame:
    m = pd.read_csv(EVALUATION_DIR / "test_metrics.csv").set_index("threshold_name").loc["frozen"]
    return pd.DataFrame([{
        "scored": m.loans, "mean_pd": m.mean_predicted, "observed": m.observed_rate,
        "gap": m.calibration_gap, "flagged": m.tp + m.fp, "flagged_share": m.flagged_share,
        "tp": m.tp, "fp": m.fp, "precision": m.precision, "recall": m.recall, "f1": m.f1,
        "roc_auc": m.roc_auc, "pr_auc": m.pr_auc, "brier": m.brier,
        "threshold": m.threshold}])


TEST_VALUES = ("loans", "predicted", "observed", "flagged_share", "precision", "recall")


def _test_segment_sql(key: str, join: str) -> str:
    flagged = "count(*) FILTER (WHERE model_flag = 'Flagged')"
    hit = "count(*) FILTER (WHERE model_flag = 'Flagged' AND default_flag = 1)"
    return (f"SELECT {key} AS segment, count(*) AS loans, avg(predicted_pd) AS predicted, "
            f"avg(default_flag) AS observed, {flagged}::float8 / count(*) AS flagged_share, "
            f"{hit}::float8 / nullif({flagged}, 0) AS precision, "
            f"{hit}::float8 / nullif(sum(default_flag), 0) AS recall "
            f"FROM vw_pbi_fact_test_score f JOIN {join} GROUP BY 1")


def _test_segment_dax(column: str) -> str:
    return (f"EVALUATE FILTER ( SUMMARIZECOLUMNS ( {column}, \"loans\", [Scored Test Loans], "
            '"predicted", [Average Predicted PD], "observed", [Observed Default Rate (Test)], '
            '"flagged_share", [High-Risk Share], "precision", [Precision], "recall", [Recall] ), '
            "[loans] > 0 )")


def _test_segments(dimension: str) -> pd.DataFrame:
    s = pd.read_csv(EVALUATION_DIR / "test_segments.csv")
    return s[s["dimension"] == dimension].rename(columns={
        "mean_predicted": "predicted", "default_rate": "observed"})[["segment", *TEST_VALUES]]


def _grade_shares() -> pd.DataFrame:
    g = pd.read_csv(PHASE4 / "06_default_by_grade.csv")
    return pd.DataFrame({"segment": g["grade"], "mature_share": g["eligible_loans"] / g["loans"],
                         "loan_share": g["eligible_loans"] / g["eligible_loans"].sum(),
                         "default_share": g["defaults"] / g["defaults"].sum()})


def _curve_totals() -> pd.DataFrame:
    curves = build_curves(pd.read_parquet(PREDICTIONS),
                          pd.read_csv(EVALUATION_DIR / "test_reliability.csv"))
    return curves.groupby(["curve", "series"])["y"].agg(points="size", total="sum").reset_index()


def _shap_ranked() -> pd.DataFrame:
    s = pd.read_csv(EXPLAINABILITY_DIR / "shap_importance_full.csv")["mean_abs_shap"]
    return pd.DataFrame({"rank": range(1, len(s) + 1), "shap": s.sort_values(ascending=False).to_numpy()})


#: Rules on the open model itself: name -> (DAX returning one number, expected value).
MODEL_RULES = {
    "Measures in a valid state": (
        'EVALUATE ROW ( "n", COUNTROWS ( FILTER ( INFO.VIEW.MEASURES (), [State] = "Valid" ) ) )',
        len(MEASURES)),
    "Active many-to-one, single-direction relationships": (
        ('EVALUATE ROW ( "n", COUNTROWS ( FILTER ( INFO.VIEW.RELATIONSHIPS (), [IsActive] '
        '&& [State] = "Ready" && [FromCardinality] = "Many" && [ToCardinality] = "One" '
        '&& [CrossFilteringBehavior] = "OneDirection" ) ) )'), len(RELATIONSHIPS)),
    "Fact rows without a match, summed over all relationships": (
        'EVALUATE ROW ( "n", 0 + ' + " + ".join(
            f"COUNTROWS ( FILTER ( '{fact}', ISBLANK ( RELATED ( '{dim}'[{key}] ) ) ) )"
            for fact, _, dim, key in RELATIONSHIPS) + " )", 0),
    "Unresolved loans that carry a default flag": (
        ("EVALUATE ROW ( \"n\", 0 + COUNTROWS ( FILTER ( 'Loans', 'Loans'[Outcome] = \"unresolved\" "
        "&& NOT ISBLANK ( 'Loans'[Default Flag] ) ) ) )"), 0),
    "Loans outside the mature cohort that carry a default flag": (
        ("EVALUATE ROW ( \"n\", 0 + COUNTROWS ( FILTER ( 'Loans', NOT RELATED ( "
        "'Population'[Is Mature Cohort] ) && NOT ISBLANK ( 'Loans'[Default Flag] ) ) ) )"), 0),
}


CHECKS = (    Check("Portfolio and default totals", (), (
        "loans", "amount", "avg_amount", "avg_rate", "weighted_rate", "avg_dti", "outstanding",
        "unresolved", "mature", "defaults", "default_rate", "ci_low", "ci_high"),
        f"""SELECT count(*) AS loans, sum(loan_amount) AS amount, avg(loan_amount) AS avg_amount,
            avg(interest_rate) AS avg_rate,
            sum(loan_amount * interest_rate) / sum(loan_amount) AS weighted_rate,
            avg(dti) AS avg_dti, sum(outstanding_principal) AS outstanding,
            count(*) FILTER (WHERE outcome = 'unresolved') AS unresolved,
            {MATURE} AS mature, sum(default_flag) AS defaults, avg(default_flag) AS default_rate,
            wilson_lower(sum(default_flag), {MATURE}) AS ci_low,
            wilson_upper(sum(default_flag), {MATURE}) AS ci_high FROM vw_pbi_fact_loan""",
        'EVALUATE ROW ( "loans", [Total Loans], "amount", [Total Originated Principal], '
        '"avg_amount", [Average Loan Amount], "avg_rate", [Average Interest Rate], '
        '"weighted_rate", [Amount-Weighted Interest Rate], "avg_dti", [Average DTI], '
        '"outstanding", [Outstanding Principal at Snapshot], "unresolved", [Unresolved Loans], '
        '"mature", [Mature-Cohort Loans], "defaults", [Observed Defaults], '
        '"default_rate", [Observed Default Rate], "ci_low", [Default Rate CI Low], '
        '"ci_high", [Default Rate CI High] )',
        _totals_reference, "Phase 4 query 01_portfolio_kpis"),
    _segment_check("Default rate by grade", "vw_pbi_dim_grade g USING (sub_grade)",
                   "g.grade", "'Grade'[Grade]", "06_default_by_grade", "grade"),
    _segment_check("Default rate by purpose", "dim_purpose p USING (purpose)",
                   "p.purpose_label", "'Purpose'[Purpose]", "08_default_by_purpose", "purpose_label"),
    _segment_check("Default rate by income", _band_join("income", "income_band_order"),
                   "b.band_label", "'Income Band'[Income Band]", "09_default_by_income_band",
                   "income_band"),
    _segment_check("Default rate by DTI", _band_join("dti", "dti_band_order"),
                   "b.band_label", "'DTI Band'[DTI Band]", "10_default_by_dti_band", "dti_band"),
    _segment_check("Default rate by loan amount", _band_join("loan_amount", "loan_amount_band_order"),
                   "b.band_label", "'Loan Amount Band'[Loan Amount Band]",
                   "11_default_by_loan_amount_band", "loan_amount_band"),
    _segment_check("Default rate by state", "dim_state s USING (state_code)", "s.state_name",
                   "'State'[State]", "18_state_exposure", "state_name"),
    Check("Loans by population", ("segment",), ("loans", "amount"),
          "SELECT population_status AS segment, count(*) AS loans, sum(loan_amount) AS amount "
          "FROM vw_pbi_fact_loan GROUP BY 1",
          "EVALUATE SUMMARIZECOLUMNS ( 'Population'[Population Key], \"loans\", [Total Loans], "
          '"amount", [Total Originated Principal] )',
          _phase4("02_population_funnel", {"population_status": "segment", "loans": "loans",
                                           "originated_amount": "amount"}),
          "Phase 4 query 02_population_funnel"),
    Check("Mature share and risk concentration by grade", ("segment",),
          ("mature_share", "loan_share", "default_share"),
          f"SELECT grade AS segment, {MATURE}::float8 / count(*) AS mature_share, "
          f"{MATURE} / sum({MATURE}) OVER () AS loan_share, "
          "sum(default_flag)::float8 / sum(sum(default_flag)) OVER () AS default_share "
          "FROM vw_pbi_fact_loan JOIN vw_pbi_dim_grade USING (sub_grade) GROUP BY 1",
          "EVALUATE SUMMARIZECOLUMNS ( 'Grade'[Grade], \"mature_share\", [Mature Share of Loans], "
          '"loan_share", [Share of Mature Loans], "default_share", [Share of Defaults] )',
          lambda: _grade_shares(), "Phase 4 query 06_default_by_grade"),
    Check("Default rate by issue year and term", ("year", "term"), ("loans", "defaults", "rate"),
          f"SELECT extract(year FROM issue_date)::int AS year, term_months AS term, {MATURE} AS loans, "
          "sum(default_flag) AS defaults, avg(default_flag) AS rate FROM vw_pbi_fact_loan "
          "WHERE default_flag IS NOT NULL GROUP BY 1, 2",
          "EVALUATE FILTER ( SUMMARIZECOLUMNS ( 'Date'[Year], 'Term'[Term Key], "
          '"loans", [Mature-Cohort Loans], "defaults", [Observed Defaults], '
          '"rate", [Observed Default Rate] ), [loans] > 0 )',
          _phase4("14_vintage_default_rates", {
              "issue_year": "year", "term_months": "term", "eligible_loans": "loans",
              "defaults": "defaults", "default_rate": "rate"}), "Phase 4 query 14_vintage_default_rates"),
    Check("Originations and growth by year", ("year",),
          ("loans", "amount", "growth", "months", "prior"),
          """SELECT year, loans, amount, CASE WHEN months = lag(months) OVER (ORDER BY year)
                THEN amount / lag(amount) OVER (ORDER BY year) - 1 END AS growth,
                months, lag(amount) OVER (ORDER BY year) AS prior
             FROM (SELECT extract(year FROM issue_date)::int AS year, count(*) AS loans,
                          sum(loan_amount) AS amount, count(DISTINCT issue_date) AS months
                   FROM vw_pbi_fact_loan GROUP BY 1) y""",
          "EVALUATE SUMMARIZECOLUMNS ( 'Date'[Year], \"loans\", [Total Loans], "
          '"amount", [Total Originated Principal], "growth", [YoY Origination Growth], '
          '"months", [Months With Originations], "prior", [Originated Principal, Prior Year] )',
          lambda: _phase4("05_origination_annual", {
              "issue_year": "year", "loans": "loans", "originated_amount": "amount",
              "amount_yoy_growth": "growth", "months_with_originations": "months"})().assign(
              growth=lambda d: d.growth.mask(d.year == 2008), prior=lambda d: d.amount.shift()),  # partial base year, blank by design
          "Phase 4 query 05_origination_annual"),
    Check("Concentration by grade", ("segment",), ("share",),
          "SELECT grade AS segment, sum(loan_amount) / sum(sum(loan_amount)) OVER () AS share "
          "FROM vw_pbi_fact_loan JOIN vw_pbi_dim_grade USING (sub_grade) GROUP BY 1",
          "EVALUATE SUMMARIZECOLUMNS ( 'Grade'[Grade], \"share\", [Portfolio Concentration %] )",
          lambda: _exposure("grade"), "Phase 4 query 16_exposure_by_segment"),
    Check("Predicted and observed default by PD band", ("segment",), ("loans", "predicted", "observed"),
          "SELECT b.band_label AS segment, count(*) AS loans, avg(predicted_pd) AS predicted, "
          "avg(default_flag) AS observed FROM vw_pbi_fact_test_score f JOIN "
          + _band_join("predicted_pd", "pd_band_order") + " GROUP BY 1",
          "EVALUATE SUMMARIZECOLUMNS ( 'PD Band'[PD Band], \"loans\", [Scored Test Loans], "
          '"predicted", [Average Predicted PD], "observed", [Observed Default Rate (Test)] )',
          lambda: pd.read_csv(EVALUATION_DIR / "test_pd_bands.csv").rename(columns={
              "band": "segment", "mean_predicted": "predicted", "observed_rate": "observed"})[
              ["segment", "loans", "predicted", "observed"]], "Phase 7 test_pd_bands.csv"),
    Check("Test predictions by grade", ("segment",), TEST_VALUES,
          _test_segment_sql("g.grade", "vw_pbi_dim_grade g USING (sub_grade)"),
          _test_segment_dax("'Grade'[Grade]"), lambda: _test_segments("grade"),
          "Phase 7 test_segments.csv"),
    Check("Test predictions by income", ("segment",), TEST_VALUES,
          _test_segment_sql("b.band_label", _band_join("income", "income_band_order")),
          _test_segment_dax("'Income Band'[Income Band]"), lambda: _test_segments("income"),
          "Phase 7 test_segments.csv"),
    Check("Test predictions by loan amount", ("segment",), TEST_VALUES,
          _test_segment_sql("b.band_label", _band_join("loan_amount", "loan_amount_band_order")),
          _test_segment_dax("'Loan Amount Band'[Loan Amount Band]"),
          lambda: _test_segments("loan_amount"), "Phase 7 test_segments.csv"),
    Check("Test predictions by issue month", ("segment",), TEST_VALUES,
          _test_segment_sql("to_char(f.issue_date, 'YYYY-MM')", "vw_pbi_dim_date d ON d.date = f.issue_date"),
          "EVALUATE SELECTCOLUMNS ( " + _test_segment_dax("'Date'[Month Start]").removeprefix("EVALUATE ")
          + ", \"segment\", FORMAT ( 'Date'[Month Start], \"yyyy-mm\" )"
          + "".join(f', "{v}", [{v}]' for v in TEST_VALUES) + " )",
          lambda: _test_segments("issue_month"), "Phase 7 test_segments.csv"),
    Check("ROC, precision-recall and calibration curves", ("curve", "series"), ("points", "total"),
          "SELECT curve, series, count(*) AS points, sum(y) AS total FROM model_curve GROUP BY 1, 2",
          "EVALUATE SUMMARIZECOLUMNS ( 'Model Curves'[Curve], 'Model Curves'[Series], \"points\", "
          "DISTINCTCOUNT ( 'Model Curves'[X] ), \"total\", "
          "SUMX ( VALUES ( 'Model Curves'[X] ), [Curve Value] ) )",
          lambda: _curve_totals(), "Phase 7 stored predictions and test_reliability.csv"),
    Check("SHAP importance", ("rank",), ("shap",),
          "SELECT importance_rank AS rank, mean_abs_shap AS shap FROM model_feature_importance",
          "EVALUATE SUMMARIZECOLUMNS ( 'Feature Importance'[Importance Rank], "
          '"shap", [Mean Absolute SHAP] )', lambda: _shap_ranked(), "Phase 7 shap_importance_full.csv"),
    Check("Model metrics on the test split", (), (
        "scored", "mean_pd", "observed", "gap", "flagged", "flagged_share", "tp", "fp", "precision",
        "recall", "f1", "roc_auc", "pr_auc", "brier", "threshold"),
        """SELECT scored, mean_pd, observed, mean_pd - observed AS gap, flagged,
                  flagged / scored AS flagged_share, tp, flagged - tp AS fp, tp / flagged AS precision,
                  tp / defaults AS recall, 2 * tp / (flagged + defaults) AS f1, roc_auc, pr_auc, brier,
                  pd_threshold AS threshold
           FROM (SELECT count(*)::float8 AS scored, avg(predicted_pd) AS mean_pd,
                        avg(default_flag)::float8 AS observed, sum(default_flag)::float8 AS defaults,
                        (count(*) FILTER (WHERE model_flag = 'Flagged'))::float8 AS flagged,
                        (count(*) FILTER (WHERE model_flag = 'Flagged' AND default_flag = 1))::float8
                            AS tp FROM vw_pbi_fact_test_score) s CROSS JOIN model_info""",
        'EVALUATE ROW ( "scored", [Scored Test Loans], "mean_pd", [Average Predicted PD], '
        '"observed", [Observed Default Rate (Test)], "gap", [Predicted Minus Observed], '
        '"flagged", [High-Risk Loans], "flagged_share", [High-Risk Share], "tp", [True Positives], '
        '"fp", [False Positives], "precision", [Precision], "recall", [Recall], "f1", [F1-Score], '
        '"roc_auc", [Test ROC-AUC], "pr_auc", [Test PR-AUC], "brier", [Test Brier Score], '
        '"threshold", [Illustrative PD Threshold] )',
        _model_reference, "Phase 7 test_metrics.csv"),
)


def _exposure(dimension: str) -> pd.DataFrame:
    e = pd.read_csv(PHASE4 / "16_exposure_by_segment.csv")
    return e[e["dimension"] == dimension].rename(columns={"share_of_originated_amount": "share"})[
        ["segment", "share"]]


#: Bands added in Phase 8 have no Phase 4 result, so pandas provides the reference.
NEW_BANDS = (
    ("Default rate by loan-to-income", "loan_to_income", "loan_to_income_band_order",
     "'Loan-to-Income Band'[Loan-to-Income Band]"),
    ("Default rate by credit utilization", "revol_util", "revol_util_band_order",
     "'Utilization Band'[Utilization Band]"),
    ("Default rate by past delinquencies", "delinq_2yrs", "delinq_band_order",
     "'Delinquency Band'[Delinquency Band]"),
)


def pandas_references(engine: Engine) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Independent pandas results from raw.loans: the new band tables and one filtered slice."""
    raw, snapshot = read_raw(engine, config.RAW_SCHEMA, ("revol_util", "delinq_2yrs"))
    df = derive(raw, snapshot)
    values = {"loan_to_income": 100 * df["loan_amnt"] / df["annual_inc"],
              "revol_util": raw["revol_util"], "delinq_2yrs": raw["delinq_2yrs"]}
    flag = df["default_flag"]
    out = {}
    for name, band_type, _, _ in NEW_BANDS:
        seg = bands.assign_band(values[band_type], bands.BAND_TYPES[band_type])
        g = flag[flag.notna()].astype(float).groupby(seg[flag.notna()])
        out[name] = pd.DataFrame({"loans": g.size(), "defaults": g.sum(), "rate": g.mean()}
                                 ).rename_axis("segment").reset_index()
    cut = df[(df["grade"] == "C") & (df["term_months"] == 36) & (df["purpose"] == "credit_card")]
    f = cut["default_flag"]
    slice_ = pd.DataFrame([{"loans": len(cut), "amount": cut["loan_amnt"].sum(),
                            "mature": f.notna().sum(), "rate": f.astype(float).mean()}])
    return out, slice_


def all_checks(engine: Engine) -> list[Check]:
    """The fixed checks plus those whose reference is computed in pandas."""
    refs, slice_ = pandas_references(engine)
    new = [Check(name, ("segment",), ("loans", "defaults", "rate"),
                 f"SELECT b.band_label AS segment, {MATURE} AS loans, sum(default_flag) AS defaults, "
                 f"avg(default_flag) AS rate FROM vw_pbi_fact_loan f JOIN {_band_join(kind, fk)} "
                 "WHERE f.default_flag IS NOT NULL GROUP BY 1",
                 f"EVALUATE FILTER ( SUMMARIZECOLUMNS ( {dax}, \"loans\", [Mature-Cohort Loans], "
                 '"defaults", [Observed Defaults], "rate", [Observed Default Rate] ), [loans] > 0 )',
                 lambda name=name: refs[name], "pandas on raw.loans")
           for name, kind, fk, dax in NEW_BANDS]
    sliced = Check(
        "Combined slicers: grade C, 36 months, credit card refinancing", (),
        ("loans", "amount", "mature", "rate"),
        f"""SELECT count(*) AS loans, sum(loan_amount) AS amount, {MATURE} AS mature,
                   avg(default_flag) AS rate FROM vw_pbi_fact_loan
            WHERE left(sub_grade, 1) = 'C' AND term_months = 36 AND purpose = 'credit_card'""",
        'EVALUATE CALCULATETABLE ( ROW ( "loans", [Total Loans], "amount", '
        '[Total Originated Principal], "mature", [Mature-Cohort Loans], "rate", '
        "[Observed Default Rate] ), 'Grade'[Grade] = \"C\", 'Term'[Term] = \"36 months\", "
        "'Purpose'[Purpose] = \"Credit card refinancing\" )",
        lambda: slice_, "pandas on raw.loans")
    return [*CHECKS, *new, sliced]


def compare(check: Check, actual: pd.DataFrame, reference: pd.DataFrame) -> dict:
    """Largest relative difference over every value; rows and blanks must match too."""
    keys, values = list(check.keys), list(check.values)
    actual = actual.copy()
    actual.columns = [*keys, *values]
    result = {"check": check.name, "source": check.source, "rows": len(reference),
              "values": len(reference) * len(values)}
    if keys:
        a = actual.set_index(keys).sort_index()
        b = reference.set_index(keys).sort_index()
        if list(a.index) != list(b.index):
            return result | {"max_difference": np.inf, "passed": False}
    else:
        a, b = actual, reference
    x, y = a[values].to_numpy(dtype="float64"), b[values].to_numpy(dtype="float64")
    if x.shape != y.shape or (np.isnan(x) != np.isnan(y)).any():
        return result | {"max_difference": np.inf, "passed": False}
    scale = np.where(y == 0, 1, np.abs(y))
    worst = float(np.nanmax(np.abs(x - y) / scale))
    return result | {"max_difference": worst, "passed": worst <= TOLERANCE}
