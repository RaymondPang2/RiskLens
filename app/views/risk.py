"""Credit risk analytics: mature-cohort default rates and the Phase 5 findings."""

import streamlit as st

from risklens.statistics import MATERIAL_RATE_DIFF
from risklens.webapp import charts, ui

SCOPES = {"all": "All mature loans", "36": "36 months", "60": "60 months"}
BANDS = {"income": ("Annual income", "Self-reported income of the main applicant."),
         "dti": ("Debt-to-income ratio",
                 "Monthly debt payments, without mortgage and the new loan, over income."),
         "loan_to_income": ("Loan-to-income ratio", "Loan amount as a share of annual income."),
         "revol_util": ("Credit utilization", "Revolving balance as a share of the credit limit.")}
QUESTIONS = {
    "T01": "Debt-to-income: top vs bottom quarter", "T03": "Purpose: riskiest vs safest",
    "T04": "Grade: G vs A", "T06": "Income: top vs bottom quarter",
    "T08": "Utilization: top vs bottom quarter", "T10": "Utilization: 75% or more vs less",
    "T11": "Delinquency in last 2 years: any vs none",
    "T14": "Delinquency ever on file: any vs none", "T15": "Term: 60 vs 36 months",
    "T16": "Term: 60 vs 36 months, same grade and year"}
ODDS = {"term_60": "60-month term", "loan_amnt_10k": "+$10,000 loan amount",
        "inq_6m": "+1 recent inquiry", "dti_10pp": "+10 points debt-to-income",
        "revol_util_10pp": "+10 points utilization", "delinq_2yrs_flag": "Delinquency in 2 years",
        "credit_history_10y": "+10 years credit history", "fico_20": "+20 FICO points",
        "log2_income": "Twice the income"}


def segments() -> None:
    bands = ui.table("risk_bands").astype({"scope": str, "segment": str})
    st.header("Default rate by borrower and loan characteristic")
    scope = st.segmented_control("Loan term", list(SCOPES), default="all", key="risk_scope",
                                 format_func=SCOPES.get) or "all"
    view = bands[bands["scope"] == scope]
    whole = view[view["dimension"] == "grade"][["loans", "defaults"]].sum()
    overall = whole["defaults"] / whole["loans"]
    ui.population("mature", f"{int(whole['loans']):,} loans, {overall:.1%} defaulted")
    for pair in (("income", "dti"), ("loan_to_income", "revol_util")):
        for column, key in zip(st.columns(2), pair):
            title, note = BANDS[key]
            with column:
                st.subheader(title, help=note)
                ui.show(charts.rate_bars(view[view["dimension"] == key], overall), f"rate_{key}",
                        f"Default rate by {title.lower()}")
    left, right = st.columns(2)
    with left:
        st.subheader("Credit grade", help="The lender's own risk rating, from A (safest) to G.")
        ui.show(charts.rate_bars(view[view["dimension"] == "grade"], overall, height=400),
                "rate_grade", "Default rate by credit grade")
    with right:
        st.subheader("Loan purpose", help="As stated by the borrower.")
        purpose = view[view["dimension"] == "purpose"].sort_values("default_rate", ascending=False)
        ui.show(charts.rate_bars(purpose, overall, horizontal=True), "rate_purpose",
                "Default rate by loan purpose")
    st.caption("Thin lines are 95% confidence intervals (Wilson). They widen for small segments and "
               "cover sampling error only. Loans without a valid value are left out of that chart.")
    ui.details("Data for these charts",
               view[["dimension", "segment", "loans", "defaults", "default_rate", "ci_low",
                     "ci_high"]],
               {"loans": ui.COUNT, "defaults": ui.COUNT, "default_rate": ui.PERCENT,
                "ci_low": ui.PERCENT, "ci_high": ui.PERCENT})

    st.header("Does the pattern hold within each grade?")
    factor = st.selectbox("Characteristic", [*BANDS, "purpose"], key="risk_factor",
                          format_func=lambda k: BANDS[k][0] if k in BANDS else "Loan purpose")
    ui.population("mature", "both terms")
    grid = bands[(bands["dimension"] == factor) & bands["scope"].isin(list("ABCDEFG"))]
    ui.show(charts.rate_heatmap(grid, BANDS[factor][0] if factor in BANDS else "Loan purpose"),
            "rate_heatmap", "Default rate by grade and characteristic")
    st.caption("Read along a row to compare loans with the same grade. Empty cells have fewer than "
               "100 loans.")


def findings() -> None:
    st.header("What the statistical tests found")
    tests = ui.table("tests").set_index("test_id")
    n = int(tests.loc["T03", "n1"])
    ui.population("mature", f"training years only, 2007-2014, {n:,} loans")
    st.markdown(
        f"With this many loans, even tiny differences are statistically significant: "
        f"{int(tests['significant_holm'].sum())} of {len(tests)} tests are, after Holm correction. A "
        f"finding is called **material** only if the default rates also differ by at least "
        f"{100 * MATERIAL_RATE_DIFF:.0f} percentage points (the shaded zone marks smaller gaps).")
    t = tests.loc[list(QUESTIONS)].assign(label=list(QUESTIONS.values())).reset_index()
    ui.show(charts.gap_chart(t, MATERIAL_RATE_DIFF), "phase5_gaps",
            "Default rate differences with 95% confidence intervals")
    with st.expander("All tests, with sample sizes and effect sizes", icon=":material/table:"):
        st.dataframe(tests.reset_index()[["test_id", "comparison", "test", "n1", "n2", "effect_name",
                                          "effect", "magnitude", "p_holm", "verdict"]],
                     hide_index=True, column_config={
            "test_id": "ID", "comparison": "Comparison", "test": "Test",
            "n1": st.column_config.NumberColumn("Loans, group 1", format="localized"),
            "n2": st.column_config.NumberColumn("Loans, group 2", format="localized"),
            "effect_name": "Effect size", "effect": st.column_config.NumberColumn(
                "Value", format="%.3f"), "magnitude": "Label",
            "p_holm": st.column_config.NumberColumn("p (Holm)", format="%.1e"),
            "verdict": "Verdict"})
        st.caption("A p-value of 0 means smaller than the computer can represent.")

    st.subheader("Holding other characteristics fixed")
    st.markdown("Odds ratios from logistic regression. Above 1 goes with more defaults, below 1 with "
                "fewer, among loans alike on the other characteristics.")
    odds = ui.table("odds_ratios")
    series = {"A: borrower characteristics": "Borrower and loan characteristics",
              "B: A + LendingClub grade": "Also holding grade fixed"}
    odds = odds[odds["term"].isin(ODDS) & odds["model"].isin(series)]
    odds = odds.assign(label=odds["term"].map(ODDS), series=odds["model"].map(series),
                       position=odds["term"].map({k: i for i, k in enumerate(ODDS)}))
    odds = odds.sort_values(["model", "position"])
    ui.show(charts.odds_chart(odds), "phase5_odds", "Adjusted odds ratios with 95% intervals")
    st.markdown(ui.say(
        "Utilization shows a clear gap on its own but almost none once FICO score and grade are held "
        "fixed. Past delinquency barely matters among approved loans.",
        "Most of these associations shrink once grade is held fixed. The invented grade was built "
        "from some of the same characteristics, so it already carries part of their effect."))


@ui.page("Credit risk analytics",
         "Which kinds of loans defaulted more often. These are **associations in approved loans**, "
         "not causes: a characteristic can go with default without producing it.")
def body() -> None:
    segments()
    findings()
    st.info(ui.say("**Limits.** Only loans that LendingClub approved are in the data, so nothing "
                   "here describes rejected applicants. ",
                   "**Limits.** These patterns were built into the invented loans. They show the "
                   "method, not findings about real borrowers. ") +
            "Outcomes are known for 36-month loans issued up to "
            "September 2015 and 60-month loans up to September 2013. Segments also differ in other "
            "ways than the one shown.", icon=":material/info:")


body()
