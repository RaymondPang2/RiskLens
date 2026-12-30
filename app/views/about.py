"""About the project, the data and the method."""

import streamlit as st

from risklens.webapp import data, ui

STEPS = [
    ("Download", "Kaggle archive, checked by size and SHA-256"),
    ("Ingest", "Chunked load into PostgreSQL, reconciled with the source"),
    ("Prepare", "Outcome definition, cleaning, features, time-ordered split"),
    ("Analyze", "SQL analytics layer, statistical tests"),
    ("Model", "Tuning, selection, calibration, one final test"),
    ("Present", "Power BI report and this app"),
]


@ui.page("About and methodology",
         "RiskLens is a portfolio project that takes a public loan dataset from raw file to explained "
         "predictions, with every published number checked by code.")
def body() -> None:
    k = ui.table("kpis").iloc[0]
    m = data.frozen_metrics()
    tests = ui.table("tests")
    tab_project, tab_data, tab_model, tab_limits = st.tabs(
        ["Project", "Data and features", "Statistics and model", "Limits and privacy"])

    with tab_project:
        st.header("Objectives")
        st.markdown(
            "1. Estimate the probability of default from what was known when a loan was issued.\n"
            "2. Show which characteristics go with default, and how strongly.\n"
            "3. Measure portfolio risk by grade, purpose, term and year.\n"
            "4. Present the results so that non-specialists can check and use them.")
        st.header("How it is built")
        for row in (STEPS[:3], STEPS[3:]):
            for column, (name, text) in zip(st.columns(3), row):
                with column.container(border=True):
                    st.markdown(f"**{STEPS.index((name, text)) + 1}. {name}**")
                    st.caption(text)
        st.header("Technology")
        st.markdown(
            "| Area | Tools |\n|---|---|\n"
            "| Data | Python, pandas, NumPy, PostgreSQL, SQLAlchemy |\n"
            "| Statistics | SciPy, statsmodels |\n"
            "| Machine learning | scikit-learn, XGBoost, SHAP |\n"
            "| Presentation | Streamlit, Plotly, Power BI |\n"
            "| Quality | pytest, Ruff, Git |")
        st.header("Source and documents")
        st.markdown("\n".join(f"- {x}" for x in (
            f"[GitHub repository]({ui.REPO_URL})",
            ui.doc("docs/model_card.md", "Model card"),
            ui.doc("reports/phase7_model_evaluation.md", "Model evaluation report"),
            ui.doc("reports/phase5_statistical_analysis.md", "Statistical analysis report"),
            ui.doc("docs/preprocessing.md", "Preprocessing decisions"),
            ui.doc("docs/data_source.md", "Data source and licence"),
            ui.doc("docs/streamlit_app.md", "How this app works"))))
        st.caption("The repository is private at the moment, so these links need access.")

    with tab_data:
        st.header("Dataset")
        st.markdown(
            "[All Lending Club loan data](https://www.kaggle.com/datasets/wordsforthewise/lending-club), "
            "version 3 on Kaggle, compiled from LendingClub's public loan files: "
            f"{int(k.total_loans):,} approved loans issued from June 2007 to December 2018, with 151 "
            "columns. Kaggle lists it as CC0. LendingClub later attached its own terms to the files, "
            "so this project does not redistribute any loan record.")
        st.header("Two populations")
        st.markdown(
            f"- **Full portfolio:** all {int(k.total_loans):,} loans. Used for volume and pricing.\n"
            f"- **Mature cohort:** {int(k.eligible_loans):,} loans whose full term plus 6 months had "
            "passed by March 2019, with a known outcome, issued under the current credit policy and with "
            "consistent terms. Used for every default rate.\n\n"
            f"{int(k.unresolved_loans):,} loans had no final outcome yet. They are never counted as "
            "repaid.")
        st.header("Leakage prevention")
        st.markdown(
            "The file also records what happened after a loan was issued: payments, recoveries, later "
            "credit scores. Using that would reveal the outcome. The 38 such columns are never read by "
            "the feature pipeline, and automated tests enforce it.")
        st.header("Features")
        st.markdown(
            "76 inputs known at application. 16 are engineered, such as loan-to-income, debt-to-income "
            "including the new loan, and credit history length. Extreme values are capped, large amounts "
            "are put on a log scale and missing values are replaced by the median, with a marker. All of "
            "this is learned from training loans only. State, ZIP code and free text are excluded.")

    with tab_model:
        st.header("Statistical analysis")
        st.markdown(
            f"Seven questions were tested with {len(tests)} tests on training loans, corrected for "
            "multiple testing and reported with effect sizes. "
            f"{int(tests['material'].sum())} of the {len(tests)} results are large enough to matter in "
            "practice (at least 2 percentage points of default rate).")
        st.header("Validation in time order")
        st.markdown(
            "Loans are split by issue month, so the model is always judged on later loans than it "
            "learned from.\n\n"
            "| Split | Issued | Loans | Used for |\n|---|---|---|---|\n"
            "| Training | 2007-06 to 2014-12 | 378,587 | Fitting and tuning |\n"
            "| Validation | 2015-01 to 2015-04 | 80,176 | Choosing model, calibration, threshold |\n"
            f"| Test | 2015-05 to 2015-09 | {int(m.loans):,} | One final evaluation |")
        st.header("Models")
        st.markdown(
            "Logistic regression, decision tree, random forest and XGBoost were tuned on the same time "
            "folds, each with and without LendingClub's own grade and rate. XGBoost ranked best on "
            "validation and was frozen before the test loans were read.")
        st.header("Calibration")
        st.markdown(
            "Raw model scores were slightly too low. Platt scaling, a two-parameter correction fitted "
            "on validation loans, brings predicted and observed rates together: "
            f"{m.mean_predicted:.1%} predicted and {m.observed_rate:.1%} observed on the test loans.")

    with tab_limits:
        st.header("Limitations")
        st.markdown(
            "- Approved loans only: nothing here describes rejected applicants.\n"
            "- The model is verified for 36-month loans issued in 2015, not for other terms, periods or "
            "lenders.\n"
            f"- Its accuracy is moderate (test ROC-AUC {m.roc_auc:.4f}).\n"
            "- Its strongest inputs are LendingClub's own rating and price, so past bias can carry "
            "over. Fairness cannot be tested with these data.\n"
            "- Differences between groups are associations, not causes.\n"
            "- It has had no regulatory, legal or independent review, and must not be used for real "
            "credit decisions.")
        st.header("Privacy")
        minimum = ui.manifest()["min_loans_per_group"]
        st.markdown(
            f"This app contains no loan records. It reads summary tables in which every outcome or amount "
            f"covers at least {minimum} loans, and it has no database connection. The example borrowers "
            "are invented. RiskLens does not store what you type on the prediction page.")


body()
