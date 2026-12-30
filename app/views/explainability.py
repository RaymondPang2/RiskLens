"""SHAP explanations: global patterns, fictional borrowers, full vs independent model."""

import streamlit as st

from risklens.dashboard.labels import FINAL
from risklens.webapp import borrower, charts, data, scoring, ui
from risklens.webapp.labels import feature_label

MODELS = {"full": "Final model", "independent": "Without LendingClub's grade and rate"}
FILES = {"full": FINAL, "independent": scoring.INDEPENDENT}


def reading_guide() -> None:
    with st.expander("How to read SHAP values", icon=":material/school:", expanded=True):
        p = ui.decisions()["calibration"]["params"]
        st.markdown(
            "- A SHAP value says how far one input moved one prediction away from the average loan. "
            "Positive values raise the predicted risk, negative values lower it.\n"
            "- The unit is **log-odds**, the model's raw score. A step of +0.7 roughly doubles the odds "
            "of default. It is **not** 0.7 percentage points, and the same step changes the "
            "probability more for a risky loan than for a safe one.\n"
            "- The reported probability comes after one more step, calibration, which adjusts all scores "
            f"with the same formula (slope {p['slope']:.3f}, intercept {p['intercept']:+.3f}). It does "
            "not change the order of loans.\n"
            "- SHAP explains **the model, not the world**. An input that raises the estimate need not "
            "cause default, and changing it would not necessarily change the outcome.")


def global_view() -> None:
    st.header("What the model relies on")
    which = st.segmented_control("Model", list(MODELS), default="full", key="xai_model",
                                 format_func=MODELS.get) or "full"
    sample = ui.manifest()["shap_sample"]
    st.caption(f"Based on {sample:,} {ui.say('randomly chosen', 'invented')} validation loans "
               "(36 months, January to April 2015).")
    imp = ui.table(f"importance_{which}")
    imp.attrs["total"] = imp["mean_abs_shap"].sum()
    left, right = st.columns([1, 1.25])
    with left:
        st.subheader("Importance")
        ui.show(charts.importance(imp), "importance", "Mean absolute SHAP value by input")
    with right:
        st.subheader("Direction and spread")
        dist = ui.table("shap_distribution")
        top = imp["feature"].head(12).tolist()
        ui.show(charts.beeswarm(dist[dist["model"] == which], top), "beeswarm",
                "Distribution of SHAP values for the 12 most important inputs")
    st.caption("Right: each dot stands for about 40 loans with similar values, never a single loan. "
               "Darker dots are loans with a higher value of that input. Groups of fewer than 10 loans "
               "are left out.")
    first = "; ".join(feature_label(f) for f in imp["feature"].head(3))
    st.markdown(f"**In plain terms:** the three inputs this model leans on most are: {first}.")

    st.subheader("How one input moves the estimate")
    dep = ui.table("shap_dependence")
    dep = dep[dep["model"] == which]
    options = [f for f in imp["feature"] if f in set(dep["feature"])]
    if st.session_state.get("xai_feature") not in options:
        st.session_state.pop("xai_feature", None)
    f = st.selectbox("Input", options, format_func=feature_label, key="xai_feature")
    ui.show(charts.dependence(dep[dep["feature"] == f], f), "dependence",
            f"Mean SHAP value across the range of {feature_label(f)}")
    st.caption("The line is the average effect on the raw score; the band holds the middle 80% of "
               "loans. It is wide where the effect depends on the other inputs.")


def individual() -> None:
    st.header("Three fictional borrowers")
    st.markdown("The same invented borrowers as on the prediction page, explained by both models.")
    name = st.segmented_control("Borrower", list(borrower.PROFILES), key="xai_profile",
                                default=borrower.DEFAULT_PROFILE) or borrower.DEFAULT_PROFILE
    for column, which in zip(st.columns(2), MODELS):
        with column:
            st.subheader(MODELS[which])
            s = ui.score(FILES[which], borrower.PROFILES[name])
            st.metric("Predicted probability of default", ui.percent(s.probability), border=True,
                      help="Calibrated." if s.calibrated else "This comparison model was not "
                                                              "calibrated.")
            ui.show(charts.waterfall(s.contributions, s.base_log_odds, top=8), f"waterfall_{which}",
                    f"Contributions for {name}, {MODELS[which]}")
            st.caption(f"Raw score {s.log_odds:.2f} log-odds, or {s.uncalibrated:.1%}. " + (
                f"After calibration: {s.probability:.1%}." if s.calibrated else
                "This model has no calibration step."))


def comparison() -> None:
    st.header("With and without LendingClub's own rating")
    full, ind = ui.table("concepts_full"), ui.table("concepts_independent")
    ui.show(charts.concept_bars(full, ind), "concepts",
            "Share of SHAP importance by risk-factor group for both models")
    auc = data.comparison("test").set_index("model")["roc_auc"]
    a, b = full.set_index("concept")["share"], ind.set_index("concept")["share"]
    st.markdown(
        f"Grade and interest rate hold {a['LendingClub grade and rate']:.0%} of the final model's "
        f"importance. Yet without them the test ROC-AUC only falls from {auc[FINAL]:.4f} to "
        f"{auc[scoring.INDEPENDENT]:.4f}. The second model recovers most of that information from the "
        f"borrower's own record: FICO score rises from {a['FICO score']:.0%} to {b['FICO score']:.0%} of "
        f"importance, and recent credit seeking from {a['Recent credit seeking']:.0%} to "
        f"{b['Recent credit seeking']:.0%}.")
    st.info("**Limits.** Inputs that measure similar things share the credit, so the split between them "
            "is partly arbitrary. Loan term is identical for all these loans and only shifts every "
            "score by a similar amount. LendingClub's rating reflects its past decisions, including any "
            "bias in them. These explanations are not reasons for a credit decision.",
            icon=":material/info:")


@ui.page("Explainable AI", "Which inputs drive the model's estimates, in general and for one borrower.")
def body() -> None:
    reading_guide()
    global_view()
    comparison()
    individual()


body()
