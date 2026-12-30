"""Phase 7 results on the held-out test split, read from the evaluation files."""

import streamlit as st

from risklens.dashboard.labels import FINAL, MODEL_LABELS
from risklens.webapp import charts, data, ui

CURVES = {m: MODEL_LABELS[m] for m in (FINAL, "candidate_model_independent",
                                       "logreg_baseline__full__all__none")}
METRICS = {"roc_auc": "ROC-AUC (higher is better)", "pr_auc": "Precision-recall AUC (higher is better)",
           "brier": "Brier score (lower is better)", "log_loss": "Log loss (lower is better)"}
SEGMENTS = {"grade": "Credit grade", "income": "Annual income", "loan_amount": "Loan amount",
            "purpose": "Loan purpose", "issue_month": "Issue month"}


def headline(m) -> None:
    ui.population("test", f"{int(m.loans):,} 36-month loans issued May to September 2015, "
                          f"{m.observed_rate:.1%} defaulted")
    ui.kpis([
        ("ROC-AUC", f"{m.roc_auc:.4f}", ("Chance that a defaulted loan is ranked above a repaid one. "
                                        "0.5 is guessing, 1 is perfect.")),
        ("Precision-recall AUC", f"{m.pr_auc:.4f}",
         f"Average precision over all thresholds. Guessing gives {m.observed_rate:.4f}."),
        ("Brier score", f"{m.brier:.4f}", "Mean squared error of the probabilities. Lower is better."),
    ])
    ui.kpis([
        ("Recall", ui.percent(m.recall), (f"Share of defaults flagged at the {m.threshold:.1%} "
                                         "threshold.")),
        ("Precision", ui.percent(m.precision), "Share of flagged loans that defaulted."),
        ("Test loans", ui.number(m.loans), "Used once, after every decision was frozen."),
    ])
    st.markdown("**In plain terms:** the model separates risky from safe loans moderately well, and its "
                f"probabilities can be taken at face value on average ({m.mean_predicted:.1%} predicted, "
                f"{m.observed_rate:.1%} observed). Many defaults still cannot be foreseen from the "
                "application.")


def compare_models() -> None:
    st.header("Compared with simpler models")
    metric = st.selectbox("Metric", list(METRICS), format_func=METRICS.get, key="perf_metric")
    t = data.comparison("test")
    ui.show(charts.metric_dots(t, metric, METRICS[metric].split(" (")[0]), "model_dots",
            f"{METRICS[metric]} by model with 95% intervals")
    d = ui.table("model_differences")
    d = d[(d["split"] == "test") & (d["metric"] == "roc_auc")].set_index("model")
    lr = d.loc["logreg_baseline__full__all__none"]
    ind = d.loc["candidate_model_independent"]
    gain = "a reliable but small gain" if lr.ci_low > 0 else "too small to tell apart from chance"
    st.markdown(f"The final model scores {lr.final_minus_model:+.4f} ROC-AUC against logistic "
                f"regression (95% CI {lr.ci_low:.4f} to {lr.ci_high:.4f}): {gain}. Without "
                "LendingClub's own grade and interest rate it loses "
                f"{ind.final_minus_model:.4f} ({ind.ci_low:.4f} to {ind.ci_high:.4f}).")
    with st.expander("Model selection on validation data", icon=":material/table:"):
        v = ui.table("validation_models")
        v = v[(v["imbalance"] == "none") & (v["term"].astype(str) == "all")]
        st.dataframe(v.sort_values("roc_auc", ascending=False)[
            ["label", "feature_set", "roc_auc", "pr_auc", "log_loss", "brier"]], hide_index=True,
            column_config={"label": "Model", "feature_set": "Inputs"} | {
                k: st.column_config.NumberColumn(n, format="%.4f") for k, n in (
                    ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("log_loss", "Log loss"),
                    ("brier", "Brier"))})
        st.caption(f"{int(v['tn'].iloc[0] + v['fp'].iloc[0] + v['fn'].iloc[0] + v['tp'].iloc[0]):,} "
                   "validation loans issued January to April 2015. " + ui.say(
                       "XGBoost was chosen here, before the test loans were read.",
                       "The demo uses fixed settings: the four-model tuning was done on the real "
                       "data."))


def curves(m) -> None:
    st.header("Ranking quality")
    left, right = st.columns(2)
    t = ui.table("curves")
    with left:
        st.subheader("ROC curve")
        ui.show(charts.curve(t, CURVES, "roc", 0.5), "roc", "ROC curves on the test split")
    with right:
        st.subheader("Precision-recall curve")
        ui.show(charts.curve(t, CURVES, "pr", m.observed_rate), "pr",
                "Precision-recall curves on the test split")


def threshold(m) -> None:
    st.header("Flagging loans at a threshold")
    metrics = ui.table("test_metrics").set_index("threshold_name")
    names = {"frozen": "Illustrative threshold (frozen)", "phase6_rank": "Riskiest loans only",
             "0.5": "50% probability"}
    chosen = st.segmented_control(
        "Threshold", list(names), default="frozen", key="perf_threshold",
        format_func=lambda k: f"{names[k]}: {metrics.loc[k, 'threshold']:.1%}") or "frozen"
    c = metrics.loc[chosen]
    left, right = st.columns([1.3, 1], vertical_alignment="center")
    with left:
        ui.show(charts.confusion(int(c.tn), int(c.fp), int(c.fn), int(c.tp)), "confusion",
                "Confusion matrix on the test split")
    with right:
        st.markdown(f"- **Recall {c.recall:.1%}:** {int(c.tp):,} of {int(c.tp + c.fn):,} defaults "
                    f"are flagged.\n- **Precision {c.precision:.1%}:** {int(c.tp):,} of "
                    f"{int(c.tp + c.fp):,} flagged loans defaulted.\n- **False alarms:** "
                    f"{c.false_positive_rate:.1%} of repaid loans are flagged.\n- **Accuracy "
                    f"{c.accuracy:.1%}.** Flagging nobody would score {1 - c.observed_rate:.1%}, so "
                    "accuracy says little here.")
    st.caption(f"The {m.threshold:.1%} threshold rests on assumed costs (50% loss per default, 10% "
               "margin per repaid loan). It is an example, not a lending rule.")
    st.subheader("The trade-off at other thresholds")
    ui.show(charts.threshold_lines(ui.table("threshold_table"), m.threshold), "threshold_lines",
            "Recall, precision and flagged share by threshold")
    st.caption("Validation loans (January to April 2015), where the threshold was chosen.")


def calibration(m) -> None:
    st.header("Are the probabilities right?")
    left, right = st.columns(2)
    with left:
        st.subheader("Calibration curve")
        ui.show(charts.calibration(ui.table("reliability"), CURVES), "calibration",
                "Predicted against observed default rate by decile")
        st.caption("Ten equal groups of test loans, ordered by predicted probability. Points on the "
                   "dashed line are perfectly calibrated. Only the final model was calibrated.")
    with right:
        st.subheader("Predicted and observed by risk band")
        b = ui.table("pd_bands").rename(columns={"observed_rate": "observed",
                                                 "observed_ci_low": "ci_low",
                                                 "observed_ci_high": "ci_high"})
        ui.show(charts.predicted_vs_observed(b, "band", "Predicted probability band"), "pd_bands",
                "Mean predicted and observed default rate by risk band")
        gap = (b["mean_predicted"] - b["observed"]).abs().max()
        st.caption(f"The largest gap in any band is {100 * gap:.1f} percentage points.")

    st.subheader("Where the model is weaker")
    key = st.selectbox("Compare by", list(SEGMENTS), format_func=SEGMENTS.get, key="perf_segment")
    s = ui.table("segments")
    s = s[(s["dimension"] == key) & (s["loans"] >= 100)].rename(columns={
        "default_rate": "observed", "default_rate_ci_low": "ci_low", "default_rate_ci_high": "ci_high"})
    ui.show(charts.predicted_vs_observed(s, "segment", SEGMENTS[key]), "segments",
            f"Predicted and observed default rate by {SEGMENTS[key].lower()}")
    ui.details("Ranking and flagging by segment",
               s[["segment", "loans", "defaults", "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high",
                  "flagged_share", "precision", "recall", "false_positive_rate"]],
               {"segment": SEGMENTS[key], "loans": ui.COUNT, "defaults": ui.COUNT,
                **{c: st.column_config.NumberColumn(n, format="%.3f") for c, n in (
                    ("roc_auc", "ROC-AUC"), ("roc_auc_ci_low", "CI low"),
                    ("roc_auc_ci_high", "CI high"))},
                **{c: st.column_config.NumberColumn(n, format="percent") for c, n in (
                    ("flagged_share", "Flagged"), ("precision", "Precision"), ("recall", "Recall"),
                    ("false_positive_rate", "False alarms"))}})
    st.caption("ROC-AUC is blank for segments with fewer than 100 defaults.")


def limits() -> None:
    st.header("Limitations")
    if ui.demo():
        st.markdown(
            "- **Synthetic loans.** Outcomes follow a rule written by hand, so these scores show that "
            "the evaluation works. They are not evidence about any lender or borrower.\n"
            "- **36-month loans only** in validation and test, as in the real project.\n"
            "- **Default settings.** The demo models are small and were not tuned.")
        return
    s = ui.table("segments").set_index(["dimension", "segment"])
    low, f = s.loc[("income", "<$30k")], s.loc[("grade", "F")]
    st.markdown(
        "- **36-month loans only.** No 60-month loan in the test period had matured, so those "
        "predictions are unverified and this app does not offer them.\n"
        f"- **Low incomes.** Below \\$30,000 the ROC-AUC falls to {low.roc_auc:.3f}, and "
        f"{low.false_positive_rate:.1%} of repaid loans would be flagged.\n"
        f"- **Riskiest grades.** Default is under-predicted by {-100 * f.calibration_gap:.1f} points in "
        f"grade F ({int(f.loans)} loans).\n"
        "- **Approved loans only.** Rejected applicants are not in the data.\n"
        "- **Old data.** Nine months of 2015 are not evidence for other periods or lenders.\n"
        "- **Fairness is untested.** The data hold no protected characteristics, and LendingClub's past "
        "decisions are among the inputs.")


@ui.page("Model performance",
         "How the final model (XGBoost with Platt-calibrated probabilities) did on loans it had never "
         "seen. Model, calibration and threshold were fixed before these loans were read.")
def body() -> None:
    m = data.frozen_metrics()
    headline(m)
    compare_models()
    curves(m)
    threshold(m)
    calibration(m)
    limits()


body()
