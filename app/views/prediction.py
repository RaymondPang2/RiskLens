"""Educational default prediction for a fictional borrower."""

import streamlit as st

from risklens.dashboard.labels import FINAL
from risklens.webapp import borrower, charts, scoring, ui
from risklens.webapp.labels import category_label, feature_label, format_value

UNITS = {"usd": " ($)", "percent": " (%)", "months": " (months)", "years": " (years)"}


def _key(name: str) -> str:
    return f"input_{name}"


def load_profile() -> None:
    """Fill every field from the selected fictional profile (also the reset button)."""
    profile = borrower.PROFILES[st.session_state["profile"]]
    for name, value in profile.items():
        st.session_state[_key(name)] = value


def field(f: borrower.Field):
    """One input widget. Its value lives in session state."""
    label = f.label + UNITS.get(f.unit, "")
    text = f.help
    if not f.required:
        meaning = "none on file" if f.blank == borrower.NONE_ON_FILE else \
            "unknown; the model then uses its training median"
        text = f"{text} Blank means {meaning}.".strip()
    if f.unit == "choice":
        return st.selectbox(label, f.options, key=_key(f.name), format_func=category_label,
                            index=None, help=text or None,
                            placeholder="Choose" if f.required else "Not provided")
    kind = float if f.unit == "percent" else int
    # No min_value or max_value: the browser would refuse the number without telling the app, and
    # the old estimate would stay on screen. borrower.errors() checks the range and says so.
    return st.number_input(label, step=kind(f.step) if kind(f.step) else f.step, value=None,
                           format="%.2f" if f.name == "int_rate" else
                           "%.1f" if kind is float else "%d",
                           key=_key(f.name), help=text or None,
                           placeholder="Required" if f.required else "Not provided")


def input_form() -> dict:
    # Streamlit forgets widgets of pages that are not shown, so a copy is kept
    saved = st.session_state.get("borrower", borrower.PROFILES[borrower.DEFAULT_PROFILE])
    for name, value in saved.items():
        st.session_state.setdefault(_key(name), value)
    st.session_state.setdefault("profile",
                                st.session_state.get("saved_profile", borrower.DEFAULT_PROFILE))
    left, right, _ = st.columns([2, 1, 2], vertical_alignment="bottom")
    left.selectbox("Start from a fictional profile", list(borrower.PROFILES), key="profile",
                   on_change=load_profile,
                   help="These borrowers are invented. None is a real person.")
    right.button("Reset to profile", on_click=load_profile, icon=":material/restart_alt:",
                 width="stretch")
    st.session_state["saved_profile"] = st.session_state["profile"]
    values = {}
    main = [borrower.BY_NAME[n] for n in borrower.MAIN_FIELDS]
    for start in range(0, len(main), 4):
        for column, f in zip(st.columns(4), main[start:start + 4]):
            with column:
                values[f.name] = field(f)
    with st.expander("More inputs the model uses", icon=":material/tune:"):
        st.caption("These come from the selected profile. If you change utilization or delinquencies "
                   "above, adjust the matching details here too.")
        groups = [g for g in borrower.GROUPS
                  if any(f.group == g and f.name not in borrower.MAIN_FIELDS for f in borrower.FIELDS)]
        for tab, group in zip(st.tabs(groups), groups):
            rest = [f for f in borrower.FIELDS
                    if f.group == group and f.name not in borrower.MAIN_FIELDS]
            with tab:
                for start in range(0, len(rest), 4):
                    for column, f in zip(st.columns(4), rest[start:start + 4]):
                        with column:
                            values[f.name] = field(f)
    values = {f.name: values[f.name] for f in borrower.FIELDS}
    st.session_state["borrower"] = dict(values)
    return values


def benchmarks(s: scoring.Score, inputs: dict) -> None:
    kpi = ui.table("kpis").iloc[0]
    test = ui.table("test_metrics").set_index("threshold_name").loc["frozen"]
    bands = ui.table("pd_bands")
    categories = scoring.category_table(bands)
    name = scoring.risk_category(s.probability)
    c = categories.set_index("category").loc[name]
    grade = inputs["sub_grade"][0]
    segments = ui.table("segments")
    g = segments[(segments["dimension"] == "grade") & (segments["segment"] == grade)].iloc[0]
    ui.kpis([
        ("Probability of default", ui.percent(s.probability),
         "Calibrated estimate that a loan like this is eventually charged off."),
        ("Illustrative category", name,
         ("Lower is under 10%, moderate 10-20%, elevated 20-30%, high 30% or more. These cut-offs "
         "are for reading only and imply no decision.")),
        ("Mature-cohort average", ui.percent(kpi.eligible_default_rate),
         (f"{int(kpi.eligible_defaults):,} of {int(kpi.eligible_loans):,} loans with a final "
         "outcome, 36 and 60 months.")),
        (f"Grade {grade}, test loans", ui.percent(g.default_rate),
         f"Observed default rate of {int(g.loans):,} grade {grade} loans in the held-out test data."),
    ])
    ui.show(charts.probability_scale(s.probability, {
        "36-month test loans": test.observed_rate}, categories), "scale",
        f"Predicted probability {s.probability:.1%} on a scale of illustrative categories")
    st.markdown(f"Of the {int(c.loans):,} test loans the model placed in the **{name.lower()}** "
                f"category, {c.observed_rate:.1%} defaulted. The estimate describes a group of similar "
                "past loans. It cannot say what one borrower will do.")


def explanation(s: scoring.Score) -> None:
    st.header("Why the model gave this estimate")
    t = s.contributions
    left, right = st.columns(2)
    for column, title, part in ((left, "Raise the estimate most", t[t["shap_value"] > 0]),
                                (right, "Lower the estimate most", t[t["shap_value"] < 0])):
        with column:
            st.subheader(title)
            lines = [f"- **{feature_label(r.feature)}:** {format_value(r.feature, r.value)} "
                     f"({r.shap_value:+.2f})".replace("$", "\\$") for r in part.head(5).itertuples()]
            st.markdown("\n".join(lines) or "None.")
    ui.show(charts.waterfall(t, s.base_log_odds), "waterfall",
            "Contribution of each input to the prediction, in log-odds")
    p = ui.decisions()["calibration"]["params"]
    st.caption(
        f"Orange raises and teal lowers the model's raw score, measured in log-odds. The steps add up "
        f"to {s.log_odds:.2f}, which is {s.uncalibrated:.1%} before calibration. Calibration (slope "
        f"{p['slope']:.3f}, intercept {p['intercept']:+.3f}) turns that into the reported "
        f"{s.probability:.1%}. The steps are not percentage points, and they describe the model, not "
        "what causes default.")


def inputs_used(s: scoring.Score, inputs: dict) -> None:
    st.header("Inputs and assumptions")
    profile = borrower.PROFILES[st.session_state["profile"]]
    blank = scoring.imputed_inputs(ui.model(FINAL), s.features)
    st.markdown(
        f"- **Term** is fixed at 36 months. The model was never tested on 60-month loans.\n"
        f"- **Monthly payment** is computed from amount, rate and term: "
        f"\\${borrower.monthly_payment(inputs):,.2f}, rounded up to the cent.\n"
        "- **Credit history** is counted back from September 2015, the end of the test period.\n"
        "- **State and ZIP code** are not used, because they can stand in for protected "
        "characteristics.")
    if len(blank):
        names = "; ".join(f"{feature_label(r.feature)} ({format_value(r.feature, r.median)})"
                          for r in blank.itertuples()).replace("$", "\\$")
        count = "1 model input is" if len(blank) == 1 else f"{len(blank)} model inputs are"
        st.warning(f"**{count} missing.** The model uses the training median "
                   f"shown here and also takes the missing value into account: {names}.",
                   icon=":material/help:")
    else:
        st.markdown("- No model input is missing.")
    rows = [{"Input": f.label, "Value": _shown(f, inputs[f.name]),
             "Source": "Changed by you" if inputs[f.name] != profile[f.name] else "Fictional profile"}
            for f in borrower.FIELDS]
    with st.expander(f"All {len(rows)} inputs", icon=":material/table:"):
        st.dataframe(rows, hide_index=True)


def _shown(f: borrower.Field, value) -> str:
    if borrower.is_blank(value):
        return f.blank
    if f.unit == "choice":
        return category_label(value)
    return {"usd": f"${value:,.0f}", "percent": f"{value:g}%", "months": f"{value:g} months",
            "years": f"{value:g} years"}.get(f.unit, f"{value:g}")


@ui.page("Default prediction",
         "Describe a **fictional** borrower and see how the model rates a 36-month loan. This is a "
         "teaching tool: it does not approve or reject anyone. Please do not enter real people's "
         "details.")
def body() -> None:
    inputs = input_form()
    problems = borrower.errors(inputs)
    if problems:
        st.error("No estimate yet:\n" + "\n".join(f"- {p}" for p in problems).replace("$", "\\$"),
                 icon=":material/edit:")
        return
    for text in borrower.warnings(inputs, ui.table("input_ranges"), ui.table("sub_grade_rates")):
        st.warning(text, icon=":material/warning:")
    result = ui.score(FINAL, inputs)
    st.header("Estimate")
    benchmarks(result, inputs)
    explanation(result)
    inputs_used(result, inputs)
    auc = ui.table("test_metrics")["roc_auc"].iloc[0]
    st.info("**Limits.** " + ui.say(
        "The model knows only loans that LendingClub approved, trained on 2007-2014 and tested on "
        f"2015. It relies on LendingClub's own rating, ranks loans with moderate accuracy (test "
        f"ROC-AUC {auc:.3f}), and is weaker for incomes below \\$30,000.",
        "This demo model was trained on invented loans, so its estimates mean nothing for a real "
        "person. It is not the project's real model, which was trained on historical loans and is "
        "not published."), icon=":material/info:")


body()
