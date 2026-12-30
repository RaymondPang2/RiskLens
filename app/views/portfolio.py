"""Portfolio overview: volume for every loan, default rates for the mature cohort only."""

import streamlit as st

from risklens.webapp import charts, data, ui
from risklens.webapp.labels import PURPOSE_LABELS, category_label

FILTERS = {"issue_year": "Origination year", "grade": "Credit grade", "purpose": "Loan purpose",
           "term_months": "Loan term"}


def reset() -> None:
    for key in FILTERS:
        st.session_state[f"portfolio_{key}"] = []


def filters(cube) -> dict[str, list]:
    options = {
        "issue_year": sorted(cube["issue_year"].unique()), "grade": sorted(cube["grade"].unique()),
        "purpose": [p for p in PURPOSE_LABELS if p in set(cube["purpose"])],
        "term_months": [36, 60]}
    names = {"purpose": category_label, "term_months": lambda t: f"{t} months"}
    columns = st.columns([1, 1, 1, 1, 0.6], vertical_alignment="bottom")
    chosen = {key: c.multiselect(label, options[key], key=f"portfolio_{key}", placeholder="All",
                                 format_func=names.get(key, str))
              for c, (key, label) in zip(columns, FILTERS.items())}
    columns[-1].button("Reset filters", on_click=reset, width="stretch",
                       disabled=not any(chosen.values()))
    return chosen


@ui.page("Portfolio overview",
         "How much was lent, to whom, and how it turned out: loans issued from June 2007 to "
         "December 2018. **Volume** counts every loan. **Default rates** use only loans old enough "
         "to have a final outcome.")
def body() -> None:
    cube = ui.table("cube").astype({"issue_year": str})
    chosen = filters(cube)
    selected = data.filter_cube(cube, **chosen)
    if selected.empty:
        st.info("No loans match these filters. Remove one to see results.",
                icon=":material/filter_alt_off:")
        return
    if chosen["purpose"]:
        pooled = data.filter_cube(cube, **(chosen | {"purpose": [data.POOLED]}))["loans"].sum()
        if pooled:
            st.caption(f"Up to {pooled:,} loans in this selection belong to purpose groups of fewer "
                       "than 10 loans. They are not broken out by purpose, for privacy.")
    t = data.totals(selected)
    ui.kpis([
        ("Total loans", ui.number(t["loans"]), "All loans issued, whatever their status."),
        ("Amount originated", ui.money(t["amount"]), "Sum of the original loan amounts."),
        ("Average loan", ui.money(t["avg_amount"]), "Amount originated divided by total loans."),
        ("Default rate (mature)", ui.percent(t["default_rate"], 2),
         (f"{t['defaults']:,} of {t['mature_loans']:,} loans with a final outcome were charged off "
         "or defaulted. Loans still being repaid are excluded, not counted as good.")),
        ("Mature share", ui.percent(t["mature_loans"] / t["loans"]),
         ("Loans whose full term plus 6 months had passed by March 2019. Only these enter "
         "a default rate.")),
    ])
    if not t["mature_loans"]:
        st.warning("No loan in this selection has matured, so there is no default rate. The mature "
                   "cohort ends with 36-month loans issued in September 2015 and 60-month loans "
                   "issued in September 2013.", icon=":material/hourglass_top:")

    st.header("Originations")
    ui.population("full")
    left, right = st.columns([1, 2.6], vertical_alignment="center")
    measure = left.segmented_control("Measure", ["Loans", "Amount"], default="Loans",
                                     key="portfolio_measure") or "Loans"
    unfiltered = not any(chosen.values())
    monthly = right.toggle("Show months", key="portfolio_monthly", disabled=not unfiltered,
                           help="Monthly figures cover the whole portfolio. Clear the filters to "
                                "use them.") and unfiltered
    years = data.by_group(selected, "issue_year")
    if monthly:
        column = "loans" if measure == "Loans" else "originated_amount"
        ui.show(charts.monthly_volume(ui.table("monthly"), column,
                                      "Loans issued" if measure == "Loans" else "Amount issued",
                                      "" if measure == "Loans" else "$"),
                "trend_monthly", "Loans issued per month, 2007 to 2018")
    else:
        values = years["loans"] if measure == "Loans" else years["amount"]
        hover = [f"{r.issue_year}<br><b>{r.loans:,}</b> loans<br>{ui.money(r.amount)}"
                 for r in years.itertuples()]
        ui.show(charts.columns(years["issue_year"], values, hover,
                               "Loans issued" if measure == "Loans" else "Amount issued",
                               "~s" if measure == "Loans" else "$~s"),
                "trend_annual", "Originations per year")
        st.caption(ui.say("2007 to 2009 are shown together because few loans were issued in those "
                          "years. ", "2007 to 2009 are shown together. ") +
                   "Point at a bar for the exact figures.")

    left, right = st.columns(2)
    for column, key, title in ((left, "grade", "By credit grade"), (right, "purpose", "By purpose")):
        if key == "purpose" and unfiltered:  # exact figures, including pooled small groups
            g = ui.table("exposure")
            g = g[g["dimension"] == "purpose"].rename(
                columns={"segment": "purpose", "originated_amount": "amount"})
        else:
            g = data.by_group(selected, key)
        value = "loans" if measure == "Loans" else "amount"
        if key == "purpose":
            g = g.sort_values(value, ascending=False)
        share = g[value] / g[value].sum()
        labels = [("Small groups" if x == data.POOLED else category_label(x)) if key == "purpose"
                  else f"Grade {x}" for x in g[key]]
        hover = [f"{n}<br><b>{s:.1%}</b> of {measure.lower()}<br>{int(a):,} loans"
                 for n, s, a in zip(labels, share, g["loans"])]
        with column:
            st.subheader(f"{title}: share of {measure.lower()}")
            ui.show(charts.ranked_bars(labels, share, hover, f"Share of {measure.lower()}", ".0%"),
                    f"mix_{key}", f"Share of {measure.lower()} {title.lower()}")

    st.header("Default rate by year of origination")
    ui.population("mature", "36-month loans to 2015-09, 60-month loans to 2013-09")
    vintages = data.by_group(selected, ["issue_year", "term_months"])
    vintages = vintages[vintages["mature_loans"] >= 10]
    if vintages.empty:
        st.info("No loan in this selection has matured yet.", icon=":material/hourglass_top:")
    else:
        ui.show(charts.vintage_lines(vintages), "vintages",
                "Default rate by issue year for 36-month and 60-month loans")
        st.caption("Bars show 95% confidence intervals (Wilson). 60-month loans had weaker grades "
                   "on average, and also defaulted more within each grade. Later years are "
                   "missing because their loans were still being repaid when the data ends.")
        ui.details("Data by year and term", vintages.assign(
            default_rate=vintages["default_rate"].round(4))[
            ["issue_year", "term_months", "loans", "mature_loans", "defaults", "default_rate"]], {
            "issue_year": "Issue year", "term_months": "Term (months)",
            "loans": st.column_config.NumberColumn("All loans", format="localized"),
            "mature_loans": st.column_config.NumberColumn("Mature loans", format="localized"),
            "defaults": st.column_config.NumberColumn("Defaults", format="localized"),
            "default_rate": st.column_config.NumberColumn("Default rate", format="percent")})


body()
