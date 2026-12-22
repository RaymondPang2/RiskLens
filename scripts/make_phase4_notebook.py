"""Generate notebooks/04_sql_analytics_eda.ipynb.

The notebook reads the SQL analytics layer (scripts/run_analytics.py) and the
Phase 3 training split. Execute it with
    jupyter nbconvert --to notebook --execute --inplace notebooks/04_sql_analytics_eda.ipynb
"""

from __future__ import annotations

import nbformat as nbf

from risklens import config

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Phase 4: SQL Analytics and Exploratory Data Analysis

This notebook has two parts that answer different questions and use different data.

| | Part A: descriptive portfolio analysis | Part B: model-oriented EDA |
|---|---|---|
| Question | What does the LendingClub portfolio look like, and how have loans performed? | How do candidate features behave before modelling? |
| Data | PostgreSQL analytics layer (`analytics.loan_base` and the queries in `sql/analytics/queries/`) | Phase 3 **training split only** (`data/processed/train.parquet`, issued 2007-06 to 2014-12) |
| Population | Full portfolio (2,260,668 loans) for volume and exposure; **eligible mature cohort** for every default rate | Training loans (eligible mature cohort, 2007-06 to 2014-12) |

**Two populations.** `loan_status` is a snapshot taken in 2019-03. A default rate is only computed on the
*eligible mature cohort*: loans whose full term plus 6 months had elapsed by the snapshot, that reached a
final status (Fully Paid or Charged Off/Default), were issued under the current credit policy and have
consistent loan terms. This is the same population as the Phase 3 modelling dataset (572,922 loans).
Unresolved loans are **excluded**, never counted as non-defaults.

**Test data stays untouched.** Part B reads only the training split. The validation and test splits are not
loaded. Part A reports aggregate portfolio statistics across all vintages, as a portfolio report would; no
modelling choice in this phase is based on them.

All relationships here are observational. Default-rate differences between segments are associations,
not causes, and formal hypothesis tests are left to Phase 5. Charts are saved to `reports/figures/`."""),
    code("""import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

from risklens import config
from risklens.analytics import bands, metrics
from risklens.analytics.sql import run_query, run_sql

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 160)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

# Validated reference palette (dataviz skill): categorical slots in fixed order,
# one-hue sequential ramp, blue<->red diverging with a neutral midpoint.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "figure.dpi": 110, "font.size": 9,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False})
PCT = mtick.PercentFormatter(1.0, decimals=None)  # auto decimals: 22.5% is never shown as 23%
FIG_DIR = config.PROJECT_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
CSV_DIR = config.PROJECT_ROOT / "reports" / "analytics"


def save(fig, name):
    fig.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white")


ENGINE = config.get_engine()


def q(name):
    \"\"\"Run an analytics query; fall back to its saved CSV if the database is unavailable.\"\"\"
    try:
        return run_query(ENGINE, name)
    except Exception as exc:  # database not reachable
        print(f"{name}: database unavailable ({type(exc).__name__}); reading saved CSV")
        return pd.read_csv(CSV_DIR / f"{name}.csv")


def rate_with_ci(ax, labels, rate, low, high, color=BLUE, horizontal=False):
    \"\"\"Bars of a rate with 95% Wilson interval whiskers.\"\"\"
    err = np.vstack([rate - low, high - rate])
    if horizontal:
        ax.barh(labels, rate, color=color, height=0.7, xerr=err,
                error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2})
        ax.xaxis.set_major_formatter(PCT)
    else:
        ax.bar(labels, rate, color=color, width=0.7, yerr=err,
               error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2})
        ax.yaxis.set_major_formatter(PCT)"""),

    # ------------------------------------------------------------------ Part A
    md("""---
# Part A: Descriptive portfolio analysis (SQL analytics layer)

Every table below is the output of a query in `sql/analytics/queries/`, run against PostgreSQL with
`risklens.analytics.sql.run_query`. Each query was validated against an independent pandas calculation
(`reports/analytics_validation.md`).

## A1. Headline KPIs"""),
    code("""kpi = q("01_portfolio_kpis").iloc[0]
kpi_table = pd.DataFrame([
    ("Loans originated", "Full portfolio", f"{kpi.total_loans:,.0f}"),
    ("Total originated amount", "Full portfolio", f"${kpi.total_originated_amount / 1e9:,.2f} bn"),
    ("Average loan amount", "Full portfolio", f"${kpi.avg_loan_amount:,.0f}"),
    ("Median loan amount", "Full portfolio", f"${kpi.median_loan_amount:,.0f}"),
    ("Average interest rate (simple)", "Full portfolio", f"{kpi.avg_int_rate_pct:.2f}%"),
    ("Average interest rate (amount-weighted)", "Full portfolio", f"{kpi.amount_weighted_int_rate_pct:.2f}%"),
    ("Average DTI", f"{kpi.loans_with_valid_dti:,.0f} loans with valid DTI", f"{kpi.avg_dti_pct:.2f}%"),
    ("Loans unresolved at snapshot", "Full portfolio", f"{kpi.unresolved_loans:,.0f}"),
    ("Eligible mature-cohort loans", "Eligible", f"{kpi.eligible_loans:,.0f}"),
    ("Defaults among eligible loans", "Eligible", f"{kpi.eligible_defaults:,.0f}"),
    ("Historical default rate (count)", "Eligible",
     f"{kpi.eligible_default_rate:.2%} (95% CI {kpi.eligible_default_rate_ci_low:.2%}-{kpi.eligible_default_rate_ci_high:.2%})"),
    ("Historical default rate (amount-weighted)", "Eligible", f"{kpi.eligible_amount_default_rate:.2%}"),
], columns=["Metric", "Population", "Value"])
kpi_table"""),
    md("""## A2. Loan status distribution and why default rates need mature cohorts"""),
    code("""status = q("19_loan_status_distribution")
display(status[["loan_status", "outcome", "loans", "share_of_loans"]])

colors = {"fully_paid": BLUE, "default": ORANGE, "unresolved": AQUA, "policy_excluded": YELLOW}
names = {"fully_paid": "Fully paid", "default": "Charged off / default", "unresolved": "Unresolved",
         "policy_excluded": "Old credit policy"}
s = status.sort_values("loans")
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh(s["loan_status"], s["loans"], color=s["outcome"].map(colors), height=0.7)
for y, (n, sh) in enumerate(zip(s["loans"], s["share_of_loans"])):
    ax.text(n, y, f"  {n:,.0f} ({sh:.1%})", va="center", fontsize=8, color=INK)
ax.set_xscale("log")
ax.set_xlabel("Loans (log scale)")
ax.set_title("Loan status at the 2019-03 snapshot, full portfolio (2,260,668 loans)")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
ax.legend(handles, names.values(), loc="lower right", fontsize=8)
ax.grid(axis="y", visible=False)
ax.set_xlim(right=s["loans"].max() * 12)
save(fig, "p4_01_loan_status_distribution")
plt.show()"""),
    code("""vint = q("03_status_by_vintage")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, term in zip(axes, (36, 60)):
    d = vint[vint.term_months == term].set_index("issue_year")
    parts = {"Fully paid": d.fully_paid, "Charged off / default": d.defaulted,
             "Unresolved": d.unresolved, "Old credit policy": d.policy_excluded}
    bottom = np.zeros(len(d))
    for (label, v), c in zip(parts.items(), (BLUE, ORANGE, AQUA, YELLOW)):
        share = v / d.loans
        ax.bar(d.index, share, bottom=bottom, color=c, width=0.8, label=label,
               edgecolor="white", linewidth=1)
        bottom += share
    ax.set_title(f"{term}-month loans: outcome mix by issue year")
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xticks(d.index)
    ax.tick_params(axis="x", rotation=45)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout()
save(fig, "p4_02_outcome_mix_by_vintage")
plt.show()
vint.pivot(index="issue_year", columns="term_months", values="unresolved_share")"""),
    code("""funnel = q("02_population_funnel")
display(funnel)
bias = q("20_naive_default_rate_bias")
bias[bias.issue_year >= 2012]"""),
    md("""**Observations.** At the snapshot, 28.2% of 36-month loans issued in 2016, 59.9% of 2017 and 88.0% of
2018 were still unresolved (60-month: 17.1% of 2014 up to 90.0% of 2018). The two naive alternatives move
in opposite directions. For 2017 36-month loans, the resolved-only rate is 20.0%, because early defaults
resolve before most repayments. Counting unresolved loans as non-defaults gives 8.0%. Over the whole
portfolio the two naive rates are 20.0% and 11.9%, against 14.6% for the eligible mature cohort. All default
rates below use the eligible mature cohort: 36-month loans issued up to 2015-09 and 60-month loans up to
2013-09, covering 572,922 loans (25.3% of the portfolio).

## A3. Loan origination trends (full portfolio)"""),
    code("""monthly = q("04_origination_monthly")
monthly["issue_month"] = pd.to_datetime(monthly["issue_month"])
annual = q("05_origination_annual")

fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
ax.plot(monthly.issue_month, monthly.loans, color=NEUTRAL, lw=1, label="Monthly loans")
ax.plot(monthly.issue_month, monthly.loans_rolling_12m, color=BLUE, lw=2,
        label="12-month rolling average")
ax.set_title("Monthly originations (loans)")
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
ax.legend(loc="upper left", fontsize=8)
ax = axes[1]
ax.bar(annual.issue_year, annual.originated_amount / 1e9, color=BLUE, width=0.75)
for x, v in zip(annual.issue_year, annual.originated_amount / 1e9):
    ax.text(x, v, f"{v:.1f}" if v >= 0.1 else "<0.1", ha="center", va="bottom", fontsize=7,
            color=INK)
ax.set_title("Originated amount by year ($ bn)")
ax.set_xticks(annual.issue_year)
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
save(fig, "p4_03_origination_trends")
plt.show()
annual[["issue_year", "months_with_originations", "loans", "originated_amount", "avg_loan_amount",
        "avg_int_rate_pct", "share_60m", "share_grade_ab", "amount_yoy_growth"]]"""),
    md("""**Observations.** Originations grew from 603 loans in 2007 (June to December only) to 495,242 in 2018. Annual
originated amount rose more than 75% a year from 2008 to 2015, flattened in 2016-2017 (-0.3% and +2.9%),
and rose 20.5% to $7.94 bn in 2018. The busiest month was 2016-03 (61,992 loans). From 2010, when 60-month loans
were introduced, their share of loans ranged from 19% (2012) to 35% (2011). Origination growth is descriptive: it reflects platform
growth and funding conditions, which the data does not record."""),

    md("""## A4. Credit grade and interest rate"""),
    code("""grade = q("06_default_by_grade")
sub = q("07_subgrade_rate_vs_default")
display(grade[["grade", "loans", "share_of_amount", "avg_int_rate_pct", "eligible_loans", "defaults",
               "default_rate", "default_rate_ci_low", "default_rate_ci_high", "relative_default_rate"]])

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
rate_with_ci(ax, grade.grade, grade.default_rate, grade.default_rate_ci_low, grade.default_rate_ci_high)
for x, (v, hi) in enumerate(zip(grade.default_rate, grade.default_rate_ci_high)):
    ax.text(x, hi + 0.006, f"{v:.1%}", ha="center", va="bottom", fontsize=8, color=INK)
ax.set_title("Default rate by grade (eligible mature cohort)")
ax.set_xlabel("Grade")
ax = axes[1]
ax.scatter(sub.avg_int_rate_pct / 100, sub.default_rate, s=sub.eligible_loans / 400 + 10,
           color=BLUE, alpha=0.85, edgecolor="white", linewidth=1)
for _, r in sub[sub.sub_grade.str.endswith("1")].iterrows():
    ax.annotate(r.sub_grade, (r.avg_int_rate_pct / 100, r.default_rate), xytext=(4, -10),
                textcoords="offset points", fontsize=7, color=MUTED)
lim = max(sub.avg_int_rate_pct.max() / 100, sub.default_rate.max()) * 1.05
ax.plot([0, lim], [0, lim], color=MUTED, lw=1, ls="--")
ax.text(lim * 0.62, lim * 0.68, "default rate = interest rate", fontsize=7, color=MUTED, rotation=33)
ax.xaxis.set_major_formatter(PCT); ax.yaxis.set_major_formatter(PCT)
ax.set_xlabel("Average interest rate"); ax.set_ylabel("Default rate")
ax.set_title("Sub-grade: interest rate vs default rate (size = loans)")
fig.tight_layout()
save(fig, "p4_04_grade_and_interest_rate")
plt.show()
print("non-monotone sub-grade steps:", sub.loc[sub.monotonicity == "non-monotone", "sub_grade"].tolist())"""),
    md("""**Observations.** Observed default rates rise steadily with grade, from 5.5% (A, 95% CI 5.4-5.7%) to 37.1%
(G, 34.8-39.6%), so G defaults 6.7 times as often as A. Average interest rates rise from 7.1% to 28.1%.
Across the 35 sub-grades, default rates and interest rates rise together; the only breaks in monotonicity
(D3, F1, F3, G1, G2, G4) are small steps, most in thin F-G cells. LendingClub's grade is therefore a strong
summary of observed risk. Because the grade comes from LendingClub's own model, its strength here does not
show which borrower attributes drive risk."""),
    md("""The dashed line marks where the lifetime default rate equals the annual interest rate. It is a visual
reference only: the default rate is a lifetime count of loans, not an annual loss rate, and it ignores
recoveries and the timing of default, so the gap is not a profit margin.

## A5. Default rates by loan purpose"""),
    code("""purpose = q("08_default_by_purpose")
display(purpose[["purpose_label", "eligible_loans", "defaults", "default_rate", "default_rate_ci_low",
                 "default_rate_ci_high", "grade_adjusted_default_rate", "share_grade_efg",
                 "share_of_portfolio_amount", "default_rate_rank"]])

p = purpose.sort_values("default_rate")
fig, ax = plt.subplots(figsize=(8, 4.2))
rate_with_ci(ax, p.purpose_label, p.default_rate, p.default_rate_ci_low, p.default_rate_ci_high,
             horizontal=True)
ax.scatter(p.grade_adjusted_default_rate, p.purpose_label, color=ORANGE, zorder=3, s=28,
           edgecolor="white", linewidth=1, label="Grade-adjusted")
for y, (lab, n) in enumerate(zip(p.purpose_label, p.eligible_loans)):
    ax.text(0.002, y, f"n={n:,}", va="center", fontsize=6.5, color="white" if n > 0 else INK)
ax.axvline(kpi.eligible_default_rate, color=MUTED, lw=1, ls="--")
ax.text(kpi.eligible_default_rate, len(p) - 0.4, " portfolio", fontsize=7, color=MUTED)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE),
                   plt.Line2D([], [], marker="o", ls="", color=ORANGE)],
          labels=["Observed (95% CI)", "Grade-adjusted"], loc="lower right", fontsize=8)
ax.set_title("Default rate by loan purpose (eligible mature cohort)")
ax.grid(axis="y", visible=False)
save(fig, "p4_05_default_by_purpose")
plt.show()"""),
    md("""**Observations.** Small business loans have the highest default rate (24.5%, CI 23.5-25.5%, 7,702 loans),
then moving (19.2%) and home purchase (17.7%). Renewable energy and educational loans have fewer than 1,000
eligible loans and wide intervals, so they are not ranked. The two purposes that dominate exposure sit near
or below the average: debt consolidation 15.4% (60.0% of originated amount) and credit card refinancing
12.0% (23.3%). Grade adjustment narrows the spread. Small business falls to 20.3% and credit card rises to
14.4%, because credit card borrowers are concentrated in better grades (2.7% are E-G, against 23.7% for
small business)."""),
    md("""*Grade-adjusted* applies each purpose's within-grade default rates to the portfolio's overall grade mix.
Where the dot sits close to the bar, the purpose's higher or lower rate is largely explained by its grade
mix. Where it stays apart, the difference persists within grades. Neither shows that the purpose causes
default.

## A6. Income, debt-to-income and loan amount"""),
    code("""inc = q("09_default_by_income_band")
dti = q("10_default_by_dti_band")
amt = q("11_default_by_loan_amount_band")
cols = ["eligible_loans", "defaults", "default_rate", "default_rate_ci_low", "default_rate_ci_high",
        "grade_adjusted_default_rate", "share_of_loans", "eligible_share_grade_ab"]
for name, d, key in (("Income", inc, "income_band"), ("DTI", dti, "dti_band"),
                     ("Loan amount", amt, "loan_amount_band")):
    print(name); display(d[[key] + cols])

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for ax, d, key, title in ((axes[0], inc, "income_band", "Annual income"),
                          (axes[1], dti, "dti_band", "Debt-to-income (excl. new loan)"),
                          (axes[2], amt, "loan_amount_band", "Loan amount")):
    d = d[d.eligible_loans >= 500]   # bands with too few eligible loans are not plotted
    rate_with_ci(ax, d[key], d.default_rate, d.default_rate_ci_low, d.default_rate_ci_high)
    ax.plot(d[key], d.grade_adjusted_default_rate, color=ORANGE, marker="o", lw=2, ms=6,
            markeredgecolor="white", label="Grade-adjusted")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=40)
axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE),
                        plt.Line2D([], [], marker="o", color=ORANGE)],
               labels=["Observed (95% CI)", "Grade-adjusted"], loc="upper right", fontsize=8)
axes[0].set_ylabel("Default rate (eligible mature cohort)")
fig.tight_layout()
save(fig, "p4_06_default_by_income_dti_amount")
plt.show()"""),
    md("""**Observations.**

* **Income:** default rates fall from 20.5% below $30k to 10.1% above $150k. After grade adjustment the
  range is 18.2% to 11.3%: about two thirds of the gap remains within grades.
* **DTI:** default rates rise from 10.9% (0-5%) to 22.8% (35%+). After grade adjustment the rise is
  smaller (11.7% to 17.6%) and flattens above 25%. Higher-DTI borrowers were also placed in worse grades
  (AB share 61% at 0-5% vs 24% at 35%+).
* **Loan amount:** observed rates are flat between 13.9% and 15.1% up to $30k, with 16.2% above $30k.
  After grade adjustment the $30k+ band falls to 12.6%, so its higher raw rate reflects grade mix.
  Amount on its own is a weak signal. Relative to income it is not, as Part B shows (`loan_to_income`).

These are associations in approved loans only. Underwriting decided which applicants reached each band."""),
    md("""## A7. 36-month versus 60-month loans"""),
    code("""term = q("12_term_comparison")
display(term.set_index("term_months").T)
tg = q("13_term_by_grade")
display(tg)

fig, ax = plt.subplots(figsize=(7.5, 3.6))
x = np.arange(len(tg))
ax.bar(x - 0.2, tg.default_rate_36m, width=0.38, color=BLUE, label="36-month")
ax.bar(x + 0.2, tg.default_rate_60m, width=0.38, color=ORANGE, label="60-month")
ax.set_xticks(x, tg.grade)
ax.yaxis.set_major_formatter(PCT)
ax.set_xlabel("Grade")
ax.set_title(f"Default rate by grade and term, issue months "
             f"{pd.Timestamp(term.common_window_start[0]):%Y-%m} to "
             f"{pd.Timestamp(term.common_window_end[0]):%Y-%m} (both terms eligible)")
ax.legend(fontsize=8)
save(fig, "p4_07_term_by_grade")
plt.show()"""),
    md("""**Observations.** 60-month loans account for 28.8% of loans and 39.7% of originated amount. They are larger
($20,738 vs $12,746 on average), carry higher rates (15.9% vs 11.9%), and come from riskier grades (19.7% E-G
vs 3.8%). Their eligible default rate is 25.2% against 13.7% for 36-month loans. Over the same issue
months (2010-05 to 2013-09), the 36-month rate is 12.5%. Within every grade the 60-month rate is higher,
by 2.5 points in grade A and 10.5 points in grade F, 1.3-1.5 times the 36-month rate. Longer terms
coincide with higher default at every grade, but borrowers chose the term, so this is not a causal term
effect. Eligible 60-month loans come from 2010-2013 only."""),
    md("""## A8. Default rates across comparable origination cohorts (vintages)"""),
    code("""vr = q("14_vintage_default_rates")
display(vr[["issue_year", "term_months", "eligible_loans", "coverage", "first_eligible_month",
            "last_eligible_month", "default_rate", "default_rate_ci_low", "default_rate_ci_high",
            "grade_adjusted_default_rate", "change_vs_prior_vintage", "share_grade_ab"]])
qr = q("15_vintage_quarterly_rolling")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
ax = axes[0]
for t, c in ((36, BLUE), (60, ORANGE)):
    d = vr[(vr.term_months == t) & (vr.eligible_loans >= 1000)]
    ax.fill_between(d.issue_year, d.default_rate_ci_low, d.default_rate_ci_high, color=c, alpha=0.15, lw=0)
    ax.plot(d.issue_year, d.default_rate, color=c, lw=2, marker="o", ms=5, label=f"{t}-month observed")
    ax.plot(d.issue_year, d.grade_adjusted_default_rate, color=c, lw=1.5, ls="--",
            label=f"{t}-month grade-adjusted")
ax.yaxis.set_major_formatter(PCT)
ax.set_title("Default rate by issue year (vintages with 1,000+ eligible loans)")
ax.legend(fontsize=7.5, loc="upper left", ncol=2)
ax = axes[1]
qr["quarter_start"] = pd.to_datetime(qr["quarter_start"])
qr = qr[qr.quarter_start >= "2008-01-01"]   # 2007 quarters hold 1-169 eligible loans
ax.bar(qr.quarter_start, qr.default_rate, width=70, color=NEUTRAL, label="Quarterly rate")
ax.plot(qr.quarter_start, qr.rolling_4q_default_rate, color=BLUE, lw=2, label="Rolling 4 quarters (pooled)")
ax.yaxis.set_major_formatter(PCT)
ax.set_title("36-month loans: default rate by issue quarter (2008-Q1 onward)")
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
save(fig, "p4_08_vintage_default_rates")
plt.show()"""),
    md("""**Observations.** For 36-month loans, default rates fell from 15.8% (2008 vintage) to a low of 9.9% (2010),
then rose to 13.6% (2012), 12.3% (2013), 13.7% (2014) and 14.9% (2015, January-September). The
grade-adjusted series follows the same path (10.5% in 2010, 15.0% in 2015), so later vintages performed
worse *within* grades, not only because the grade mix changed. 60-month vintages rose from 21.0% (2010) to
27.7% (2012), with 25.2% for 2013 (January-September). Vintages before 2010 are small (251-4,716 eligible
36-month loans) and their intervals are wide. These are cohort observations: the data does not identify
whether underwriting, borrower demand or the economy caused the changes."""),
    md("""## A9. Portfolio exposure and concentration (full portfolio)"""),
    code("""conc = q("17_concentration_indices")
display(conc)
states = q("18_state_exposure")
expo = q("16_exposure_by_segment")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.1, 1, 1]})
ax = axes[0]
top = states.nsmallest(15, "amount_rank").iloc[::-1]
ax.barh(top.state_code, top.share_of_amount, color=BLUE, height=0.7)
for y, v in enumerate(top.share_of_amount):
    ax.text(v, y, f" {v:.1%}", va="center", fontsize=7.5, color=INK)
ax.xaxis.set_major_formatter(PCT)
ax.set_title("Top 15 states, share of originated amount")
ax.grid(axis="y", visible=False)
ax = axes[1]
cs = states.sort_values("amount_rank")
ax.plot(np.arange(1, len(cs) + 1), cs.cumulative_share_of_amount, color=BLUE, lw=2, marker="o", ms=3)
ax.plot([1, len(cs)], [1 / len(cs), 1], color=MUTED, lw=1, ls="--")
ax.text(len(cs) * 0.55, 0.45, "equal spread", fontsize=7, color=MUTED, rotation=28)
for k in (1, 5, 10):
    v = cs.cumulative_share_of_amount.iloc[k - 1]
    ax.annotate(f"top {k}: {v:.0%}", (k, v), xytext=(8, -12), textcoords="offset points", fontsize=7.5)
ax.yaxis.set_major_formatter(PCT)
ax.set_xlabel("States ranked by originated amount")
ax.set_title("Cumulative share of originated amount")
ax = axes[2]
pp = expo[expo.dimension == "purpose"].sort_values("share_of_originated_amount")
ax.barh(pp.segment, pp.share_of_originated_amount, color=BLUE, height=0.7)
for y, v in enumerate(pp.share_of_originated_amount):
    ax.text(v, y, f" {v:.1%}", va="center", fontsize=7.5, color=INK)
ax.xaxis.set_major_formatter(PCT)
ax.set_title("Share of originated amount by purpose")
ax.grid(axis="y", visible=False)
ax.set_xlim(right=pp.share_of_originated_amount.max() * 1.25)
fig.tight_layout()
save(fig, "p4_09_portfolio_concentration")
plt.show()
expo[expo.dimension.isin(["grade", "term"])][["dimension", "segment", "loans", "share_of_originated_amount",
                                              "outstanding_principal", "share_of_outstanding"]]"""),
    md("""**Observations.**

* **Purpose:** highly concentrated. Debt consolidation and credit card refinancing hold 83.3% of
  originated amount (HHI 0.42, about 2.4 effective segments out of 14).
* **Geography:** moderately concentrated. California holds 14.1%, the top 5 states 42% and the top 10
  59% (HHI 0.053, about 19 effective states). By Census region, the South holds 36.1%.
* **Grade:** B and C hold 56.4% of originated amount, and E-G 10.0%.
* **Outstanding exposure:** $9.51 bn of principal was outstanding at the 2019-03 snapshot. 60-month loans
  hold 51.2% of it, against 39.7% of originated amount, because they amortize more slowly.

Concentration here describes exposure only. Whether a concentration is risky depends on correlated losses,
which this data cannot measure directly."""),

    # ------------------------------------------------------------------ Part B
    md("""---
# Part B: Model-oriented EDA (training split only)

From here on, only `data/processed/train.parquet` is used: 378,587 eligible loans issued 2007-06 to 2014-12,
with the Phase 3 target `default` (1 = Charged Off / Default). The validation and test splits are not read.
Features are as cleaned in Phase 3, before winsorizing, imputation and scaling (those are fitted inside the
pipeline). Correlations and distribution differences are descriptive; Phase 5 tests them formally."""),
    code("""train = pd.read_parquet(config.PROCESSED_DATA_DIR / "train.parquet")
train["outcome"] = np.where(train["default"] == 1, "Defaulted", "Fully paid")
print(train.shape, "| issue months:", train.issue_d.min().date(), "to", train.issue_d.max().date())"""),
    md("""## B1. Class imbalance"""),
    code("""counts = train["default"].value_counts().sort_index()
print(f"fully paid: {counts[0]:,} | defaulted: {counts[1]:,} | default share: {counts[1] / counts.sum():.2%} "
      f"| imbalance ratio {counts[0] / counts[1]:.1f}:1")
by_year = train.groupby(train.issue_d.dt.year).agg(loans=("default", "size"), default_rate=("default", "mean"))
by_term = train.groupby("term_months")["default"].agg(["size", "mean"])
display(by_year.T, by_term)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [1, 1.6]})
ax = axes[0]
ax.bar(["Fully paid", "Defaulted"], counts.values, color=[BLUE, ORANGE], width=0.6)
for x, v in enumerate(counts.values):
    ax.text(x, v, f"{v:,}\\n({v / counts.sum():.1%})", ha="center", va="bottom", fontsize=8)
ax.set_ylim(top=counts.max() * 1.2)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
ax.set_title("Training target balance")
ax = axes[1]
ax.bar(by_year.index, by_year.loans, color=BLUE, width=0.7)
for x, (n, r) in by_year.iterrows():
    ax.text(x, n, f"{r:.1%}", ha="center", va="bottom", fontsize=7.5, color=INK)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
ax.set_title("Training loans by issue year (label = default rate)")
fig.tight_layout()
save(fig, "p4_10_class_imbalance")
plt.show()"""),
    md("""**Observations.** 14.44% of training loans defaulted (54,675 of 378,587), about 5.9 fully paid loans per
default. The default rate varies by year (12.6% to 17.9%) and by term (13.1% for 36-month, 25.2% for 60-month
in training). Training holds all 43,061 eligible 60-month loans; validation and test hold none (Phase 3)."""),
    md("""## B2. Missing data"""),
    code("""miss = train.drop(columns=["outcome"]).isna()
miss_any = miss.mean()[miss.mean() > 0].sort_values(ascending=False)
print(f"{len(miss_any)} of {train.shape[1] - 1} columns have missing values in the training split")
heat = miss[miss_any.index].groupby(train.issue_d.dt.year).mean().T

fig, ax = plt.subplots(figsize=(8.5, 8))
sns.heatmap(heat, cmap=sns.blend_palette(["#f7f7f7"] + SEQ, as_cmap=True), vmin=0, vmax=1, ax=ax,
            cbar_kws={"label": "Share missing", "format": PCT, "shrink": 0.6}, linewidths=0.4, linecolor="white")
ax.set_xlabel("Issue year"); ax.set_ylabel("")
ax.set_title("Missing share by feature and issue year (training split)")
ax.tick_params(axis="y", labelsize=7.5)
save(fig, "p4_11_missing_data_heatmap")
plt.show()
miss_any.head(12).to_frame("missing_share")"""),
    md("""Missingness is structural rather than random: most bureau aggregates were not supplied for loans issued
before 2012, so they are almost entirely missing in 2007-2011 and close to complete afterwards. Phase 3
imputes these with medians and adds missing indicators. Because the gap follows issue date, a missing
indicator partly encodes vintage, which matters when the model is evaluated out of time.

## B3. Numerical feature distributions"""),
    code("""NUM = ["loan_amnt", "int_rate", "annual_inc", "dti", "fico_score", "revol_util", "installment_to_income",
       "loan_to_income", "credit_history_months", "open_acc", "inq_last_6mths", "acc_open_past_24mths",
       "mort_acc", "bc_util", "emp_length_years", "revol_bal"]
LOG = {"annual_inc", "revol_bal"}
display(train[NUM].describe(percentiles=[0.01, 0.5, 0.99]).T)

fig, axes = plt.subplots(4, 4, figsize=(13, 10))
for ax, col in zip(axes.ravel(), NUM):
    v = train[[col, "outcome"]].dropna()
    lo, hi = v[col].quantile([0.005, 0.995])
    v = v[v[col].between(lo, hi)]
    x = np.log10(v[col].clip(lower=1)) if col in LOG else v[col]
    bins = np.histogram_bin_edges(x, bins=40)
    for name, c in (("Fully paid", BLUE), ("Defaulted", ORANGE)):
        ax.hist(x[v.outcome == name], bins=bins, density=True, histtype="step", lw=1.6, color=c, label=name)
    ax.set_title(f"{col}{' (log10)' if col in LOG else ''}", fontsize=8.5)
    ax.tick_params(labelsize=7)
    ax.set_yticks([])
axes[0, 0].legend(fontsize=7)
fig.suptitle("Feature distributions by outcome, training split (0.5-99.5 percentile range, density)",
             fontweight="bold", y=1.0)
fig.tight_layout()
save(fig, "p4_12_numeric_distributions")
plt.show()"""),
    md("""## B4. Defaulted versus fully paid loans"""),
    code("""BOX = ["int_rate", "fico_score", "dti", "annual_inc", "loan_amnt", "installment_to_income",
       "revol_util", "inq_last_6mths"]
fig, axes = plt.subplots(2, 4, figsize=(13, 6))
for ax, col in zip(axes.ravel(), BOX):
    d = train[[col, "outcome"]].dropna()
    sns.boxplot(data=d, x="outcome", y=col, order=["Fully paid", "Defaulted"], hue="outcome",
                palette={"Fully paid": BLUE, "Defaulted": ORANGE}, width=0.55, showfliers=False,
                ax=ax, legend=False, linewidth=1)
    if col == "annual_inc":
        ax.set_yscale("log")
    ax.set_xlabel(""); ax.set_title(col, fontsize=9)
fig.suptitle("Box plots by outcome, training split (whiskers 1.5 IQR, outliers hidden)",
             fontweight="bold", y=1.0)
fig.tight_layout()
save(fig, "p4_13_boxplots_default_vs_paid")
plt.show()
med = train.groupby("outcome")[BOX].median().T
med["difference"] = med["Defaulted"] - med["Fully paid"]
med"""),
    md("""**Observations.** Defaulted loans have higher median interest rates (15.0% vs 12.5%), lower FICO scores
(682 vs 692), higher DTI (18.1% vs 16.2%), lower incomes ($55k vs $62k), a larger share of monthly income
going to the installment (8.5% vs 7.2%) and more recent inquiries. The interquartile ranges overlap heavily
for every feature. No single variable separates the classes, which is what a multivariate model is for."""),
    md("""## B5. Correlations"""),
    code("""CORR = ["int_rate", "sub_grade_num", "fico_score", "dti", "dti_incl_loan", "annual_inc", "loan_amnt",
        "installment_to_income", "loan_to_income", "revol_util", "bc_util", "percent_bc_gt_75",
        "revol_bal_to_income", "open_acc", "total_acc", "num_sats", "acc_open_past_24mths",
        "num_tl_op_past_12m", "inq_last_6mths", "mort_acc", "credit_history_months", "term_months",
        "emp_length_years", "tot_hi_cred_lim", "default"]
corr = train[CORR].corr(method="spearman")
fig, ax = plt.subplots(figsize=(10.5, 9))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, cmap=sns.blend_palette(["#0f4a96", "#338ced", "#efefef", "#ec4647", "#a51d1e"], as_cmap=True),
            vmin=-1, vmax=1, center=0, square=True, linewidths=0.4, linecolor="white",
            annot=True, fmt=".2f", annot_kws={"size": 6}, cbar_kws={"shrink": 0.6, "label": "Spearman rho"}, ax=ax)
ax.set_title("Spearman correlation, selected features and target (training split)")
ax.tick_params(labelsize=7.5)
save(fig, "p4_14_correlation_heatmap")
plt.show()

pairs = corr.where(~np.tril(np.ones_like(corr, dtype=bool))).stack().rename("rho")
print("Most correlated feature pairs (|rho|):")
display(pairs.drop(index="default", level=1, errors="ignore").abs().sort_values(ascending=False).head(10))"""),
    md("""**Observations.** Several features are near-duplicates: `open_acc` and `num_sats` (rho 0.998), `int_rate` and
`sub_grade_num` (0.98), `installment_to_income` and `loan_to_income` (0.98), `dti` and `dti_incl_loan` (0.91),
and the utilization measures (`bc_util`, `percent_bc_gt_75`, `revol_util`: 0.69-0.86). Linear models need
regularization or a choice within each pair. Tree models tolerate them, but their importances will be split."""),
    code("""num_cols = [c for c in train.select_dtypes("number").columns if c not in ("id", "default")]
target_corr = train[num_cols].corrwith(train["default"], method="spearman").dropna()
top = target_corr.reindex(target_corr.abs().sort_values(ascending=False).index).head(20)[::-1]
fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.barh(top.index, top.values, color=np.where(top.values > 0, ORANGE, BLUE), height=0.7)
for y, v in enumerate(top.values):
    ax.text(v, y, f" {v:+.3f} " if v > 0 else f" {v:+.3f} ", va="center",
            ha="left" if v > 0 else "right", fontsize=7.5, color=INK)
ax.axvline(0, color=MUTED, lw=0.8)
ax.set_xlim(top.min() - 0.08, top.max() + 0.08)
ax.set_title("Spearman correlation with default (top 20 numeric features, training split)")
ax.set_xlabel("rho (positive = higher value, more defaults)")
ax.grid(axis="y", visible=False)
save(fig, "p4_15_feature_target_correlation")
plt.show()
top[::-1].to_frame("spearman_rho_with_default")"""),
    md("""**Observations.** Every single-feature correlation with default is weak (|rho| at most 0.20). The strongest
are LendingClub's own pricing (`sub_grade_num` 0.196, `int_rate` 0.193), then term (0.110), FICO (-0.110)
and the Phase 3 affordability features (`dti_incl_loan` 0.099, `loan_to_income` 0.095,
`installment_to_income` 0.095). These all correlate more strongly with default than the raw `dti`
(0.073) or `annual_inc` (-0.083). Correlation is a monotone, univariate screen. It says nothing about
interactions or about predictive value once grade is known."""),
    md("""## B6. Default rates by borrower characteristics (training split)"""),
    code("""t = train.copy()
t["fico_band"] = pd.cut(t.fico_score, [600, 670, 700, 730, 760, 851], right=False,
                        labels=["<670", "670-699", "700-729", "730-759", "760+"])
t["emp_length"] = t.emp_length_years.map(lambda v: "missing" if pd.isna(v) else
                                         ("<1" if v == 0 else ("10+" if v == 10 else f"{int(v)}")))
t["inquiries_6m"] = t.inq_last_6mths.clip(upper=3).map(lambda v: "missing" if pd.isna(v) else
                                                       ("3+" if v == 3 else f"{int(v)}"))
CHAR = [("fico_band", "FICO score", None), ("home_ownership", "Home ownership", None),
        ("verification_status", "Income verification", None), ("emp_length", "Employment length (years)",
        ["<1", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10+", "missing"]),
        ("inquiries_6m", "Credit inquiries, last 6 months", ["0", "1", "2", "3+"]),
        ("ever_delinquent_flag", "Any delinquency on file", None)]
fig, axes = plt.subplots(2, 3, figsize=(13, 6.8), sharey=True)
tables = {}
for ax, (col, title, order) in zip(axes.ravel(), CHAR):
    d = metrics.default_rate_table(t.assign(default_flag=t["default"]), col)
    d[col] = d[col].astype(str).replace({"0": "No", "1": "Yes"}) if col.endswith("_flag") else d[col].astype(str)
    if order:
        d = d.set_index(col).reindex(order).dropna(subset=["eligible_loans"]).reset_index()
    d = d[d.eligible_loans >= 200]
    tables[col] = d
    rate_with_ci(ax, d[col], d.default_rate, d.default_rate_ci_low, d.default_rate_ci_high)
    ax.axhline(t["default"].mean(), color=MUTED, lw=1, ls="--")
    ax.set_title(title); ax.tick_params(axis="x", rotation=30, labelsize=7.5)
fig.suptitle("Default rate by borrower characteristic, training split (95% CI; dashed = training average)",
             fontweight="bold", y=1.0)
fig.tight_layout()
save(fig, "p4_16_default_by_borrower_characteristics")
plt.show()
pd.concat({k: v.set_index(k)[["eligible_loans", "default_rate"]] for k, v in tables.items()})"""),
    md("""**Observations.** FICO shows the clearest gradient after grade: 19.2% below 670 down to 5.7% at 760+.
Renters default more than mortgage holders (16.4% vs 12.6%). Inquiries in the last 6 months rise from 12.6%
(none) to 19.2% (3+). Employment length is flat (13.6-14.9%) except for missing values (19.9%), so its
missingness carries the signal. Verified-income loans default *more* (16.7%) than unverified ones (12.0%),
probably because LendingClub chose which applications to verify. This shows how selection makes univariate
comparisons misleading. A delinquency on file makes little difference (14.7% vs 14.2%)."""),
    md("""## Summary

The findings, with their numbers, business meaning and limitations, are written up in
[`reports/phase4_findings.md`](../reports/phase4_findings.md). Metric definitions are in
[`docs/business_metrics.md`](../docs/business_metrics.md), and the SQL objects are documented in
[`docs/analytics_layer.md`](../docs/analytics_layer.md).

Inputs for Phase 5 (hypothesis testing) and Phase 6 (modelling), without testing them here:

* Grade, sub-grade and interest rate show the steepest default gradients, but they encode LendingClub's own
  risk model. Phase 6 should compare models with and without them.
* Several borrower gradients (DTI, income, loan amount, purpose) shrink after grade adjustment. Phase 5
  should test whether they remain once grade is controlled for.
* The target is imbalanced (about 1 default per 6 loans), so Phase 6 needs class weighting or threshold
  tuning, and should be evaluated with PR-AUC as well as ROC-AUC.
* Bureau-aggregate missingness follows issue date (before 2012). Missing indicators may act as a vintage
  proxy, which out-of-time evaluation will reveal."""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = config.PROJECT_ROOT / "notebooks" / "04_sql_analytics_eda.ipynb"
nbf.write(nb, out)
print(f"wrote {out}")
