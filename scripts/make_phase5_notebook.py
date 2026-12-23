"""Generate notebooks/05_statistical_analysis.ipynb.

The notebook runs the Phase 5 analysis (src/risklens/statistics/) on the
training split and saves the p5_* figures. Execute it with
    jupyter nbconvert --to notebook --execute --inplace notebooks/05_statistical_analysis.ipynb
"""

from __future__ import annotations

import nbformat as nbf

from risklens import config

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Phase 5: Statistical Analysis and Hypothesis Testing

**Question.** Which borrower and loan characteristics are associated with default, how strongly, and does the
association survive once other characteristics are held fixed?

**Data.** The Phase 3 **training split only** (`data/processed/train.parquet`): the eligible mature cohort issued
2007-06 to 2014-12, 378,587 loans with a final outcome (Fully Paid, or Charged Off/Default). Every loan was observed
for its full term plus 6 months, so maturity is controlled by design; issue vintage is controlled explicitly where it
matters (Q7 strata, issue-year terms in the regression). The validation and test splits are not read:
`research.load_training_data` refuses any other file and checks the date range.

**Method.** Seven research questions, 16 primary hypothesis tests (Welch t, Mann-Whitney U, chi-square, two-proportion
z, trend and Cochran-Mantel-Haenszel tests) with Holm and Benjamini-Hochberg corrections, and three logistic
regressions for adjusted odds ratios. All code is in `src/risklens/statistics/`; `scripts/run_statistics.py` writes the
same results to `reports/statistics/`.

**Reading the results.** With 378,587 loans, a z-test detects a default-rate difference of 0.32 percentage points
with 80% power. Almost anything is "significant". Every conclusion is therefore based on effect sizes and on a
business scale, the difference in default rates, with a materiality threshold of **2 percentage points** fixed before
the analysis. All results are associations in accepted loans, not causal effects."""),
    code("""import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

from risklens import config
from risklens.statistics import descriptive as desc
from risklens.statistics import hypothesis as ht
from risklens.statistics import inference, research

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 180)
pd.set_option("display.max_colwidth", 120)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

# Validated reference palette (dataviz skill), as in Phase 4: blue = fully paid, orange = default.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
DIVERGING = ["#0f4a96", "#338ced", "#efefef", "#ec4647", "#a51d1e"]
plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "figure.dpi": 110, "font.size": 9,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False})
PCT = mtick.PercentFormatter(1.0, decimals=None)  # auto decimals: never rounds a tick label
FIG_DIR = config.PROJECT_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white")


def ci_err(rate, low, high):
    return np.vstack([np.asarray(rate) - np.asarray(low), np.asarray(high) - np.asarray(rate)])


df = research.load_training_data()
data = research.add_analysis_columns(df)
analysis = research.run_all(df)
Q = {q.key: q for q in analysis.questions}
R = analysis.results
analysis.data_summary"""),

    md("""## 1. Data integrity and population

| Check | How it is enforced |
|---|---|
| Test split untouched | Only `train.parquet` is read; the loader raises for any other file or for loans issued after 2014-12 (tested) |
| Unresolved loans excluded | The training split contains only loans with a final status; the loader raises if any outcome is missing |
| Maturity | Every loan had its full term + 6 months to resolve (36-month loans issued to 2014-12 in training, 60-month to 2013-09) |
| Vintage | Default rates vary by issue year (table below); Q7 compares terms within the same issue months and within grade x issue-year strata, and the regressions include issue-year terms |
| Leakage | Only origination-time fields are read (`research.ANALYSIS_COLUMNS`, checked against the Phase 3 column registry in the tests) |
| Selection bias | Accepted loans only: see the limitations section |"""),
    code("""yr = desc.conditional_default_rates(data, "issue_year")
term = desc.conditional_default_rates(data, "term")
display(yr[["issue_year", "loans", "defaults", "default_rate", "ci_low", "ci_high"]])
display(term[["term", "loans", "defaults", "default_rate", "ci_low", "ci_high"]])"""),
    md("""Default rates differ by vintage (12.6% for 2009 to 16.2% for 2012; the 251 loans of 2007 are too few to read) and
nearly double for 60-month loans. Both are reasons to compare like with like below.

## 2. Descriptive statistics by outcome

Mean, median, variance, standard deviation, quartiles and IQR of the main numeric variables for fully paid and
defaulted loans (training split; percent scales for DTI and utilization)."""),
    code("""cols = ["dti_pct", "annual_inc", "log_annual_inc", "revol_util_pct", "loan_amnt", "int_rate",
        "fico_score", "credit_history_months", "inq_last_6mths", "delinq_2yrs"]
summary = desc.describe_by_outcome(data, cols)
summary[["variable", "group", "n", "missing", "mean", "median", "variance", "std", "q1", "q3", "iqr",
         "skewness", "excess_kurtosis"]]"""),
    md("""Defaulted loans had higher DTI (mean 18.23% vs 16.60%), lower income (median \\$55,000 vs \\$62,000), higher revolving
utilization (mean 58.97% vs 54.83%), lower FICO (mean 690.5 vs 700.4) and more recent inquiries (0.94 vs 0.76). The
interquartile ranges of the two groups overlap heavily for every variable: these are shifts of a few points
between two broad distributions, which is why the standardized effect sizes below are small.

Income is extremely right-skewed (skewness 32.2, a few incomes in the millions); its log is nearly symmetric
(skewness 0.19), so the income t-test uses log income.

### Conditional default probabilities

P(default | segment) with 95% Wilson intervals, for the banded variables."""),
    code("""for key, name in [("Q1", "by_band"), ("Q4", "by_band"), ("Q3", "by_grade"), ("Q6", "by_count")]:
    t = Q[key].tables[name]
    display(t.drop(columns=[c for c in ["share"] if c in t]).style.format(
        {"default_rate": "{:.2%}", "ci_low": "{:.2%}", "ci_high": "{:.2%}", "lift": "{:.2f}",
         "loans": "{:,}", "defaults": "{:,}"}).set_caption(f"{key}: {Q[key].question}"))"""),

    md("""### Correlations

Pearson's r measures linear association and, with the 0/1 outcome, equals the point-biserial correlation. Spearman's
rho uses ranks and is robust to the skewed amounts. Both are computed pairwise on training loans."""),
    code("""corr_t = analysis.correlation_with_target.sort_values("pearson_r", key=abs, ascending=False)
display(corr_t)

fig, axes = plt.subplots(1, 2, figsize=(15, 6.6))
cmap = sns.blend_palette(DIVERGING, as_cmap=True)
for ax, (name, m) in zip(axes, [("Pearson", analysis.pearson), ("Spearman", analysis.spearman)]):
    mask = np.triu(np.ones_like(m, dtype=bool), k=1)
    sns.heatmap(m, mask=mask, cmap=cmap, vmin=-1, vmax=1, center=0, ax=ax, square=True,
                linewidths=0.4, linecolor="white", cbar_kws={"shrink": 0.6, "label": name})
    ax.set_title(f"{name} correlation, training split ({len(data):,} loans, pairwise complete)")
    ax.grid(False)
    ax.tick_params(labelsize=7)
fig.tight_layout()
save(fig, "p5_01_correlation_heatmaps")"""),
    md("""The strongest single correlations with default are LendingClub's own sub-grade (r = 0.201) and interest rate
(0.197), then FICO (-0.110), term (0.110), loan-to-income (0.100) and installment-to-income (0.097). DTI (0.073),
revolving utilization (0.061) and income (-0.055; Spearman -0.083) are weaker. Every correlation with the binary
outcome is below 0.21 in absolute value: no single variable separates defaults from repayments well.

Among predictors, loan amount and installment (Spearman 0.98), sub-grade and interest rate (0.98) and the two
income ratios (0.98) are near-duplicates. This matters for the regression (section 5).

## 3. Hypothesis tests

All 16 primary tests, with Holm (family-wise) and Benjamini-Hochberg (false discovery rate) adjusted p-values
across the family. The same table, with the hypotheses and assumption checks of every test, is in
`reports/statistics/hypothesis_tests.md`."""),
    code("""R[["test_id", "question", "comparison", "test", "n1", "n2", "statistic_name", "statistic", "dof",
   "p_value", "p_holm", "p_bh", "effect_name", "effect", "effect_ci_low", "effect_ci_high", "magnitude",
   "rate_gap", "rate_gap_ci_low", "rate_gap_ci_high", "verdict"]]"""),
    code("""for r in R.itertuples():
    print(f"{r.test_id} {r.question} {r.comparison}\\n  H0: {r.h0}\\n  H1: {r.h1}\\n"
          f"  Why: {r.why_this_test}\\n  Assumptions: {r.assumptions}\\n  Result: {r.interpretation}\\n")"""),

    md("""### Assumptions, in brief

* **Independence.** Each loan is one observation. Loans issued in the same month share economic conditions, which
  makes the univariate p-values somewhat optimistic; the regression uses standard errors clustered by issue month.
  Repeat borrowers cannot be identified (member ids are empty in the source).
* **Welch t-tests (T01, T06, T08).** Normality tests are meaningless at this size (they reject any deviation), so
  shape is reported instead: |skewness| <= 0.35 and |excess kurtosis| <= 3.9 in every group, and with more than
  54,000 loans per group the sampling distribution of the mean is normal by the central limit theorem. Variances
  differ slightly (Brown-Forsythe p < 1e-8, variance ratios 0.93-1.03), which Welch's test allows.
* **Mann-Whitney U (T02, T07, T09).** Tests whether one group tends to have larger values (stochastic dominance), not
  a difference in medians. Ties are handled by the tie-corrected normal approximation.
* **Chi-square tests (T03, T04, T12).** Smallest expected cell count 46.9 (purpose x default); no cell below 5.
* **Two-proportion z-tests (T10, T11, T14, T15).** Smallest expected cell count 6,747; the normal approximation is exact
  for practical purposes.
* **CMH (T16).** A single common odds ratio assumes homogeneous odds ratios across strata. Breslow-Day p = 0.010
  indicates mild heterogeneity (the 60-month odds ratio varies somewhat across grade x year strata), so the common
  odds ratio is an average; the per-grade rates are shown in figure p5_05.

### Statistical versus practical significance"""),
    code("""mde = analysis.mde
display(mde)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
n = np.logspace(2.5, 6, 200)
p0 = analysis.data_summary["default_rate"]
axes[0].plot(n, [ht.minimum_detectable_difference(p0, int(k // 2), int(k // 2)) for k in n],
             color=BLUE, lw=2)
axes[0].axhline(ht.MATERIAL_RATE_DIFF, color=ORANGE, ls="--", lw=1.2)
axes[0].text(400, ht.MATERIAL_RATE_DIFF * 1.08, "materiality threshold (2 pp)", color=INK, fontsize=8)
ntr = len(data)
mtr = ht.minimum_detectable_difference(p0, ntr // 2, ntr // 2)
axes[0].plot([ntr], [mtr], "o", color=INK, ms=8)
axes[0].annotate(f"training split: {mtr * 100:.2f} pp", (ntr, mtr), xytext=(-150, 20),
                 textcoords="offset points", fontsize=8, arrowprops={"arrowstyle": "-", "color": MUTED})
axes[0].set_xscale("log"); axes[0].yaxis.set_major_formatter(PCT)
axes[0].set_xlabel("Total loans (two equal groups)")
axes[0].set_ylabel("Detectable default-rate difference")
axes[0].set_title("Smallest difference detected with 80% power (alpha = 0.05)")

pts = pd.concat([R.assign(kind="primary test"),
                 Q["Q2"].posthoc.assign(kind="purpose vs rest (post hoc)")], ignore_index=True)
pts["neglog10p"] = -np.log10(pts["p_holm"].clip(lower=1e-300))
pts["gap"] = np.where(pts["kind"] == "primary test", pts["rate_gap"], pts["estimate"]).astype(float)
for kind, color, marker in [("primary test", BLUE, "o"), ("purpose vs rest (post hoc)", AQUA, "s")]:
    s = pts[pts["kind"] == kind]
    axes[1].scatter(s["gap"].abs(), s["neglog10p"], s=40, color=color, marker=marker, label=kind,
                    edgecolor="white", linewidth=1)
axes[1].axhline(-np.log10(0.05), color=MUTED, ls=":", lw=1)
axes[1].axvline(ht.MATERIAL_RATE_DIFF, color=ORANGE, ls="--", lw=1.2)
axes[1].text(ht.MATERIAL_RATE_DIFF * 1.05, 250, "2 pp", color=INK, fontsize=8)
axes[1].text(0.15, -np.log10(0.05) + 6, "Holm-adjusted p = 0.05", color=INK, fontsize=8)
axes[1].set_xscale("log"); axes[1].xaxis.set_major_formatter(PCT)
axes[1].set_xlabel("|Default-rate gap| (log scale)")
axes[1].set_ylabel("-log10(Holm-adjusted p), capped at 300")
axes[1].set_title("Significant is not the same as material")
axes[1].legend(loc="center left", fontsize=8)
fig.tight_layout()
save(fig, "p5_02_significance_vs_practical")"""),
    md("""All 16 primary tests are significant after Holm correction. Only 12 are material: the four delinquency tests (Q6)
are significant with default-rate gaps of 0.44-0.69 points. At this sample size a 0.32-point difference is detectable,
so a p-value says almost nothing about importance.

## 4. Results by research question

### Q1 and Q4, Q5: DTI, income and revolving utilization"""),
    code("""fig, axes = plt.subplots(2, 3, figsize=(14, 7.6))
specs = [("dti_pct", "DTI (%)", None), ("annual_inc", "Annual income ($, log scale)", "log"),
         ("revol_util_pct", "Revolving utilization (%)", None)]
# Box: quartiles and median; whiskers 1.5 IQR; outliers hidden for readability.
for j, (col, label, scale) in enumerate(specs):
    d = data[[col, "default"]].dropna()
    groups = [d.loc[d["default"] == 0, col], d.loc[d["default"] == 1, col]]
    bp = axes[0, j].boxplot(groups, tick_labels=["Fully paid", "Default"], showfliers=False,
                            patch_artist=True, widths=0.5, medianprops={"color": INK, "lw": 1.5})
    for patch, c in zip(bp["boxes"], [BLUE, ORANGE]):
        patch.set_facecolor(c); patch.set_alpha(0.85); patch.set_edgecolor("white")
    axes[0, j].set_title(label, fontsize=9)
    if scale:
        axes[0, j].set_yscale("log")
    for g, c, name in [(groups[0], BLUE, "Fully paid"), (groups[1], ORANGE, "Default")]:
        x = np.sort(g.to_numpy())
        axes[1, j].plot(x, np.arange(1, x.size + 1) / x.size, color=c, lw=2, label=name)
    if scale:
        axes[1, j].set_xscale("log")
    axes[1, j].yaxis.set_major_formatter(PCT)
    axes[1, j].set_xlabel(label); axes[1, j].set_ylabel("Cumulative share of loans")
    axes[1, j].set_title("Empirical CDF", fontsize=9)
axes[1, 0].legend(loc="lower right")
axes[1, 2].set_xlim(0, 130)
fig.suptitle("Distributions by outcome, training split (54,675 defaults, 323,912 fully paid).\\n"
             "Top: box plots (median, quartiles, whiskers at 1.5 IQR, outliers hidden). "
             "Bottom: empirical CDFs.", fontweight="bold")
fig.tight_layout()
save(fig, "p5_03_distributions_by_outcome")"""),
    code("""fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
for ax, (key, label) in zip(axes, [("Q1", "DTI (%)"), ("Q4", "Annual income ($)"),
                                   ("Q5", "Revolving utilization (%)")]):
    t = Q[key].tables["by_decile"]
    ax.errorbar(t["median_value"], t["default_rate"], yerr=ci_err(t["default_rate"], t["ci_low"], t["ci_high"]),
                color=BLUE, marker="o", ms=6, lw=2, capsize=2, ecolor=INK, elinewidth=0.8)
    ax.axhline(analysis.data_summary["default_rate"], color=MUTED, ls=":", lw=1)
    ax.set_xlabel(f"{label}, decile median" + (" (log scale)" if key == "Q4" else ""))
    if key == "Q4":
        ax.set_xscale("log")
        ax.set_xticks([30_000, 50_000, 75_000, 100_000, 150_000])
        ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
        ax.xaxis.set_minor_formatter(mtick.NullFormatter())
    ax.set_title(f"Default rate by {label.split(' (')[0]} decile")
axes[0].yaxis.set_major_formatter(PCT)
axes[0].set_ylabel("Default rate (95% Wilson CI)")
axes[0].text(4, analysis.data_summary["default_rate"] + 0.003, "training average", fontsize=8, color=INK)
fig.tight_layout()
save(fig, "p5_04_default_rate_by_decile")"""),
    md("""**Q1 (DTI).** Defaulted loans had a mean DTI 1.63 points higher (18.23% vs 16.60%, 95% CI 1.56-1.70; Welch
t = 44.7). Cohen's d = 0.21 and a random defaulted loan has the higher DTI with probability 0.560: a small
standardized effect. On the business scale it is material: the default rate rises steadily from 11.0% in the lowest
DTI decile to 19.1% in the highest, and the top quartile defaults 6.56 points more often than the bottom quartile
(95% CI 6.24-6.88).

**Q4 (income).** The geometric mean income of defaulted loans is 0.884 times that of fully paid loans (95% CI
0.880-0.889; d = -0.23, small). Default rates fall from 19.5% in the lowest income decile (median \\$26,880) to 9.9%
in the highest (median \\$150,000); the top quartile defaults 7.68 points less often than the bottom quartile. The
decline flattens above \\$100k (10.4% for \\$100k-150k, 10.1% for \\$150k+).

**Q5 (revolving utilization).** Mean utilization was 4.14 points higher for defaulted loans (58.97% vs 54.83%;
d = 0.17, negligible by Cohen's convention). Default rates rise from 10.2% in the lowest decile to 17.9% in the highest
(top vs bottom quartile +5.55 points), and borrowers at or above 75% utilization default at 17.00% against 13.63%
(+3.37 points, risk ratio 1.25). Material on the business scale, but see section 5: the association disappears once
LendingClub's grade is held fixed.

### Q2 and Q3: purpose and grade"""),
    code("""fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.3]})
g = Q["Q3"].tables["by_grade"]
axes[0].bar(g["grade"], g["default_rate"], color=BLUE, width=0.7,
            yerr=ci_err(g["default_rate"], g["ci_low"], g["ci_high"]),
            error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2})
for x, (r, nl) in enumerate(zip(g["default_rate"], g["loans"])):
    axes[0].text(x, r + 0.012, f"{r:.1%}", ha="center", fontsize=8, color=INK)
    axes[0].text(x, 0.005, f"n={nl:,}", ha="center", fontsize=6.5, color="white", rotation=90, va="bottom")
axes[0].yaxis.set_major_formatter(PCT)
axes[0].set_title("Default rate by LendingClub grade (95% Wilson CI)")
axes[0].set_xlabel("Grade"); axes[0].set_ylabel("Default rate")

p = Q["Q2"].tables["by_purpose"].sort_values("default_rate")
axes[1].barh(p["purpose"].str.replace("_", " "), p["default_rate"], color=BLUE, height=0.7,
             xerr=ci_err(p["default_rate"], p["ci_low"], p["ci_high"]),
             error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2})
axes[1].axvline(analysis.data_summary["default_rate"], color=MUTED, ls=":", lw=1)
for y, (r, nl) in enumerate(zip(p["default_rate"], p["loans"])):
    axes[1].text(0.003, y, f"n={nl:,}", va="center", fontsize=7, color="white")
axes[1].xaxis.set_major_formatter(PCT)
axes[1].set_title("Default rate by loan purpose (95% Wilson CI; dotted = training average)")
axes[1].grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "p5_05_default_rate_grade_purpose")
display(Q["Q3"].posthoc[["group1", "group2", "rate1", "rate2", "estimate", "estimate_ci_low",
                         "estimate_ci_high", "p_holm", "material"]])
display(Q["Q2"].posthoc[["group1", "n1", "rate1", "rate2", "estimate", "risk_ratio", "p_holm", "p_bh",
                         "material"]].sort_values("estimate"))"""),
    md("""**Q3 (grade).** Default rates rise monotonically from 5.57% (A) to 36.93% (G) (chi-square = 14,465 on 6 df;
trend z = -120.1). Cramér's V = 0.195 is the largest standardized effect among the categorical tests. Every adjacent
pair of grades differs by 4.0 to 6.3 points, all significant after Holm correction and all material. The grades
separate risk as designed; this is LendingClub's own risk model, not an independent borrower characteristic.

**Q2 (purpose).** Purpose is associated with default (chi-square = 1,405 on 13 df), but Cramér's V = 0.061 is
negligible because 80% of loans are debt consolidation or credit card refinancing with similar rates (15.2% and
11.9%). The spread among purposes with at least 1,000 loans is large: small business 24.9% vs car 10.8% (+14.05
points). In the one-vs-rest post-hoc tests (Holm within the 14 comparisons), small business (+10.6 points), moving,
other, medical and house loans default materially more than all other loans (by at least 2 points); debt
consolidation is significantly higher but by only 1.7 points. Car, credit card, major purchase, wedding and home
improvement loans default materially less. Educational, renewable energy and vacation loans are not significantly
different from the rest after correction (325, 326 and 2,329 loans).

### Q6: previous delinquencies"""),
    code("""fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
t = Q["Q6"].tables["by_count"]
axes[0].bar(t["delinq_2yrs_cat"], t["default_rate"], color=BLUE, width=0.6,
            yerr=ci_err(t["default_rate"], t["ci_low"], t["ci_high"]),
            error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 3})
for x, (r, hi_, nl) in enumerate(zip(t["default_rate"], t["ci_high"], t["loans"])):
    axes[0].text(x, hi_ + 0.004, f"{r:.1%}\\nn={nl:,}", ha="center", fontsize=7.5, color=INK)
axes[0].set_ylim(0, 0.2); axes[0].yaxis.set_major_formatter(PCT)
axes[0].set_xlabel("30+ day delinquencies in the 2 years before the loan")
axes[0].set_title("Default rate by recent delinquencies (95% CI)")
rows = R[R["question"] == "Q6"]
axes[1].errorbar(rows["rate_gap"] * 100, range(len(rows)),
                 xerr=ci_err(rows["rate_gap"] * 100, rows["rate_gap_ci_low"] * 100, rows["rate_gap_ci_high"] * 100),
                 fmt="o", color=BLUE, ecolor=INK, capsize=3, ms=7)
axes[1].set_yticks(range(len(rows)), [f"{a} {b}" for a, b in zip(rows["test_id"], rows["comparison"])], fontsize=8)
axes[1].axvline(0, color=MUTED, lw=1)
axes[1].axvline(2, color=ORANGE, ls="--", lw=1.2)
axes[1].text(2.05, 0, "2 pp", fontsize=8, color=INK)
axes[1].set_xlim(-0.5, 2.6)
axes[1].set_xlabel("Default-rate gap used for materiality (pp, 95% CI)")
axes[1].set_title("Q6 tests: significant, below 2 pp")
fig.tight_layout()
save(fig, "p5_06_delinquency")"""),
    md("""**Q6 (delinquencies).** Borrowers with a 30+ day delinquency in the previous 2 years defaulted at 15.01% against
14.32% (+0.69 points, 95% CI 0.39-0.99; risk ratio 1.05). The count shows a weak gradient (14.3% for none, 14.6% for
one, 15.8% for two or more) and any delinquency on file adds 0.44 points. All four tests are significant after Holm
correction and none is material. In the regression the association vanishes entirely (adjusted odds ratio 0.996,
95% CI 0.967-1.025). A likely reason is selection: LendingClub priced past delinquency into the grade and declined
the worst cases, so the accepted borrowers with a delinquency are otherwise stronger. The data cannot test this.

### Q7: 36- versus 60-month loans in comparable mature cohorts"""),
    code("""display(Q["Q7"].tables["cohort"])
tg = Q["Q7"].tables["by_grade"]
fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(len(research.GRADES))
for off, termname, color in [(-0.15, "36-month", BLUE), (0.15, "60-month", ORANGE)]:
    s = tg[tg["term"] == termname].set_index("grade").reindex(research.GRADES)
    ax.errorbar(x + off, s["default_rate"], yerr=ci_err(s["default_rate"], s["ci_low"], s["ci_high"]),
                fmt="o", color=color, ecolor=color, ms=7, capsize=3, label=termname)
ax.set_xticks(x, research.GRADES)
ax.yaxis.set_major_formatter(PCT)
ax.set_xlabel("Grade"); ax.set_ylabel("Default rate (95% Wilson CI)")
ax.set_title("Default rate by term within grade, loans issued 2010-05 to 2013-09 (both terms issued)")
ax.legend(loc="upper left")
fig.tight_layout()
save(fig, "p5_07_term_within_grade")
tg.pivot(index="grade", columns="term", values=["default_rate", "mean_int_rate", "loans"])"""),
    md("""**Q7 (term).** Comparing only the months in which both terms were issued (2010-05 to 2013-09; 43,061 60-month and
131,685 36-month loans, all matured), 60-month loans defaulted at 25.21% against 12.55%: +12.66 points (95% CI
12.21-13.11), risk ratio 2.01. Part of this is grade mix, because 60-month loans are concentrated in grades C-G.
Within the 28 grade x issue-year strata, the Mantel-Haenszel common odds ratio is 1.54 (95% CI 1.49-1.59) and
the weighted rate difference 6.43 points. Within every grade the 60-month rate is higher at nearly the same average
interest rate (for example grade C: 22.1% vs 15.8%, mean rate 15.4% vs 15.2%). Longer terms were not priced for their
extra default risk. This is an association: borrowers who choose a longer term may differ in ways the data does not
record, so it does not show that the term itself causes default.

### Effect sizes side by side"""),
    code("""fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
e = R.copy()
e["label"] = e["test_id"] + " " + e["comparison"]
e = e.iloc[::-1].reset_index(drop=True)
has = e["effect"].notna()
axes[0].errorbar(e.loc[has, "effect"].abs(), e.index[has],
                 xerr=ci_err(e.loc[has, "effect"].abs(),
                             np.minimum(e.loc[has, "effect_ci_low"].abs(), e.loc[has, "effect_ci_high"].abs()),
                             np.maximum(e.loc[has, "effect_ci_low"].abs(), e.loc[has, "effect_ci_high"].abs())),
                 fmt="o", color=BLUE, ecolor=INK, capsize=2, ms=6)
for i in e.index[has]:
    axes[0].text(abs(e.loc[i, "effect"]) + 0.012, i, f"{e.loc[i, 'effect_name']}, {e.loc[i, 'magnitude']}",
                 va="center", fontsize=7, color=INK)
axes[0].axvline(0.2, color=MUTED, ls=":", lw=1)
axes[0].text(0.205, len(e) - 0.6, "d, h = 0.2 (small)", fontsize=7, color=INK)
axes[0].set_xlim(0, 0.5)
axes[0].set_yticks(e.index, e["label"], fontsize=7.5)
axes[0].set_xlabel("|Standardized effect size| (95% CI)")
axes[0].set_title("Standardized effect sizes (trend and CMH tests have none)")
gap = e["rate_gap"] * 100
lo = e["rate_gap_ci_low"].fillna(e["rate_gap"]) * 100
hi = e["rate_gap_ci_high"].fillna(e["rate_gap"]) * 100
colors = [BLUE if m else NEUTRAL for m in e["material"]]
axes[1].scatter(gap, e.index, color=colors, s=45, zorder=3, edgecolor="white")
axes[1].errorbar(gap, e.index, xerr=ci_err(gap, lo, hi), fmt="none", ecolor=INK, capsize=2, zorder=2)
for s in (-2, 2):
    axes[1].axvline(s, color=ORANGE, ls="--", lw=1.2)
axes[1].axvline(0, color=MUTED, lw=1)
axes[1].set_xlabel("Default-rate gap, percentage points (95% CI)")
axes[1].set_title("Business scale: blue = material (|gap| >= 2 pp), grey = below")
fig.tight_layout()
save(fig, "p5_08_effect_sizes")"""),
    md("""On Cohen's conventions every effect is small or negligible; the largest are the term difference (h = 0.33),
log income (d = -0.23), DTI (d = 0.21) and grade (V = 0.20). On the business scale most are large: a 6-8 point
default-rate gap between quartiles of DTI or income is about half of the 14.4% average default rate. Standardized effects are small because default is a rare, noisy binary event and the
borrower distributions overlap; they do not mean the factors are unimportant for pricing.

## 5. Multivariate analysis: logistic regression for inference

Three nested models on the training split, each with standard errors clustered by issue month (91 clusters):

* **A: borrower characteristics.** DTI, income (log2), revolving utilization, loan amount, FICO, credit history length,
  recent inquiries, employment length (median-imputed, with a missing indicator), 2-year delinquency and public record
  flags, term, purpose, home ownership, verification status and issue year (vintage).
* **B: A + LendingClub grade.**
* **C: A + interest rate.** Grade and interest rate are never in the same model: together their generalized VIF is
  15 (see below).

Continuous predictors are winsorized at the training 0.5/99.5% quantiles and scaled to business units. 245 loans
(0.06%) without revolving utilization are dropped. `addr_state` and `zip_code` are excluded (fair-lending proxies)."""),
    code("""inf = inference.run_inference(df)
display({k: v for k, v in inf.audit.items() if k != "clip_bounds"})
display(inf.comparison)
display(inference.key_odds_ratios(inf.odds_ratios))"""),
    code("""names = list(inference.MODEL_FORMULAS)
keys = [t for t in inference.PREDICTOR_UNITS if t != "int_rate_pp"]
o = inf.odds_ratios
fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), gridspec_kw={"width_ratios": [1, 1]})
for ax, terms, title in [
        (axes[0], keys, "Borrower and loan characteristics"),
        (axes[1], [t for t in o["term"].unique() if t.startswith("C(purpose")],
         "Loan purpose (vs debt consolidation)")]:
    for k, (name, color, marker) in enumerate(zip(names[:2], [BLUE, ORANGE], ["o", "D"])):
        s = o[(o["model"] == name)].set_index("term").reindex(terms)
        y = np.arange(len(terms)) + (k - 0.5) * 0.3
        ax.errorbar(s["odds_ratio"], y, xerr=ci_err(s["odds_ratio"], s["or_ci_low"], s["or_ci_high"]),
                    fmt=marker, color=color, ecolor=color, ms=5.5, capsize=2, label=name)
    labels = [inference.term_label(t).replace(" (vs debt_consolidation)", "").replace("purpose: ", "")
              for t in terms]
    ax.set_yticks(np.arange(len(terms)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(1, color=MUTED, lw=1)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(mtick.NullFormatter())
    ax.set_xticks([0.5, 0.7, 1, 1.5, 2, 3])
    ax.set_xlabel("Adjusted odds ratio of default (log scale, 95% CI, clustered SE)")
    ax.set_title(title)
axes[0].legend(loc="upper right", fontsize=8)
fig.tight_layout()
save(fig, "p5_09_odds_ratio_forest")"""),
    md("""**Adjusted associations (model A).** Holding the other characteristics fixed, the odds of default are higher by
17% per 10 points of DTI (OR 1.17, 95% CI 1.15-1.20), 26% per \\$10k of loan amount (1.26), 17% per recent inquiry (1.17)
and 125% for 60-month loans (2.25, 2.18-2.32). They are lower by 31% per doubling of income (0.69), 20% per 20 FICO
points (0.80) and 6% per 10 years of credit history (0.94). Small business loans have twice the odds of debt
consolidation loans (2.22); credit card refinancing has lower odds (0.80). Renters have higher odds than mortgage
holders (1.23). A missing employment length is associated with higher odds (1.37), a data-quality signal worth keeping.

In probability terms (average marginal effects, model A): +1.9 points per 10 points of DTI, -4.4 points per doubling
of income, +2.7 points per \\$10k of loan amount, -2.7 points per 20 FICO points and +9.5 points for a 60-month term.

**What does not survive adjustment.** Revolving utilization has OR 1.016 per 10 points in model A (AME +0.19 points)
and 0.999 (0.992-1.005) once grade is included: its large raw gradient (Q5) is mostly explained by FICO, income and
grade. The delinquency flag (0.996) and public record flag (0.971) are not associated with default after adjustment.
Employment length is not either (1.003 per year, p = 0.057).

**With and without LendingClub's grade and interest rate (B, C).** Adding grade raises McFadden's R² from 0.0555 to
0.0634 (likelihood-ratio chi-square = 2,489 on 6 df); adding the interest rate alone gives almost the same fit (0.0634,
LR = 2,475 on 1 df). Grade B-G odds ratios rise from 1.57 to 3.56 relative to A. The borrower effects shrink but mostly
remain: FICO moves furthest towards 1 (0.80 to 0.90 per 20 points), as expected because FICO is an input to the
grade, and inquiries (1.17 to 1.11) and the 60-month term (2.25 to 1.70) shrink. DTI (1.17 to 1.15), income (0.69 to
0.73) and loan amount (1.26 to 1.20) barely move. These characteristics carry information about default beyond the
price LendingClub set. The term odds ratio of 1.70 in model B, with grade held fixed, matches the CMH result (1.54)
and the finding that 60-month loans were under-priced relative to their risk.

### Multicollinearity"""),
    code("""display(inf.gvif_base)
display(inf.gvif_grade_and_rate)
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
for ax, (t, title) in zip(axes, [(inf.gvif_base, "Model A"),
                                 (inf.gvif_grade_and_rate, "Model A + grade + interest rate (not fitted)")]):
    t = t.sort_values("gvif_adj_squared")
    lab = [inference.term_label(x) if not x.startswith("C(") else x.split(",")[0][2:] for x in t["term"]]
    colors = [ORANGE if v > 5 else BLUE for v in t["gvif_adj_squared"]]
    ax.barh(lab, t["gvif_adj_squared"], color=colors, height=0.7)
    for y, (g, k) in enumerate(zip(t["gvif"], t["df"])):
        if k > 1:
            ax.text(t["gvif_adj_squared"].iloc[y] + 0.15, y, f"GVIF {g:.1f} over {k} df",
                    va="center", fontsize=7, color=INK)
    ax.axvline(5, color=MUTED, ls="--", lw=1)
    ax.text(5.1, 0, "5", fontsize=8, color=INK)
    ax.set_title(title)
    ax.set_xlabel("GVIF^(1/df) (equals VIF for one-column terms)")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "p5_10_vif")"""),
    md("""In model A every VIF is below 1.81 (loan amount 1.80, FICO 1.78, log income 1.71), so the adjusted odds ratios
are estimated without meaningful collinearity. Loan amount and installment (Spearman 0.98) are not both in the model.
Adding grade and interest rate together pushes the interest rate VIF to 14.7 and the grade GVIF to 15.3: they
measure the same thing, which is why models B and C include one each.

## 6. Summary of risk factors

| Factor | Univariate (training split) | Adjusted (model A; B in brackets) | Assessment |
|---|---|---|---|
| Grade (LendingClub) | 5.57% (A) to 36.93% (G); V = 0.195 | OR 1.57-3.56 vs A (model B) | Strongest single factor; encodes LendingClub's own risk model |
| Term (60 vs 36 months) | +12.66 pp same months; MH OR 1.54 within grade x year | OR 2.25 (1.70) | Material, under-priced at the same rate |
| Income | top vs bottom quartile -7.68 pp; d = -0.23 | OR 0.69 per doubling (0.73) | Material, robust to grade |
| DTI | top vs bottom quartile +6.56 pp; d = 0.21 | OR 1.17 per 10 pp (1.15) | Material, robust to grade |
| Loan amount | weak univariate (r = 0.020) | OR 1.26 per \\$10k (1.20) | Material once income is held fixed |
| FICO | r = -0.110 | OR 0.80 per 20 points (0.90) | Material, partly captured by grade |
| Recent inquiries | mean 0.94 vs 0.76 | OR 1.17 per inquiry (1.11) | Material |
| Purpose | small business 24.9% vs car 10.8%; V = 0.061 | small business OR 2.22 (1.80) | Few purposes matter; most loans in two similar categories |
| Revolving utilization | top vs bottom quartile +5.55 pp; d = 0.17 | OR 1.016 per 10 pp (0.999) | Explained by other factors |
| Delinquency (2 years) | +0.69 pp; h = 0.02 | OR 0.996 (0.987) | Not material |

## 7. Limitations

* **Selection bias.** Only accepted loans are observed. LendingClub declined applicants it judged too risky and
  capped DTI (training maximum 40%) and FICO (minimum 627). Associations describe the accepted population and
  are attenuated by this range restriction; they would not hold for all applicants. Rejected applications are not
  in the dataset, so reject inference is not possible.
* **Association, not causation.** No variable was assigned at random. Unmeasured differences (e.g. why a borrower
  chose a 60-month term) can explain any association. The regressions estimate adjusted associations only.
* **Population and period.** Training loans issued 2007-06 to 2014-12; 60-month loans only from 2010-05 to 2013-09.
  Results may not transfer to later vintages or other lenders. 2007-2009 vintages are small.
* **Dependence.** Loans in the same month are correlated; univariate p-values do not account for this (the
  regression does). With p-values this small, the conclusions do not depend on it.
* **Linearity.** The regression treats DTI, log income and FICO as linear in the log-odds; the decile plots show
  near-monotone gradients, but the income gradient flattens above \\$100k.
* **Materiality threshold.** The 2-point threshold is a business convention, not a statistical quantity.
* **Missing data.** Employment length is imputed with an indicator; complete-case analysis elsewhere drops 0.06%.

Predictive model development is Phase 6. The test split remains untouched for Phase 7."""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = config.PROJECT_ROOT / "notebooks" / "05_statistical_analysis.ipynb"
nbf.write(nb, out)
print(f"wrote {out}")
