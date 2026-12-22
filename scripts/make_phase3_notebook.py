"""Generate notebooks/03_preprocessing_feature_engineering.ipynb.

The notebook reads the outputs of ``scripts/build_features.py``; execute it with
    jupyter nbconvert --to notebook --execute --inplace notebooks/03_preprocessing_feature_engineering.ipynb
"""

from __future__ import annotations

import nbformat as nbf

from risklens import config

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Phase 3: Preprocessing and Feature Engineering

This notebook explains, and checks against the real outputs, the decisions taken in Phase 3:

1. **Target definition** and the modelling population (maturity and selection bias)
2. **Data cleaning**: record counts, invalid values, outliers
3. **Leakage prevention**: which columns may be used
4. **Engineered features** and why they should carry credit-risk signal
5. **Preprocessing pipeline** fitted on training data only
6. **Chronological splits**

All numbers come from `scripts/build_features.py` outputs (`data/processed/*.parquet`,
`reports/profiling/data_quality.json`, `models/`). Exploratory charts of feature behaviour use
the **training split only**: the test split stays untouched until final evaluation."""),
    code("""import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from risklens import config
from risklens.features.engineering import ENGINEERED_FEATURES
from risklens.features.registry import column_decisions
from risklens.preprocessing.pipeline import FeatureSet

pd.set_option("display.max_colwidth", 120)
BLUE, ORANGE = "#257de0", "#f47230"   # categorical slots 1-2 (validated default palette)
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "figure.dpi": 110, "font.size": 9})

q = json.loads((config.PROJECT_ROOT / "reports/profiling/data_quality.json").read_text())
splits = {s: pd.read_parquet(config.PROCESSED_DATA_DIR / f"{s}.parquet")
          for s in ("train", "validation", "test")}
train = splits["train"]
print({k: v.shape for k, v in splits.items()})"""),
    md("""## 1. Target definition

| `loan_status` | Target |
|---|---|
| Fully Paid | 0 |
| Charged Off, Default (121+ days past due) | 1 |
| Current, In Grace Period, Late (16-30), Late (31-120) | excluded: outcome not yet known |
| Does not meet the credit policy (either outcome) | excluded: issued under a retired policy |

**Why a maturity filter.** `loan_status` is a snapshot. If we kept every resolved loan, recent
cohorts would contain only loans that resolved *early*: prepayments and fast defaults. The
default rate of those cohorts would be distorted, and in the most recent ones defaults would be
undercounted because loans that will default still show `Current`. We keep only cohorts whose
full term **plus 6 months** (LendingClub charges off at about 150 days past due) had elapsed at
the snapshot. Every included loan then had its whole life to resolve."""),
    code("""print("snapshot:", q["snapshot"], "| buffer months:", q["maturity_buffer_months"])
funnel = pd.DataFrame(q["funnel"])
funnel"""),
    md("""The table below checks that the maturity filter works: once a cohort passes the cutoff,
almost no loans are unresolved. The query runs against PostgreSQL and is skipped if the database
is unavailable."""),
    code("""from sqlalchemy import text
try:
    eng = config.get_engine()
    unresolved = pd.read_sql(text('''
        SELECT date_trunc('month', issue_d)::date AS issue_month, trim(term) AS term,
               avg((loan_status IN ('Current','In Grace Period','Late (16-30 days)',
                                    'Late (31-120 days)'))::int) AS share_unresolved
        FROM raw.loans WHERE issue_d >= '2012-01-01'
        GROUP BY 1, 2 ORDER BY 1'''), eng)
except Exception as exc:  # database not reachable
    unresolved = None
    print("skipped:", exc)

if unresolved is not None:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    cut = {"36 months": "2015-09-01", "60 months": "2013-09-01"}
    label_at = {"36 months": "2017-01-01", "60 months": "2015-06-01"}
    label_offset = {"36 months": (8, -6), "60 months": (-8, 8)}
    for term, color in (("36 months", BLUE), ("60 months", ORANGE)):
        d = unresolved[unresolved.term == term]
        ax.plot(pd.to_datetime(d.issue_month), d.share_unresolved, color=color, lw=2)
        ax.axvline(pd.Timestamp(cut[term]), color=color, lw=1, ls="--")
        at = d[pd.to_datetime(d.issue_month) == pd.Timestamp(label_at[term])].iloc[0]
        ax.annotate(f"{term}", (pd.to_datetime(at.issue_month), at.share_unresolved),
                    xytext=label_offset[term], textcoords="offset points", color=INK,
                    ha="right" if term == "60 months" else "left", va="center")
    ax.set_ylabel("Share of loans unresolved at snapshot")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Unresolved loans by issue month; dashed lines = last included cohort",
                 loc="left", color=INK)
    plt.tight_layout(); plt.show()"""),
    md("""Default rate by vintage in the final dataset. 60-month loans default about twice as
often as 36-month loans, and the latest 60-month cohort is 2013-09: **validation and test are
36-month loans only**. That is a known limitation (Section 6)."""),
    code("""v = pd.DataFrame(q["vintages"])
fig, ax = plt.subplots(figsize=(8, 3.2))
for term, color in ((36, BLUE), (60, ORANGE)):
    d = v[v.term_months == term]
    ax.plot(d.year, d.default_rate, color=color, lw=2, marker="o", ms=4)
    ax.annotate(f"{term}-month", (d.year.iloc[-1], d.default_rate.iloc[-1]), xytext=(6, 0),
                textcoords="offset points", color=INK, va="center")
ax.yaxis.set_major_locator(plt.MultipleLocator(0.05))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
ax.set_ylim(0, None)
ax.set_ylabel("Default rate"); ax.set_xlabel("Issue year")
ax.set_title("Default rate by issue year and term (final dataset)", loc="left", color=INK)
plt.tight_layout(); plt.show()
v.pivot(index="year", columns="term_months", values="loans")"""),
    md("""## 2. Data cleaning

Two kinds of cleaning, kept separate:

* **Invalid values**, such as income <= 0, DTI outside 0-100% or a credit line opened after the
  loan, become missing and are imputed later. `standardize()` is row-wise and learns nothing, so
  the scoring app can apply it unchanged.
* **Invalid records** are dropped: duplicate ids, missing critical loan fields, impossible terms,
  or an installment inconsistent with the amortization formula.

Units are standardized: every percentage becomes a fraction, `term` becomes months, `sub_grade`
an ordinal (1-35), `emp_length` years, and the FICO range its midpoint."""),
    code("""pd.Series(q["value_corrections"], name="values changed").to_frame()"""),
    md("""**Outliers.** Extreme but plausible values (incomes in the millions, revolving utilization
above 100% after a limit cut) are kept. The pipeline clips each numeric feature to its
0.5th-99.5th percentiles **learned on the training split**. Heavy-tailed amounts are log-transformed
first. The features with the largest clipped share:"""),
    code("""out = pd.DataFrame(q["outliers"]).sort_values("share_clipped", ascending=False)
out.head(12).round(4)"""),
    md("""## 3. Target leakage prevention

A feature is usable only if it is known when the application is decided. All 151 source columns
have a recorded decision (`src/risklens/features/registry.py`, tested against the Phase 2 data
dictionary). The 38 post-origination columns (payments, recoveries, balances, last payment dates,
later FICO pulls, hardship and settlement data) are **never read from PostgreSQL**: the
extraction query does not select them."""),
    code("""dec = pd.DataFrame([vars(d) for d in column_decisions().values()])
dropped = q["dropped_by_screening"]
dec.loc[dec.column.isin(dropped), ["decision", "category"]] = ["excluded", "screened_out"]
dec.groupby(["decision", "category"]).size().rename("columns").to_frame()"""),
    code("""dec[dec.category == "post_origination"].column.tolist()"""),
    md("""## 4. Engineered features

Each feature is a deterministic row-wise formula, so building them before the split cannot leak
across splits. The charts show the training-split default rate across each feature's deciles.
A monotone gradient suggests the feature ranks risk; whether it adds information beyond grade is
tested in Phases 5-6."""),
    code("""pd.DataFrame([{"feature": f.name, "kind": f.kind, "formula": f.formula,
               "rationale": f.rationale} for f in ENGINEERED_FEATURES])"""),
    code("""def decile_rates(df, col, q=10):
    b = pd.qcut(df[col], q=q, duplicates="drop")
    return df.groupby(b, observed=True)["default"].agg(["mean", "size"])

cols = ["loan_to_income", "installment_to_income", "dti_incl_loan", "credit_history_months",
        "revol_bal_to_income", "open_to_total_acc_ratio"]
base = train["default"].mean()
fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), sharey=True)
for ax, col in zip(axes.flat, cols):
    r = decile_rates(train, col)
    ax.bar(range(len(r)), r["mean"], color=BLUE, width=0.8)
    ax.axhline(base, color=MUTED, lw=1, ls="--")
    ax.set_title(col, loc="left", color=INK)
    ax.set_xticks([0, len(r) - 1], ["lowest", "highest"])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
for ax in axes[:, 0]:
    ax.set_ylabel("Default rate (train)")
fig.suptitle(f"Default rate by decile, training split (dashed = train average {base:.1%})",
             x=0.01, ha="left", color=INK)
plt.tight_layout(); plt.show()"""),
    code("""flags = [f.name for f in ENGINEERED_FEATURES if f.kind == "binary"] + ["dti_band"]
rows = []
for f in flags:
    g = train.groupby(f)["default"].agg(["mean", "size"])
    for level, r in g.iterrows():
        rows.append({"feature": f, "level": level, "loans": int(r["size"]),
                     "share": r["size"] / len(train), "default_rate": r["mean"]})
pd.DataFrame(rows).style.format({"share": "{:.1%}", "default_rate": "{:.2%}",
                                 "loans": "{:,}"}).hide(axis="index")"""),
    md("""## 5. Missing data

Missingness here is structural, not random. The `mths_since_*` columns are empty when the event
never happened; these are dropped when more than 50% missing, and their information is kept by
flags such as `ever_delinquent_flag`. Bureau aggregates were not collected before 2012. Kept
features are median-imputed (training medians) with a missing-value indicator."""),
    code("""m = pd.DataFrame(q["missing"]).set_index("feature")
m["status"] = np.where(m.index.isin(dropped), "dropped", "kept")
m[(m.drop(columns="status") > 0).any(axis=1)].sort_values("missing_train",
                                                          ascending=False).style.format(
    {c: "{:.1%}" for c in ["missing_train", "missing_validation", "missing_test"]})"""),
    md("""## 6. Preprocessing pipeline and chronological splits

`models/preprocessor.joblib` is a `ColumnTransformer` fitted on the training split only:

| Group | Steps |
|---|---|
| numeric | winsorize (train 0.5/99.5%) -> median impute + missing indicator -> standardize |
| heavy-tailed amounts | log1p -> winsorize -> median impute + indicator -> standardize |
| binary flags | passthrough |
| categorical | impute `missing` -> one-hot (levels < 0.1% of train, and unseen levels, grouped as infrequent) |

`models/scoring_pipeline.joblib` adds the stateless `OriginationFeatureBuilder` in front, so raw
application fields can be scored with the same transformations."""),
    code("""pre = joblib.load(config.MODEL_DIR / "preprocessor.joblib")
fs = FeatureSet.from_json(config.MODEL_DIR / "feature_set.json")
X_val = pre.transform(splits["validation"][fs.all])
print(f"{len(fs.all)} input features -> {X_val.shape[1]} model-matrix columns; "
      f"missing after transform: {int(X_val.isna().sum().sum())}")
pd.Series([c.split("__")[0] for c in X_val.columns]).value_counts().rename("columns").to_frame()"""),
    code("""st = pd.DataFrame(q["splits"])
st.style.format({"share": "{:.1%}", "default_rate": "{:.2%}", "share_60_month": "{:.1%}",
                 "loans": "{:,}", "defaults": "{:,}"}).hide(axis="index")"""),
    code("""fig, ax = plt.subplots(figsize=(6, 2.6))
ax.barh(st.split[::-1], st.default_rate[::-1], color=BLUE, height=0.6)
for y, (rate, n) in enumerate(zip(st.default_rate[::-1], st.loans[::-1])):
    ax.text(rate, y, f"  {rate:.1%}  ({n:,} loans)", va="center", color=INK)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
ax.set_xlim(0, st.default_rate.max() * 1.6)
ax.set_title("Default rate by split", loc="left", color=INK)
plt.tight_layout(); plt.show()"""),
    md("""## Limitations carried into Phase 6

* **Term coverage.** Validation and test contain only 36-month loans, because no 60-month cohort
  after 2013-09 has matured. Out-of-time results will describe 36-month performance; 60-month
  behaviour is learned only from training data.
* **Vintage drift.** The 36-month default rate rises from 12.3% (2013) to 14.9% (2015). Splits are
  chronological on purpose, so validation and test show this drift as real deployment would.
* **Survivorship of the platform.** LendingClub approved these loans; the model learns default
  among *approved* applicants (no reject inference).
* **Grade and interest rate** encode LendingClub's own risk model. They are legitimate
  origination-time inputs; Phase 6 should compare models with and without them."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
path = config.PROJECT_ROOT / "notebooks" / "03_preprocessing_feature_engineering.ipynb"
nbf.write(nb, path)
print("wrote", path)
