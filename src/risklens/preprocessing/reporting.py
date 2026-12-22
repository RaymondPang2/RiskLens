"""Write the Phase 3 data quality report and feature dictionary from a BuildResult."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from risklens.features.engineering import ENGINEERED_FEATURES
from risklens.features.registry import CONVERSIONS, PERCENT_COLUMNS, column_decisions
from risklens.preprocessing.build import BuildResult
from risklens.preprocessing.target import (
    DEFAULT_STATUSES,
    NON_DEFAULT_STATUSES,
    POLICY_EXCLUDED_STATUSES,
    TARGET,
)

CONVERTED_DESCRIPTIONS = {
    "term_months": ("term", "Loan term in months (36 or 60), parsed from `term`."),
    "sub_grade_num": ("sub_grade", ("LendingClub sub-grade as an ordinal: 1 (A1) to 35 (G5). "
                      "Keeps grade order, which one-hot encoding would discard.")),
    "emp_length_years": ("emp_length", ("Employment length in years: 0 (< 1 year) to 10 "
                         "(10+ years). Missing stays missing (imputed, with an indicator).")),
    "fico_score": ("fico_range_low, fico_range_high", ("Midpoint of the FICO range at "
                   "origination; the two bounds are always 4 points apart, so one value "
                   "carries all the information.")),
}


def _pct(x: float) -> str:
    return f"{x:.2%}"


def _treatment(name: str, r: BuildResult) -> str:
    fs = r.feature_set
    miss = r.missing_table.set_index("feature")["missing_train"].get(name, 0.0)
    ind = " + missing indicator" if miss and miss > 0 else ""
    if name in fs.log_numeric:
        return f"log1p, winsorize 0.5/99.5%, median impute{ind}, standardize"
    if name in fs.numeric:
        return f"winsorize 0.5/99.5%, median impute{ind}, standardize"
    if name in fs.binary:
        return "0/1 passthrough"
    return "impute 'missing', one-hot (levels < 0.1% of train grouped)"


def feature_dictionary(r: BuildResult, data_dictionary: pd.DataFrame) -> pd.DataFrame:
    desc = data_dictionary.set_index("column")["description"].to_dict()
    eng = {f.name: f for f in ENGINEERED_FEATURES}
    miss = r.missing_table.set_index("feature")
    rows = []
    for name in r.feature_set.all:
        if name in eng:
            f = eng[name]
            origin, source, d = "engineered", ", ".join(f.inputs), f"{f.formula}. {f.rationale}"
            kind = f.kind
        elif name in CONVERTED_DESCRIPTIONS:
            source, d = CONVERTED_DESCRIPTIONS[name]
            origin, kind = "converted", "numeric"
        else:
            origin, source, d = "source", name, desc.get(name, "")
            kind = "categorical" if name in r.feature_set.categorical else "numeric"
            if name in PERCENT_COLUMNS:
                d += " Standardized from percent to a fraction (0-1)."
        rows.append({
            "feature": name, "origin": origin, "kind": kind, "source_columns": source,
            "treatment": _treatment(name, r),
            "missing_train": round(float(miss.loc[name, "missing_train"]), 6),
            "missing_validation": round(float(miss.loc[name, "missing_validation"]), 6),
            "missing_test": round(float(miss.loc[name, "missing_test"]), 6),
            "description": d.strip(),
        })
    return pd.DataFrame(rows)


def column_decision_table(r: BuildResult) -> pd.DataFrame:
    rows = []
    for col, d in column_decisions().items():
        if d.decision == "candidate":
            if col in r.dropped:
                status, reason = "excluded", f"Screened out: {r.dropped[col]}."
            else:
                status, reason = "model input", d.reason
        elif d.decision == "converted":
            status, reason = "model input (converted)", d.reason
        elif d.decision == "metadata":
            status, reason = "metadata only", d.reason
        else:
            status, reason = "excluded", d.reason
        rows.append({"column": col, "decision": status, "category": d.category,
                     "reason": reason})
    return pd.DataFrame(rows)


def _md_table(df: pd.DataFrame) -> list[str]:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v).replace("|", "/") for v in row) + " |")
    return lines


def write_feature_dictionary(r: BuildResult, fd: pd.DataFrame, decisions: pd.DataFrame,
                             path_md: Path, path_csv: Path) -> None:
    fd.to_csv(path_csv, index=False)
    counts = decisions["decision"].value_counts()
    eng_dropped = {k: v for k, v in r.dropped.items() if k in {f.name for f in ENGINEERED_FEATURES}}
    md = [
        "# RiskLens Feature Dictionary (Phase 3)",
        "",
        (f"Generated {datetime.now():%Y-%m-%d %H:%M} by `scripts/build_features.py`. "
        "Machine-readable copy: `docs/feature_dictionary.csv`. Decisions and rationale: "
        "[docs/preprocessing.md](preprocessing.md)."),
        "",
        (f"**{len(fd)} model input features** before encoding "
        f"({len(r.feature_set.numeric) + len(r.feature_set.log_numeric)} numeric, "
        f"{len(r.feature_set.binary)} binary, {len(r.feature_set.categorical)} categorical), "
        f"which the fitted preprocessor expands to {r.transformed_shapes['train'][1]} "
        "model-matrix columns (one-hot levels and missing-value indicators)."),
        "",
        ("Missing % is measured on each split **before** imputation. All rates and percentages "
        "are fractions (0.25 = 25%)."),
        "",
        "## Model input features",
        "",
    ]
    show = fd.copy()
    for c in ("missing_train", "missing_validation", "missing_test"):
        show[c] = show[c].map(_pct)
    md += _md_table(show[["feature", "origin", "kind", "source_columns", "treatment",
                          "missing_train", "missing_validation", "missing_test",
                          "description"]])
    md += [
        "",
        "## Decision for every source column",
        "",
        "All 151 columns of `raw.loans`: "
        + ", ".join(f"{v} {k}" for k, v in counts.items()) + ".",
        "",
    ]
    md += _md_table(decisions)
    if eng_dropped:
        md += ["", "## Engineered features dropped by screening", ""]
        md += [f"- `{k}`: {v}" for k, v in eng_dropped.items()]
    path_md.write_text("\n".join(md) + "\n", encoding="utf-8")


def write_quality_report(r: BuildResult, decisions: pd.DataFrame, path_md: Path,
                         path_json: Path) -> None:
    st = r.split_table
    pop_final = r.population_funnel[-1].rows_after
    final = r.cleaning_funnel[-1].rows_after
    md = [
        "# Data Quality Report: Preprocessing and Feature Engineering (Phase 3)",
        "",
        (f"Generated {datetime.now():%Y-%m-%d %H:%M} by `scripts/build_features.py` from "
        f"`raw.loans` in PostgreSQL. Run time {r.timings['total']:.0f} s."),
        "",
        "## Summary",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Loans read from `raw.loans` | {r.raw_rows:,} |",
        f"| Data snapshot month (latest `last_pymnt_d`) | {r.snapshot:%Y-%m} |",
        f"| Maturity buffer | {r.buffer_months} months after contractual maturity |",
        f"| Modelling population after target rules | {pop_final:,} |",
        f"| Final modelling dataset after record cleaning | {final:,} |",
        f"| Overall default rate | {_pct(sum(st.defaults) / final)} |",
        f"| Model input features (before encoding) | {len(r.feature_set.all)} |",
        f"| Model matrix columns after preprocessing | {r.transformed_shapes['train'][1]} |",
        (f"| Source columns excluded from modelling | "
        f"{int((decisions.decision == 'excluded').sum())} of {len(decisions)} |"),
        "",
        "## 1. Target definition and record funnel",
        "",
        ("`default = 1` for Charged Off or Default, `0` for Fully Paid. Unresolved statuses "
        "are excluded; see [docs/preprocessing.md](../docs/preprocessing.md)."),
        "",
        "Loan status in the full table:",
        "",
        "| loan_status | Loans | Treatment |",
        "|---|---|---|",
    ]
    for s, n in sorted(r.status_counts.items(), key=lambda kv: -kv[1]):
        t = ("target = 1" if s in DEFAULT_STATUSES else "target = 0" if s in
             NON_DEFAULT_STATUSES else "excluded (credit policy)" if s in
             POLICY_EXCLUDED_STATUSES else "excluded if unresolved after maturity; "
             "otherwise in an immature cohort")
        md.append(f"| {s} | {n:,} | {t} |")
    md += ["", "Record counts before and after each step:", "",
           "| Step | Before | After | Removed | Detail |", "|---|---|---|---|---|"]
    for f in r.population_funnel + r.cleaning_funnel:
        md.append(f"| {f.step} | {f.rows_before:,} | {f.rows_after:,} | {f.removed:,} | "
                  f"{f.detail} |")
    md += ["", "Default rate by origination year and term (final dataset):", "",
           "| Year | Term | Loans | Default rate |", "|---|---|---|---|"]
    for _, v in r.vintage_table.iterrows():
        md.append(f"| {int(v.year)} | {int(v.term_months)} | {int(v.loans):,} | "
                  f"{_pct(v.default_rate)} |")
    md += [
        "",
        "## 2. Value-level cleaning",
        "",
        ("Applied row by row by `standardize()` (also used at scoring time). Invalid values "
        "become missing and are imputed later; records are not dropped for them. Counts are "
        "over the modelling population."),
        "",
        "| Rule | Values changed |",
        "|---|---|",
    ]
    for k, v in sorted(r.value_corrections.items()):
        md.append(f"| {k} | {v:,} |")
    md += [
        "",
        ("Standardization also applied: month dates to timestamps; percentages "
        f"({', '.join(PERCENT_COLUMNS)}) to fractions; `term` to months; `sub_grade` to "
        "ordinal 1-35; `emp_length` to years; FICO range to midpoint; text trimmed, "
        "categories normalized (e.g. home_ownership NONE/ANY to OTHER)."),
        "",
        (f"`funded_amnt` equals `loan_amnt` for {_pct(r.funded_equals_loan_share)} of the final "
        "dataset, so it is excluded as redundant."),
        "",
        "## 3. Missing data",
        "",
        ("Share missing per candidate feature, before imputation. Features over 50% missing in "
        "the training split are dropped; their information is kept by engineered flags where "
        "missingness has meaning (for example no delinquency on file)."),
        "",
        "| Feature | Train | Validation | Test | Status |",
        "|---|---|---|---|---|",
    ]
    mt = r.missing_table.sort_values("missing_train", ascending=False)
    for _, v in mt.iterrows():
        if v.missing_train == 0 and v.missing_validation == 0 and v.missing_test == 0:
            continue
        status = "dropped" if v.feature in r.dropped else "kept"
        md.append(f"| {v.feature} | {_pct(v.missing_train)} | {_pct(v.missing_validation)} | "
                  f"{_pct(v.missing_test)} | {status} |")
    n_complete = int(((mt.missing_train == 0) & (mt.missing_validation == 0)
                      & (mt.missing_test == 0)).sum())
    md += ["", f"{n_complete} other candidate features have no missing values in any split.",
           "",
           ("Bureau aggregates (e.g. `tot_cur_bal`, `bc_util`, `mort_acc`) were not collected "
           "before 2012, so their missingness is concentrated in the earliest training "
           "vintages; median imputation with a missing indicator keeps those loans usable."),
           "",
           "## 4. Feature screening (training split only)",
           "",
           (f"{len(r.candidates)} candidate features (origination-time source columns, converted "
           f"columns and engineered features); {len(r.feature_set.all)} kept, "
           f"{len(r.dropped)} dropped:"), "", "| Feature | Reason |", "|---|---|"]
    for k, v in r.dropped.items():
        md.append(f"| {k} | {v} |")
    md += [
        "",
        "## 5. Outliers",
        "",
        ("Plausible extreme values (high incomes, balances, utilization above 100%) are not "
        "deleted. Inside the pipeline each numeric feature is clipped to its 0.5th and 99.5th "
        "percentiles **learned from the training split**; heavy-tailed amounts are "
        "log1p-transformed first (thresholds shown back on the original scale)."),
        "",
        "| Feature | Transform | Train min | Clip low | Clip high | Train max | Train share clipped |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, v in r.outlier_table.iterrows():
        md.append(f"| {v.feature} | {v.transform} | {v.train_min:,.4g} | {v.clip_low:,.4g} | "
                  f"{v.clip_high:,.4g} | {v.train_max:,.4g} | {_pct(v.share_clipped)} |")
    md += [
        "",
        "## 6. Chronological splits",
        "",
        (f"Train: issued up to {r.split_spec.train_end}; validation: up to "
        f"{r.split_spec.validation_end}; test: after. Every loan in every split was observed "
        f"for at least its full term plus {r.buffer_months} months."),
        "",
        ("| Split | Loans | Share | Issue months | Defaults | Default rate | 60-month share | "
        "Min months observed | Min months after maturity |"),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, v in st.iterrows():
        md.append(f"| {v.split} | {v.loans:,} | {_pct(v.share)} | {v.first_issue} to "
                  f"{v.last_issue} | {v.defaults:,} | {_pct(v.default_rate)} | "
                  f"{_pct(v.share_60_month)} | {v.min_months_observed} | "
                  f"{v.min_months_after_maturity} |")
    md += [
        "",
        "## 7. Pipeline verification",
        "",
        "| Check | Result |",
        "|---|---|",
    ]
    for name, shape in r.transformed_shapes.items():
        md.append(f"| {name}: transformed shape / missing values after transform | "
                  f"{shape[0]:,} x {shape[1]} / {r.transformed_nan[name]} |")
    md += [
        (f"| Raw-input scoring pipeline vs. build path, max abs difference "
        f"(sample of training loans) | {r.scoring_check_max_abs_diff:.3g} |"),
        "| Preprocessor fitted on | training split only |",
        "",
    ]
    path_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    payload = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "snapshot": f"{r.snapshot:%Y-%m-%d}",
        "maturity_buffer_months": r.buffer_months,
        "split_spec": {"train_end": r.split_spec.train_end,
                       "validation_end": r.split_spec.validation_end},
        "raw_rows": r.raw_rows,
        "status_counts": r.status_counts,
        "funnel": [{"step": f.step, "before": f.rows_before, "after": f.rows_after,
                    "removed": f.removed, "detail": f.detail}
                   for f in r.population_funnel + r.cleaning_funnel],
        "value_corrections": r.value_corrections,
        "splits": st.to_dict(orient="records"),
        "vintages": r.vintage_table.to_dict(orient="records"),
        "feature_set": {k: getattr(r.feature_set, k) for k in
                        ("numeric", "log_numeric", "binary", "categorical")},
        "n_features": len(r.feature_set.all),
        "dropped_by_screening": r.dropped,
        "excluded_source_columns": decisions.loc[decisions.decision == "excluded",
                                                 "column"].tolist(),
        "missing": r.missing_table.to_dict(orient="records"),
        "outliers": r.outlier_table.to_dict(orient="records"),
        "transformed_shapes": {k: list(v) for k, v in r.transformed_shapes.items()},
        "transformed_nan": r.transformed_nan,
        "scoring_check_max_abs_diff": r.scoring_check_max_abs_diff,
        "funded_equals_loan_share": r.funded_equals_loan_share,
        "timings_seconds": r.timings,
        "target": TARGET,
        "conversions": CONVERSIONS,
    }
    path_json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
