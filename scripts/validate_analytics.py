"""Validate the SQL analytics layer against independent Python calculations.

    python scripts/validate_analytics.py    # needs the analytics layer (scripts/run_analytics.py)

Writes reports/analytics_validation.md and reports/profiling/analytics_validation.json.
Exits with status 1 if any check fails.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd

from risklens import config
from risklens.analytics import bands
from risklens.analytics.sql import list_queries, run_query, run_sql
from risklens.analytics.validation import (
    COMPARISONS,
    compare,
    derive,
    phase3_population_ids,
    python_results,
    read_raw,
)

REPORT = config.PROJECT_ROOT / "reports" / "analytics_validation.md"
JSON_OUT = config.PROJECT_ROOT / "reports" / "profiling" / "analytics_validation.json"


def structural_checks(engine, lb: pd.DataFrame, raw: pd.DataFrame, snapshot) -> list[dict]:
    """Population identity, reference-table coverage, band definitions, view consistency."""
    out = []

    def add(name, passed, detail):
        out.append({"check": name, "passed": bool(passed), "detail": detail})

    sql_ids = set(run_sql(engine, "SELECT id FROM loan_base WHERE is_eligible")["id"]
                  .astype("int64"))
    py_ids = set(lb.loc[lb["is_eligible"], "id"])
    p3_ids = phase3_population_ids(raw, snapshot)
    add("Eligible loan ids: SQL = Python rebuild", sql_ids == py_ids,
        f"SQL {len(sql_ids):,}, Python {len(py_ids):,}, symmetric difference "
        f"{len(sql_ids ^ py_ids)}")
    add("Eligible loan ids: SQL = Phase 3 select_population + clean_records", sql_ids == p3_ids,
        f"Phase 3 functions {len(p3_ids):,}, symmetric difference {len(sql_ids ^ p3_ids)}")

    q = json.loads((config.PROJECT_ROOT / "reports/profiling/data_quality.json").read_text())
    p3_loans = sum(s["loans"] for s in q["splits"])
    p3_defaults = sum(s["defaults"] for s in q["splits"])
    kpi = run_query(engine, "01_portfolio_kpis").iloc[0]
    add("Eligible loans and defaults equal the Phase 3 modelling dataset",
        int(kpi["eligible_loans"]) == p3_loans and int(kpi["eligible_defaults"]) == p3_defaults,
        f"SQL {int(kpi['eligible_loans']):,} loans / {int(kpi['eligible_defaults']):,} defaults; "
        f"Phase 3 report {p3_loans:,} / {p3_defaults:,}")
    add("Total loans equal raw.loans row count", int(kpi["total_loans"]) == len(raw),
        f"{int(kpi['total_loans']):,} vs {len(raw):,}")

    unknown = run_sql(engine, "SELECT count(*) AS n FROM loan_base WHERE outcome = 'unknown'")
    add("Every loan_status maps to an outcome", int(unknown["n"].iloc[0]) == 0,
        f"{int(unknown['n'].iloc[0])} unmapped")
    unresolved_flag = run_sql(engine, "SELECT count(*) AS n FROM loan_base "
                                      "WHERE outcome = 'unresolved' AND default_flag IS NOT NULL")
    add("No unresolved loan carries a default flag (never counted as non-default)",
        int(unresolved_flag["n"].iloc[0]) == 0, f"{int(unresolved_flag['n'].iloc[0])} found")

    orphans = run_sql(engine, """
        SELECT (SELECT count(*) FROM loan_base lb
                WHERE NOT EXISTS (SELECT 1 FROM dim_state s WHERE s.state_code = lb.addr_state))
                   AS state_orphans,
               (SELECT count(*) FROM loan_base lb
                WHERE NOT EXISTS (SELECT 1 FROM dim_purpose p WHERE p.purpose = lb.purpose))
                   AS purpose_orphans""").iloc[0]
    add("Every loan joins to dim_state and dim_purpose",
        int(orphans["state_orphans"]) == 0 and int(orphans["purpose_orphans"]) == 0,
        f"state orphans {int(orphans['state_orphans'])}, "
        f"purpose orphans {int(orphans['purpose_orphans'])}")

    dim = run_sql(engine, "SELECT band_type, band_order, band_label, lower_bound, upper_bound "
                          "FROM dim_band ORDER BY band_type, band_order")
    py_bands = pd.DataFrame([
        {"band_type": t, "band_order": b.order, "band_label": b.label,
         "lower_bound": float(b.lower), "upper_bound": None if b.upper is None else float(b.upper)}
        for t, bs in bands.BAND_TYPES.items() for b in bs
    ]).sort_values(["band_type", "band_order"]).reset_index(drop=True)
    dim["upper_bound"] = dim["upper_bound"].astype(object).where(dim["upper_bound"].notna(), None)
    same = dim.astype(str).equals(py_bands.astype(str))
    add("dim_band matches risklens.analytics.bands", same, f"{len(dim)} SQL rows, "
        f"{len(py_bands)} Python rows")

    view = run_sql(engine, "SELECT * FROM vw_portfolio_kpis").iloc[0]
    shared = [c for c in view.index if c in kpi.index]
    diffs = [c for c in shared if not (pd.isna(view[c]) and pd.isna(kpi[c])) and str(view[c])
             != str(kpi[c]) and abs(float(view[c]) - float(kpi[c])) > 1e-9]
    add("vw_portfolio_kpis agrees with query 01", not diffs,
        f"{len(shared)} shared columns; differing: {diffs or 'none'}")

    seg = run_sql(engine, "SELECT dimension, sum(eligible_loans) AS n, sum(defaults) AS d "
                          "FROM vw_segment_default_rates GROUP BY dimension")
    ok = (seg["n"] == int(kpi["eligible_loans"])).all() and (
        seg["d"] == int(kpi["eligible_defaults"])).all()
    add("vw_segment_default_rates: every dimension sums to the eligible totals", ok,
        f"{len(seg)} dimensions")
    expo = run_sql(engine, "SELECT dimension, sum(loans) AS n, sum(share_of_originated_amount) "
                           "AS s FROM vw_segment_exposure GROUP BY dimension")
    ok = (expo["n"] == int(kpi["total_loans"])).all() and ((expo["s"] - 1).abs() < 1e-9).all()
    add("vw_segment_exposure: every dimension covers all loans and shares sum to 1", ok,
        f"{len(expo)} dimensions")
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("validate_analytics")
    engine = config.get_engine()
    t0 = time.perf_counter()

    log.info("running SQL queries alongside the independent Python calculation")
    names = [name for name in list_queries() if name in COMPARISONS]
    with ThreadPoolExecutor(max_workers=4) as pool:  # read-only and independent of pandas
        futures = {n: pool.submit(run_query, engine, n) for n in names}
        raw, snapshot = read_raw(engine, config.RAW_SCHEMA)
        lb = derive(raw, snapshot)
        py = python_results(lb)
        sql = {n: f.result() for n, f in futures.items()}

    checks = []
    for name in COMPARISONS:
        checks.extend(compare(name, sql[name], py[name]))
    structural = structural_checks(engine, lb, raw, snapshot)

    n_fail = sum(not c.passed for c in checks) + sum(not s["passed"] for s in structural)
    elapsed = time.perf_counter() - t0
    result = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "snapshot": str(snapshot.date()),
        "tolerance": {"rtol": 1e-9, "atol": 1e-9},
        "value_checks": [c.__dict__ for c in checks],
        "structural_checks": structural,
        "failed": n_fail,
        "seconds": round(elapsed, 1),
    }
    JSON_OUT.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

    by_query = pd.DataFrame([c.__dict__ for c in checks]).groupby("query").agg(
        columns=("column", "size"), rows=("rows_compared", "max"),
        max_abs_diff=("max_abs_diff", "max"), passed=("passed", "all"))
    lines = [
        "# Analytics Validation (Phase 4)",
        "",
        (f"Generated {result['generated']} by `scripts/validate_analytics.py` in {elapsed:.0f} s. "
        f"Data snapshot: {result['snapshot']}."),
        "",
        ("Every SQL analytical query is recomputed independently in pandas. The Python side reads "
        "the raw columns from `raw.loans`, rebuilds each loan's population flags with the Phase 3 "
        "Python functions (`risklens.preprocessing.target`, `cleaning.implied_installment`), "
        "assigns bands with `risklens.analytics.bands`, and computes the metrics with "
        "`risklens.analytics.metrics`. No SQL from `sql/analytics/` is used on the Python side."),
        "",
        (f"**Result: {len(checks) + len(structural) - n_fail} of {len(checks) + len(structural)} "
        f"checks passed.** Tolerance for values: relative 1e-9 and absolute 1e-9; counts must "
        "match exactly; every key (segment, month, vintage) must appear on both sides."),
        "",
        "## Population and structure",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    lines += [f"| {s['check']} | {'pass' if s['passed'] else '**FAIL**'} | {s['detail']} |"
              for s in structural]
    lines += ["", "## SQL query results vs Python", "",
              "| Query | Columns compared | Rows | Max abs difference | Result |",
              "|---|---|---|---|---|"]
    lines += [f"| `{q}` | {r.columns} | {r.rows} | {r.max_abs_diff:.2e} | "
              f"{'pass' if r.passed else '**FAIL**'} |" for q, r in by_query.iterrows()]
    failed = [c for c in checks if not c.passed]
    if failed:
        lines += ["", "## Failures", ""] + [
            f"* `{c.query}.{c.column}`: max abs diff {c.max_abs_diff:.3g} {c.note}" for c in failed]
    lines += ["", ("Query 16 (`16_exposure_by_segment`) is covered by the "
              "`vw_segment_exposure` structural check and by query 17/18 (state, grade, "
              "purpose and term concentration)."), ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    log.info("%d checks, %d failed; report: %s", len(checks) + len(structural), n_fail, REPORT)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
