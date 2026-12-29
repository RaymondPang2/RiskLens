"""Validate the SQL analytics layer against independent pandas calculations.

The Python side does not use any SQL logic from ``sql/analytics/``. It reads
the raw columns from PostgreSQL and rebuilds each loan's population flags with
the Phase 3 Python code (``risklens.preprocessing.target`` and
``cleaning.implied_installment``), assigns bands with
:mod:`risklens.analytics.bands`, and computes every metric with
:mod:`risklens.analytics.metrics`. The results are compared with the SQL query
outputs value by value.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from risklens.analytics import bands, metrics
from risklens.db import quote_ident
from risklens.preprocessing.cleaning import (
    INSTALLMENT_TOLERANCE,
    clean_records,
    implied_installment,
)
from risklens.preprocessing.target import (
    DEFAULT_STATUSES,
    NON_DEFAULT_STATUSES,
    POLICY_EXCLUDED_STATUSES,
    UNRESOLVED_STATUSES,
    is_matured,
    parse_term,
    select_population,
)

RAW_COLUMNS = ("id", "issue_d", "term", "grade", "sub_grade", "purpose", "addr_state",
               "home_ownership", "verification_status", "loan_amnt", "funded_amnt", "int_rate",
               "installment", "annual_inc", "dti", "loan_status", "out_prncp")
NUMERIC = {"loan_amnt", "funded_amnt", "int_rate", "installment", "annual_inc", "dti",
           "out_prncp"}


def read_raw(engine: Engine, schema: str, extra_numeric: tuple[str, ...] = ()
             ) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Raw columns needed for the metrics (NUMERIC read as float64), and the snapshot.

    Streams the table with COPY, which takes about half the time of a chunked read.
    ``extra_numeric`` adds further numeric columns.
    """
    numeric = NUMERIC | set(extra_numeric)
    cols = ", ".join(f"{quote_ident(engine, c)}::double precision AS {c}" if c in numeric
                     else quote_ident(engine, c) for c in (*RAW_COLUMNS, *extra_numeric))
    table = f"{quote_ident(engine, schema)}.loans"
    with engine.connect() as conn, tempfile.TemporaryFile() as buffer:
        snapshot = pd.Timestamp(conn.execute(text(f"SELECT max(last_pymnt_d) FROM {table}"))
                                .scalar_one())
        conn.connection.dbapi_connection.cursor().copy_expert(
            f"COPY (SELECT {cols} FROM {table}) TO STDOUT WITH (FORMAT csv, HEADER)", buffer)
        buffer.seek(0)
        df = pd.read_csv(buffer, dtype=dict.fromkeys(numeric, "float64"), parse_dates=["issue_d"],
                         keep_default_na=False, na_values=[""],
                         encoding="utf-8")
    return df, snapshot


def derive(df: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    """Loan-level analytical frame built with the Phase 3 Python rules."""
    out = pd.DataFrame({
        "id": df["id"].astype("int64"),
        "issue_month": df["issue_d"],
        "issue_year": df["issue_d"].dt.year,
        "term_months": parse_term(df["term"]).astype("int64"),
        "grade": df["grade"],
        "sub_grade": df["sub_grade"],
        "purpose": df["purpose"],
        "addr_state": df["addr_state"],
        "home_ownership": df["home_ownership"].replace({"ANY": "OTHER", "NONE": "OTHER"}),
        "verification_status": df["verification_status"],
        "loan_amnt": df["loan_amnt"],
        "int_rate_pct": df["int_rate"],
        "annual_inc": bands.valid_income(df["annual_inc"]),
        "dti_pct": bands.valid_dti(df["dti"]),
        "out_prncp": df["out_prncp"].fillna(0.0),
    })
    status = df["loan_status"]
    out["outcome"] = np.select(
        [status.isin(DEFAULT_STATUSES), status.isin(NON_DEFAULT_STATUSES),
         status.isin(POLICY_EXCLUDED_STATUSES), status.isin(UNRESOLVED_STATUSES)],
        ["default", "fully_paid", "policy_excluded", "unresolved"], default="unknown")
    mature = is_matured(df["issue_d"], out["term_months"], snapshot)
    implied = implied_installment(df["funded_amnt"], df["int_rate"] / 100, out["term_months"])
    consistent = (df["installment"] - implied).abs() / implied <= INSTALLMENT_TOLERANCE
    resolved = out["outcome"].isin(["default", "fully_paid"])
    eligible = resolved & mature & consistent
    out["population_status"] = np.select(
        [out["outcome"] == "policy_excluded", ~mature, ~resolved, ~consistent],
        ["policy_excluded", "immature_cohort", "unresolved_after_maturity",
         "inconsistent_loan_terms"], default="eligible")
    out["is_eligible"] = eligible
    out["default_flag"] = np.where(eligible, (out["outcome"] == "default").astype(float),
                                   np.nan)
    out["income_band"] = bands.assign_band(out["annual_inc"], bands.INCOME_BANDS)
    out["dti_band"] = bands.assign_band(out["dti_pct"], bands.DTI_BANDS)
    out["loan_amount_band"] = bands.assign_band(out["loan_amnt"], bands.LOAN_AMOUNT_BANDS)
    return out


def phase3_population_ids(df: pd.DataFrame, snapshot: pd.Timestamp) -> set[int]:
    """Loan ids selected by the actual Phase 3 functions (population + record cleaning)."""
    pop, _ = select_population(df, snapshot)
    pop = pop.assign(term_months=parse_term(pop["term"]), int_rate=pop["int_rate"] / 100)
    cleaned, _ = clean_records(pop)
    return set(cleaned["id"].astype("int64"))


# ---------------------------------------------------------------------------
# Python counterparts of the SQL queries
# ---------------------------------------------------------------------------

def python_results(lb: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Python versions of the SQL query outputs, keyed by query name."""
    res: dict[str, pd.DataFrame] = {}
    res["01_portfolio_kpis"] = pd.DataFrame([metrics.portfolio_kpis(lb)])

    f = lb["population_status"].value_counts().rename("loans").reset_index()
    res["02_population_funnel"] = f

    g = lb.groupby(["issue_year", "term_months"])
    res["03_status_by_vintage"] = pd.DataFrame({
        "loans": g.size(),
        "unresolved": g["outcome"].apply(lambda s: int((s == "unresolved").sum())),
        "eligible_loans": g["is_eligible"].sum(),
    }).reset_index()

    m = lb.groupby("issue_month").agg(loans=("id", "size"),
                                      originated_amount=("loan_amnt", "sum"))
    full = pd.date_range(m.index.min(), m.index.max(), freq="MS")
    m = m.reindex(full, fill_value=0)
    m["loans_rolling_12m"] = m["loans"].rolling(12, min_periods=1).mean()
    m["amount_rolling_12m"] = m["originated_amount"].rolling(12, min_periods=1).mean()
    res["04_origination_monthly"] = m.rename_axis("issue_month").reset_index()

    y = lb.groupby("issue_year").agg(loans=("id", "size"), originated_amount=("loan_amnt", "sum"))
    y["amount_yoy_growth"] = y["originated_amount"].pct_change()
    res["05_origination_annual"] = y.reset_index()

    for name, by in [("06_default_by_grade", "grade"),
                     ("07_subgrade_rate_vs_default", "sub_grade")]:
        res[name] = metrics.default_rate_table(lb, by)

    purpose = metrics.default_rate_table(lb, "purpose").set_index("purpose")
    purpose["grade_adjusted_default_rate"] = metrics.grade_adjusted_rate(lb, "purpose")
    res["08_default_by_purpose"] = purpose.reset_index()

    for name, band in [("09_default_by_income_band", "income_band"),
                       ("10_default_by_dti_band", "dti_band"),
                       ("11_default_by_loan_amount_band", "loan_amount_band"),
                       ("12_term_comparison", "term_months")]:
        t = metrics.default_rate_table(lb, band).set_index(band)
        t["grade_adjusted_default_rate"] = metrics.grade_adjusted_rate(lb, band)
        res[name] = t.reset_index()

    elig = lb.loc[lb["is_eligible"]]
    both = elig.groupby("issue_month")["term_months"].nunique()
    common = elig.loc[elig["issue_month"].isin(both[both == 2].index)]
    piv = common.groupby(["grade", "term_months"])["default_flag"].mean().unstack()
    res["13_term_by_grade"] = pd.DataFrame({
        "grade": piv.index, "default_rate_36m": piv[36].values,
        "default_rate_60m": piv[60].values}).reset_index(drop=True)

    v = metrics.default_rate_table(lb, ["issue_year", "term_months"])
    adj = pd.concat([
        metrics.grade_adjusted_rate(
            lb.loc[lb["term_months"] == t], ["issue_year", "term_months"],
            weights=elig.loc[elig["term_months"] == t, "grade"].value_counts(normalize=True))
        for t in (36, 60)])
    v = v.set_index(["issue_year", "term_months"])
    v["grade_adjusted_default_rate"] = adj
    res["14_vintage_default_rates"] = v.reset_index()

    q = elig.loc[elig["term_months"] == 36]
    q = q.groupby(q["issue_month"].dt.to_period("Q")).agg(
        eligible_loans=("id", "size"), defaults=("default_flag", "sum"))
    q["rolling_4q_default_rate"] = metrics.rolling_pooled_rate(q["defaults"],
                                                               q["eligible_loans"], 4)
    q.index = q.index.strftime("%Y-Q%q")
    res["15_vintage_quarterly_rolling"] = q.rename_axis("issue_quarter").reset_index()

    conc = []
    for dim, col in [("grade", "grade"), ("purpose", "purpose"), ("state", "addr_state"),
                     ("term", "term_months")]:
        c = metrics.concentration(lb.groupby(col)["loan_amnt"].sum())
        conc.append({"dimension": dim, "segments": c["segments"], "hhi_originated": c["hhi"],
                     "top1_share_originated": c["top1_share"],
                     "top3_share_originated": c["top3_share"],
                     "top5_share_originated": c["top5_share"]})
    res["17_concentration_indices"] = pd.DataFrame(conc)

    nb = lb.loc[lb["outcome"] != "policy_excluded"]
    g = nb.groupby(["issue_year", "term_months"])
    d = g["outcome"].apply(lambda o: (o == "default").sum())
    r = g["outcome"].apply(lambda o: o.isin(["default", "fully_paid"]).sum())
    res["20_naive_default_rate_bias"] = pd.DataFrame({
        "loans": g.size(), "resolved_only_rate": d / r.replace(0, np.nan),
        "as_non_default_rate": d / g.size(), "eligible_rate": g["default_flag"].mean(),
    }).reset_index()

    s = lb.groupby("addr_state").agg(loans=("id", "size"), originated_amount=("loan_amnt", "sum"))
    s["share_of_amount"] = s["originated_amount"] / s["originated_amount"].sum()
    s = s.join(metrics.default_rate_table(lb, "addr_state").set_index("addr_state")[
        ["eligible_loans", "default_rate"]])
    res["18_state_exposure"] = s.rename_axis("state_code").reset_index()
    return res


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

#: query -> (key columns in SQL output, {python key: sql key} renames, value columns)
COMPARISONS: dict[str, tuple[list[str], dict[str, str], list[str]]] = {
    "01_portfolio_kpis": ([], {}, [
        "total_loans", "total_originated_amount", "avg_loan_amount", "median_loan_amount",
        "avg_int_rate_pct", "amount_weighted_int_rate_pct", "avg_dti_pct",
        "loans_with_valid_dti", "avg_annual_inc", "median_annual_inc", "unresolved_loans",
        "outstanding_principal", "eligible_loans", "eligible_defaults", "eligible_default_rate",
        "eligible_default_rate_ci_low", "eligible_default_rate_ci_high",
        "eligible_originated_amount", "eligible_amount_default_rate"]),
    "02_population_funnel": (["population_status"], {}, ["loans"]),
    "03_status_by_vintage": (["issue_year", "term_months"], {},
                             ["loans", "unresolved", "eligible_loans"]),
    "04_origination_monthly": (["issue_month"], {}, ["loans", "originated_amount",
                                                     "loans_rolling_12m", "amount_rolling_12m"]),
    "05_origination_annual": (["issue_year"], {}, ["loans", "originated_amount",
                                                   "amount_yoy_growth"]),
    "06_default_by_grade": (["grade"], {}, ["eligible_loans", "defaults", "default_rate",
                                            "default_rate_ci_low", "default_rate_ci_high"]),
    "07_subgrade_rate_vs_default": (["sub_grade"], {}, ["eligible_loans", "defaults",
                                                        "default_rate"]),
    "08_default_by_purpose": (["purpose"], {}, [
        "eligible_loans", "defaults", "default_rate", "default_rate_ci_low",
        "default_rate_ci_high", "grade_adjusted_default_rate"]),
    "09_default_by_income_band": (["income_band"], {}, [
        "eligible_loans", "defaults", "default_rate", "grade_adjusted_default_rate"]),
    "10_default_by_dti_band": (["dti_band"], {}, [
        "eligible_loans", "defaults", "default_rate", "grade_adjusted_default_rate"]),
    "11_default_by_loan_amount_band": (["loan_amount_band"], {}, [
        "eligible_loans", "defaults", "default_rate", "grade_adjusted_default_rate"]),
    "12_term_comparison": (["term_months"], {}, [
        "eligible_loans", "defaults", "default_rate", "grade_adjusted_default_rate"]),
    "13_term_by_grade": (["grade"], {}, ["default_rate_36m", "default_rate_60m"]),
    "14_vintage_default_rates": (["issue_year", "term_months"], {}, [
        "eligible_loans", "defaults", "default_rate", "grade_adjusted_default_rate"]),
    "15_vintage_quarterly_rolling": (["issue_quarter"], {}, [
        "eligible_loans", "defaults", "rolling_4q_default_rate"]),
    "17_concentration_indices": (["dimension"], {}, [
        "segments", "hhi_originated", "top1_share_originated", "top3_share_originated",
        "top5_share_originated"]),
    "20_naive_default_rate_bias": (["issue_year", "term_months"], {}, [
        "loans", "resolved_only_rate", "as_non_default_rate", "eligible_rate"]),
    "18_state_exposure": (["state_code"], {}, [
        "loans", "originated_amount", "share_of_amount", "eligible_loans", "default_rate"]),
}


@dataclass
class Check:
    query: str
    column: str
    rows_compared: int
    max_abs_diff: float
    passed: bool
    note: str = ""


def _normalize_key(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.strftime("%Y-%m-%d")
    if s.dtype == object and len(s) and hasattr(s.iloc[0], "isoformat"):
        return pd.to_datetime(s).dt.strftime("%Y-%m-%d")
    if pd.api.types.is_numeric_dtype(s):
        return s.astype("int64").astype(str)
    return s.astype(str)


def compare(name: str, sql: pd.DataFrame, py: pd.DataFrame, rtol: float = 1e-9,
            atol: float = 1e-9) -> list[Check]:
    """Compare value columns of one query, matched on its key columns."""
    keys, renames, cols = COMPARISONS[name]
    py = py.rename(columns=renames)
    if name == "17_concentration_indices":
        sql = sql.loc[sql["dimension"].isin(py["dimension"])]
    if name == "18_state_exposure":  # SQL lists every state in dim_state, even with no loans
        sql = sql.loc[sql["loans"] > 0]
    if name in ("09_default_by_income_band", "10_default_by_dti_band",
                "11_default_by_loan_amount_band"):
        # bands come from the full portfolio; default-rate rows exist only with eligible loans
        sql = sql.loc[sql["eligible_loans"] > 0]
    if keys:
        a = sql[keys + cols].copy()
        b = py[keys + cols].copy()
        for k in keys:
            a[k], b[k] = _normalize_key(a[k]), _normalize_key(b[k])
        merged = a.merge(b, on=keys, how="outer", suffixes=("_sql", "_py"), indicator=True)
        unmatched = int((merged["_merge"] != "both").sum())
    else:
        merged = pd.concat([sql[cols].add_suffix("_sql").reset_index(drop=True),
                            py[cols].add_suffix("_py").reset_index(drop=True)], axis=1)
        unmatched = 0
    checks = []
    for c in cols:
        x = pd.to_numeric(merged[f"{c}_sql"], errors="coerce").astype("float64").to_numpy()
        y = pd.to_numeric(merged[f"{c}_py"], errors="coerce").astype("float64").to_numpy()
        both_nan = np.isnan(x) & np.isnan(y)
        diff = np.where(both_nan, 0.0, np.abs(x - y))
        ok = bool(unmatched == 0 and np.all(both_nan | np.isclose(x, y, rtol=rtol, atol=atol)))
        checks.append(Check(name, c, len(merged), float(np.nanmax(diff)) if len(diff) else 0.0,
                            ok, f"{unmatched} unmatched keys" if unmatched else ""))
    return checks
