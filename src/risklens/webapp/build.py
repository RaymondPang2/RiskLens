"""Build the aggregate tables in ``app/data/`` (offline; the app never runs this).

Privacy rules, enforced by :func:`check_privacy` and by a test:

* No loan record, identifier, state, ZIP code or free text.
* Every row that carries amounts, outcomes or SHAP values summarizes at least
  ``MIN_LOANS`` loans. Small portfolio groups are pooled over purpose
  (``data.POOLED``), so totals by year, grade and term stay exact.
* No minimum or maximum of a borrower characteristic: ranges are the 0.5% and
  99.5% quantiles.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime

import numpy as np
import pandas as pd

from risklens import config
from risklens.analytics.bands import BAND_TYPES
from risklens.analytics.metrics import wilson_interval
from risklens.analytics.sql import run_sql
from risklens.dashboard.labels import FINAL
from risklens.dashboard.model_results import PREDICTIONS, load_phase7, pr_points, roc_points
from risklens.evaluation.holdout import read_frozen, verify_artifacts
from risklens.explainability.shap_values import Explanation, explain
from risklens.modeling.data import load_split
from risklens.webapp.borrower import BY_NAME
from risklens.webapp.data import APP_DATA_DIR, POOLED, load_table, totals
from risklens.webapp.labels import sub_grade_name
from risklens.webapp.scoring import INDEPENDENT, load_frozen_model

log = logging.getLogger(__name__)
MIN_LOANS = 10
#: The launch years (8,277 loans) are too small to split by grade one by one.
FIRST_YEARS = "2007-09"
CURVE_MODELS = (FINAL, INDEPENDENT, "logreg_baseline__full__all__none")
SHAP_SAMPLE, SEED = 20_000, 42  # the Phase 7 explanation sample
TOP_FEATURES = 15
SHAP_BINS = 60

CUBE_SQL = """
SELECT issue_year, grade, term_months, purpose, count(*) AS loans,
       sum(loan_amnt)::float8 AS amount, count(default_flag) AS mature_loans,
       coalesce(sum(default_flag), 0) AS defaults
FROM loan_base GROUP BY 1, 2, 3, 4
"""
#: dimension -> band number column of loan_base
BAND_COLUMNS = {"income": "income_band_order", "dti": "dti_band_order",
                "loan_to_income": "loan_to_income_band_order", "revol_util": "revol_util_band_order"}


# ------------------------------------------------------------------ portfolio

def _small(loans: int, mature: int) -> bool:
    return loans < MIN_LOANS or 0 < mature < MIN_LOANS


def pool_small_groups(cube: pd.DataFrame) -> pd.DataFrame:
    """Merge small purpose groups within each year, grade and term. Totals do not change."""
    keys = ["issue_year", "grade", "term_months"]
    values = ["loans", "amount", "mature_loans", "defaults"]
    rows = []
    for key, g in cube.groupby(keys):
        g = g.sort_values("loans")
        small = np.array([_small(a, b) for a, b in zip(g.loans, g.mature_loans)])
        pool, keep = g[small], g[~small]
        while len(pool) and _small(pool.loans.sum(), pool.mature_loans.sum()) and len(keep):
            pool, keep = pd.concat([pool, keep.iloc[:1]]), keep.iloc[1:]
        if len(pool):
            total = dict(zip(keys, key)) | pool[values].sum().to_dict() | {"purpose": POOLED}
            keep = pd.concat([keep, pd.DataFrame([total])])
        rows.append(keep)
    return pd.concat(rows)[[*keys, "purpose", *values]].reset_index(drop=True)


def portfolio_cube(engine) -> pd.DataFrame:
    raw = run_sql(engine, CUBE_SQL)
    raw["issue_year"] = raw["issue_year"].astype(int).astype(str).replace(
        dict.fromkeys(("2007", "2008", "2009"), FIRST_YEARS))
    raw = raw.groupby(["issue_year", "grade", "term_months", "purpose"], as_index=False).sum()
    cube = pool_small_groups(raw).astype({"loans": int, "mature_loans": int, "defaults": int})
    k, t = load_table("kpis").iloc[0], totals(cube)
    if (t["loans"], t["mature_loans"], t["defaults"]) != (
            k.total_loans, k.eligible_loans, k.eligible_defaults) or \
            not np.isclose(t["amount"], k.total_originated_amount, rtol=1e-9):
        raise ValueError("the portfolio cube does not add up to the Phase 4 totals")
    return cube


def risk_bands(engine) -> pd.DataFrame:
    """Mature-cohort default rates per segment: all loans, by term, and by grade."""
    frames = []
    columns = {**BAND_COLUMNS, "purpose": "purpose", "grade": "grade"}
    for dimension, column in columns.items():
        for scope in ("'all'", "term_months::text", "grade"):
            if scope == dimension:
                continue
            d = run_sql(engine, f"SELECT {scope} AS scope, {column} AS segment, count(*) AS loans, "
                                "sum(default_flag) AS defaults FROM loan_base WHERE is_eligible "
                                "GROUP BY 1, 2")
            if dimension in BAND_TYPES:
                bands = {b.order: b.label for b in BAND_TYPES[dimension]}
                d = d[d["segment"].isin(bands)].assign(
                    segment_order=lambda x: x["segment"].astype(int),
                    segment=lambda x, b=bands: x["segment"].map(b))
            else:
                d["segment_order"] = d["segment"].rank(method="dense").astype(int)
            frames.append(d.assign(dimension=dimension))
    out = pd.concat(frames, ignore_index=True)
    out = out[out["loans"] >= MIN_LOANS].astype({"defaults": int})
    out["default_rate"] = out.defaults / out.loans
    out["ci_low"], out["ci_high"] = wilson_interval(out.defaults, out.loans)
    order = ["dimension", "scope", "segment_order"]
    return out[["dimension", "scope", "segment_order", "segment", "loans", "defaults",
                "default_rate", "ci_low", "ci_high"]].sort_values(order).reset_index(drop=True)


# ------------------------------------------------------------------ model

def model_curves() -> pd.DataFrame:
    """Test ROC and precision-recall curves on a 1% grid, from the stored Phase 7 scores."""
    load_phase7()  # raises unless hashes match and the stored scores reproduce the metrics
    pred = pd.read_parquet(PREDICTIONS)
    y, grid = pred["default"].to_numpy(), np.round(np.arange(101) / 100, 2)
    frames = []
    for m in CURVE_MODELS:
        p = pred[m].to_numpy()
        frames.append(pd.DataFrame({"curve": "roc", "model": m, "x": grid,
                                    "y": roc_points(y, p, grid)}))
        frames.append(pd.DataFrame({"curve": "pr", "model": m, "x": grid[1:],
                                    "y": pr_points(y, p, grid[1:])}))
    return pd.concat(frames, ignore_index=True)


def shap_distribution(ex: Explanation) -> pd.DataFrame:
    """Loans per SHAP-value bin and feature-value fifth: a beeswarm without single loans."""
    frames = []
    for f in ex.importance().index[:TOP_FEATURES]:
        v, x = ex.values[f], ex.data[f]
        if pd.api.types.is_numeric_dtype(x):
            level = np.ceil(x.astype("float64").rank(pct=True) * 5).fillna(0).astype(int)
        else:
            level = pd.Series(0, index=x.index)  # no order, or missing
        edges = np.linspace(v.min(), v.max(), SHAP_BINS + 1)
        b = np.clip(np.digitize(v, edges) - 1, 0, SHAP_BINS - 1)
        d = pd.DataFrame({"bin": b, "value_level": level.to_numpy(), "shap": v.to_numpy()})
        g = d.groupby(["bin", "value_level"])["shap"].agg(shap_value="mean", loans="size")
        frames.append(g.reset_index().assign(feature=f))
    out = pd.concat(frames, ignore_index=True)
    return out[out["loans"] >= MIN_LOANS][["feature", "bin", "value_level", "shap_value", "loans"]]


def shap_dependence(ex: Explanation) -> pd.DataFrame:
    """Mean SHAP value and its 10-90% range per value bin or category."""
    frames = []
    for f in ex.values:
        x, v = ex.data[f], ex.values[f]
        if pd.api.types.is_numeric_dtype(x):
            x = x.astype("float64")
            discrete = x.nunique() <= 36
            key = x if discrete else pd.qcut(x, 20, duplicates="drop").cat.codes.where(x.notna())
        else:
            key, discrete = x, None
        d = pd.DataFrame({"key": key, "x": x, "shap": v}).dropna(subset="key")
        g = d.groupby("key").agg(loans=("shap", "size"), mean_shap=("shap", "mean"),
                                 p10=("shap", lambda s: s.quantile(0.1)),
                                 p90=("shap", lambda s: s.quantile(0.9)))
        numeric = discrete is not None
        g["value"] = d.groupby("key")["x"].mean() if numeric else np.nan
        g["category"] = "" if numeric else g.index
        g = g[g["loans"] >= MIN_LOANS]
        if len(g) > 1:
            frames.append(g.reset_index(drop=True).assign(feature=f))
    return pd.concat(frames, ignore_index=True)[
        ["feature", "category", "value", "mean_shap", "p10", "p90", "loans"]]


# ------------------------------------------------------------------ inputs

def input_ranges(engine) -> pd.DataFrame:
    """Central 99% of each numeric input among validation loans, in raw units."""
    val = load_split("validation", columns=["id", "issue_d", "credit_history_months", "fico_score"])
    fields = [f for f in BY_NAME.values() if f.unit != "choice"
              and f.name not in ("credit_history_years", "fico_score")]
    raw = run_sql(engine, f"SELECT id, {', '.join(f.name for f in fields)} FROM loans "
                          "WHERE issue_d BETWEEN '2015-01-01' AND '2015-04-01'")
    raw = raw[raw["id"].astype("int64").isin(val["id"].astype("int64"))]
    if len(raw) != len(val):
        raise ValueError("validation loans not found in the database")
    raw = raw.reset_index(drop=True)
    raw["credit_history_years"] = val["credit_history_months"].to_numpy() / 12
    raw["fico_score"] = val["fico_score"].to_numpy()
    q = raw.drop(columns="id").astype("float64").quantile([0.005, 0.995])
    return pd.DataFrame({"field": q.columns, "low": q.iloc[0].round(2).to_numpy(),
                         "high": q.iloc[1].round(2).to_numpy()})


def sub_grade_rates() -> pd.DataFrame:
    val = load_split("validation", columns=["issue_d", "sub_grade_num", "int_rate"])
    g = val.groupby("sub_grade_num")["int_rate"].agg(loans="size", mean="mean").reset_index()
    g = g[g["loans"] >= MIN_LOANS]
    return pd.DataFrame({"sub_grade": g["sub_grade_num"].map(sub_grade_name), "loans": g["loans"],
                         "mean_rate_pct": 100 * g["mean"].astype("float64")})


# ------------------------------------------------------------------ all

def check_privacy(tables: dict[str, pd.DataFrame]) -> None:
    banned = {"id", "loan_id", "member_id", "addr_state", "zip_code", "emp_title", "url"}
    for name, t in tables.items():
        if banned & set(t.columns):
            raise ValueError(f"{name} holds an identifier or location")
        if "loans" in t and (t["loans"] < MIN_LOANS).any():
            raise ValueError(f"{name} has groups of fewer than {MIN_LOANS} loans")
        if "mature_loans" in t and t["mature_loans"].between(1, MIN_LOANS - 1).any():
            raise ValueError(f"{name} has small groups of mature loans")


def build_all() -> dict[str, int]:
    frozen = read_frozen()
    verify_artifacts(frozen)
    engine = config.get_engine()
    tables = {"portfolio_cube": portfolio_cube(engine), "risk_bands": risk_bands(engine),
              "input_ranges": input_ranges(engine), "sub_grade_rates": sub_grade_rates(),
              "model_curves": model_curves()}
    log.info("portfolio, input and curve tables ready")
    sample = load_split("validation").sample(SHAP_SAMPLE, random_state=SEED)
    dist, dep = [], []
    for name, model in (("full", FINAL), ("independent", INDEPENDENT)):
        ex = explain(load_frozen_model(model), sample)
        published = load_table(f"importance_{name}").set_index("feature")["mean_abs_shap"]
        if not np.allclose(ex.importance()[published.index], published, rtol=1e-6, atol=1e-9):
            raise ValueError(f"SHAP values do not reproduce Phase 7 for the {name} model")
        dist.append(shap_distribution(ex).assign(model=name))
        dep.append(shap_dependence(ex).assign(model=name))
    tables["shap_distribution"] = pd.concat(dist, ignore_index=True)
    tables["shap_dependence"] = pd.concat(dep, ignore_index=True)
    check_privacy(tables)

    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(APP_DATA_DIR / f"{name}.csv", index=False, float_format="%.10g",
                 lineterminator="\n")
    cube = tables["portfolio_cube"]
    d = tables["shap_distribution"]
    (APP_DATA_DIR / "manifest.json").write_text(json.dumps({
        "created": datetime.now().isoformat(timespec="seconds"),
        "min_loans_per_group": MIN_LOANS,
        "pooled_loans": int(cube.loc[cube["purpose"] == POOLED, "loans"].sum()),
        "shap_sample": SHAP_SAMPLE,
        "shap_distribution_coverage": float(
            d["loans"].sum() / (SHAP_SAMPLE * d[["model", "feature"]].drop_duplicates().shape[0])),
        "final_model_sha256": frozen["decisions"]["artifacts_sha256"]["final_model.joblib"],
        "rows": {n: len(t) for n, t in tables.items()}}, indent=2) + "\n", encoding="utf-8")
    return {n: len(t) for n, t in tables.items()}
