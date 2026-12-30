"""Build ``demo/``: every table and model the app needs, from synthetic loans only.

The loans go through the project's own code: Phase 3 population rules and
features, Phase 5 tests and regressions, Phase 6 pipelines, Phase 7 calibration,
threshold and metrics, and the Phase 9 aggregates. Model settings are fixed small
values, not the tuned ones. The output has the layout of the repository root, so
``config.APP_ROOT`` can point at either.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from risklens import config
from risklens.analytics.bands import BAND_TYPES
from risklens.analytics.metrics import portfolio_kpis, wilson_interval
from risklens.dashboard.labels import FINAL
from risklens.dashboard.model_results import pr_points, roc_points
from risklens.demo.generate import LOANS, SEED, SNAPSHOT, synthetic_loans
from risklens.evaluation import calibration as cal
from risklens.evaluation import segments, thresholds
from risklens.evaluation.bootstrap import bootstrap_draws, percentile_ci, point_metrics
from risklens.evaluation.metrics import full_metrics
from risklens.explainability.importance import concept_shap
from risklens.explainability.shap_values import explain
from risklens.features.engineering import engineer_features
from risklens.features.selection import candidate_features, to_feature_set
from risklens.modeling.data import make_feature_set
from risklens.modeling.models import SPECS, build_pipeline
from risklens.modeling.persistence import file_sha256
from risklens.preprocessing.cleaning import clean_records, standardize
from risklens.preprocessing.split import chronological_split
from risklens.preprocessing.target import TARGET, select_population
from risklens.statistics import inference, research
from risklens.webapp import build as app_build
from risklens.webapp.borrower import BY_NAME
from risklens.webapp.data import POOLED, TABLES
from risklens.webapp.labels import FEATURE_LABELS, sub_grade_name
from risklens.webapp.scoring import INDEPENDENT

log = logging.getLogger(__name__)
DEMO_DIR = config.PROJECT_ROOT / "demo"
N_BOOT = 200
XGB = {"model__n_estimators": 150, "model__max_depth": 3, "model__learning_rate": 0.08,
       "model__subsample": 0.8, "model__colsample_bytree": 0.7, "model__n_jobs": 1}
MODELS = {  # app name -> (kind, feature set, settings)
    "candidate_uncalibrated": ("xgboost", "full", XGB),
    INDEPENDENT: ("xgboost", "independent", XGB),
    "logreg_baseline__full__all__none": ("logreg", "full", None),
    "logreg_baseline__independent__all__none": ("logreg", "independent", None),
    "dummy__full__all__none": ("dummy", "full", None),
}
#: Real-data results quoted next to the demo: evaluation summaries only, no segment or loan data.
REAL_RESULTS = "real_results.json"


# ------------------------------------------------------------------ portfolio tables

def portfolio_tables(raw: pd.DataFrame, population: pd.DataFrame) -> dict[str, pd.DataFrame]:
    d = pd.DataFrame({
        "loan_amnt": raw["loan_amnt"].astype("float64"), "issue_month": raw["issue_d"],
        "int_rate_pct": raw["int_rate"].astype("float64"), "dti_pct": raw["dti"].astype("float64"),
        "annual_inc": raw["annual_inc"].astype("float64"), "grade": raw["grade"],
        "purpose": raw["purpose"], "term_months": raw["term"].str.extract(r"(\d+)")[0].astype(int),
        "outcome": np.where(raw["loan_status"] == "Current", "unresolved", "resolved"),
        "out_prncp": 0.0})
    d["default_flag"] = population.set_index("id")[TARGET].reindex(raw["id"]).to_numpy("float64",
                                                                                      na_value=np.nan)
    kpis = pd.DataFrame([portfolio_kpis(d) | {
        "first_issue_month": f"{d.issue_month.min():%Y-%m-%d}",
        "last_issue_month": f"{d.issue_month.max():%Y-%m-%d}",
        "snapshot_month": f"{SNAPSHOT:%Y-%m-%d}"}])
    monthly = d.groupby("issue_month")["loan_amnt"].agg(loans="size", originated_amount="sum")
    exposure = d.groupby("purpose")["loan_amnt"].agg(loans="size", originated_amount="sum")
    exposure = exposure.sort_values("originated_amount", ascending=False).reset_index().rename(
        columns={"purpose": "segment"}).assign(dimension="purpose")

    year = d["issue_month"].dt.year.astype(str).replace(
        dict.fromkeys(("2007", "2008", "2009"), app_build.FIRST_YEARS))
    cube = (d.assign(issue_year=year).groupby(["issue_year", "grade", "term_months", "purpose"])
            .agg(loans=("loan_amnt", "size"), amount=("loan_amnt", "sum"),
                 mature_loans=("default_flag", "count"), defaults=("default_flag", "sum"))
            .reset_index())
    cube = app_build.pool_small_groups(cube).astype({c: int for c in (
        "loans", "amount", "mature_loans", "defaults")})
    return {"kpis": kpis, "monthly": monthly.reset_index(), "exposure": exposure, "cube": cube}


def risk_bands(population: pd.DataFrame) -> pd.DataFrame:
    """Same output as ``webapp.build.risk_bands``, from a data frame instead of SQL."""
    p = population
    values = {"income": p["annual_inc"], "dti": 100 * p["dti"].astype("float64"),
              "loan_to_income": 100 * p["loan_to_income"].astype("float64"),
              "revol_util": 100 * p["revol_util"].astype("float64")}
    frames = []
    for dimension in (*values, "purpose", "grade"):
        if dimension in values:
            bands = BAND_TYPES[dimension]
            edges = [b.lower for b in bands] + [np.inf]
            # float32 fractions land a hair off a band edge, so percentages are rounded first
            x = values[dimension].astype("float64").round(4)
            segment = pd.cut(x, edges, right=False, labels=[b.label for b in bands]).astype(object)
            order = {b.label: b.order for b in bands}
        else:
            segment = p[dimension]
            order = {s: i for i, s in enumerate(sorted(segment.unique()), 1)}
        scopes = {"all": pd.Series("all", p.index), "term": p["term_months"].astype(int).astype(str)}
        if dimension != "grade":
            scopes["grade"] = p["grade"]
        for scope in scopes.values():
            g = p.groupby([scope.rename("scope"), segment.rename("segment")])[TARGET].agg(
                loans="size", defaults="sum").reset_index()
            frames.append(g.assign(dimension=dimension, segment_order=g["segment"].map(order)))
    out = pd.concat(frames, ignore_index=True)
    out = out[out["loans"] >= app_build.MIN_LOANS]
    out["default_rate"] = out.defaults / out.loans
    out["ci_low"], out["ci_high"] = wilson_interval(out.defaults, out.loans)
    return out.sort_values(["dimension", "scope", "segment_order"]).reset_index(drop=True)


def input_tables(raw: pd.DataFrame, validation: pd.DataFrame) -> dict[str, pd.DataFrame]:
    names = [f.name for f in BY_NAME.values() if f.unit != "choice"
             and f.name not in ("credit_history_years", "fico_score")]
    v = raw.set_index("id").loc[validation["id"], names].reset_index(drop=True).astype("float64")
    v["credit_history_years"] = validation["credit_history_months"].to_numpy() / 12
    v["fico_score"] = validation["fico_score"].to_numpy()
    q = v.quantile([0.005, 0.995])
    ranges = pd.DataFrame({"field": q.columns, "low": q.iloc[0].round(2).to_numpy(),
                           "high": q.iloc[1].round(2).to_numpy()})
    g = validation.groupby("sub_grade_num")["int_rate"].agg(loans="size", mean="mean").reset_index()
    g = g[g["loans"] >= app_build.MIN_LOANS]
    rates = pd.DataFrame({"sub_grade": g["sub_grade_num"].map(sub_grade_name), "loans": g["loans"],
                          "mean_rate_pct": 100 * g["mean"].astype("float64")})
    return {"input_ranges": ranges, "sub_grade_rates": rates}


# ------------------------------------------------------------------ models

def fit_models(splits: dict[str, pd.DataFrame]) -> tuple[dict, dict, dict]:
    """Fitted pipelines, scores per split, and the decisions taken on validation."""
    base = to_feature_set([f for f in candidate_features() if f in FEATURE_LABELS])
    train, validation, test = (splits[s] for s in ("train", "validation", "test"))
    fitted, scores = {}, {"validation": {}, "test": {}}
    for name, (kind, features, params) in MODELS.items():
        cols = make_feature_set(features, base=base)
        pipe = build_pipeline(kind, cols, params).fit(train[cols.all], train[TARGET].astype(int))
        fitted[name] = pipe
        for s, part in (("validation", validation), ("test", test)):
            scores[s][name] = pipe.predict_proba(part[cols.all])[:, 1]
        log.info("fitted %s", name)
    y = validation[TARGET].astype(int).to_numpy()
    raw_scores = scores["validation"]["candidate_uncalibrated"]
    platt = cal.CALIBRATORS["platt"]().fit(raw_scores, y)
    fitted[FINAL] = cal.CalibratedPipeline(fitted["candidate_uncalibrated"], platt)
    scores["validation"][FINAL] = cal.cross_fitted("platt", raw_scores, y, seed=SEED)
    scores["test"][FINAL] = platt.transform(scores["test"]["candidate_uncalibrated"])
    table = thresholds.threshold_table(y, scores["validation"][FINAL],
                                       validation["loan_amnt"].to_numpy())
    p_train = platt.transform(fitted["candidate_uncalibrated"].predict_proba(
        train[base.all])[:, 1])
    decisions = {"threshold": thresholds.choose_threshold(table), "threshold_table": table,
                 "rank_threshold": float(np.quantile(p_train, 1 - train[TARGET].mean())),
                 "platt": platt.describe()}
    return fitted, scores, decisions


def model_tables(splits, scores, decisions) -> dict[str, pd.DataFrame]:
    test, validation = splits["test"], splits["validation"]
    y = test[TARGET].astype(int).to_numpy()
    y_val = validation[TARGET].astype(int).to_numpy()
    p = scores["test"][FINAL]
    metrics = pd.DataFrame([{"split": "test", "threshold_name": n, "loans": len(y),
                             **full_metrics(y, p, t)} for n, t in (
        ("frozen", decisions["threshold"]), ("phase6_rank", decisions["rank_threshold"]),
        ("0.5", 0.5))])
    rows, diffs = [], []
    draws = {m: bootstrap_draws(y, q, N_BOOT, SEED) for m, q in scores["test"].items()}
    points = {m: point_metrics(y, q) for m, q in scores["test"].items()}
    for m, q in scores["test"].items():
        row = {"split": "test", "model": m, "loans": len(y), **points[m]}
        for k in points[m]:
            row[f"{k}_ci_low"], row[f"{k}_ci_high"] = percentile_ci(draws[m][k])
        rows.append(row | {"mean_predicted": q.mean(), "observed_rate": y.mean()})
        if m != FINAL:
            low, high = percentile_ci(draws[FINAL]["roc_auc"] - draws[m]["roc_auc"])
            diffs.append({"split": "test", "model": m, "metric": "roc_auc", "ci_low": low,
                          "ci_high": high, "final_minus_model":
                          points[FINAL]["roc_auc"] - points[m]["roc_auc"]})
    selection = []
    for name, (kind, features, _) in MODELS.items():
        q = scores["validation"][name]
        selection.append({"config_id": name, "model": kind, "label": SPECS[kind].label,
                          "feature_set": features, "term": "all", "imbalance": "none",
                          **full_metrics(y_val, q, decisions["rank_threshold"])})
    curves, grid = [], np.round(np.arange(101) / 100, 2)
    for m in app_build.CURVE_MODELS:
        q = scores["test"][m]
        curves += [pd.DataFrame({"curve": "roc", "model": m, "x": grid, "y": roc_points(y, q, grid)}),
                   pd.DataFrame({"curve": "pr", "model": m, "x": grid[1:],
                                 "y": pr_points(y, q, grid[1:])})]
    return {
        "test_metrics": metrics, "model_comparison": pd.DataFrame(rows),
        "model_differences": pd.DataFrame(diffs), "validation_models": pd.DataFrame(selection),
        "reliability": pd.concat([cal.reliability_table(y, q).assign(model=m) for m, q in
                                  scores["test"].items() if not m.startswith("dummy")]),
        "pd_bands": cal.pd_band_table(y, p), "threshold_table": decisions["threshold_table"],
        "segments": segments.segment_performance(test, p, decisions["threshold"], n_boot=100),
        "curves": pd.concat(curves)}


def shap_tables(fitted: dict, validation: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], int]:
    sample = validation.sample(min(app_build.SHAP_SAMPLE, len(validation)), random_state=SEED)
    tables, dist, dep = {}, [], []
    for name, model in (("full", FINAL), ("independent", INDEPENDENT)):
        ex = explain(fitted[model], sample)
        tables[f"importance_{name}"] = ex.importance().rename_axis("feature").reset_index()
        tables[f"concepts_{name}"] = concept_shap(ex)
        dist.append(app_build.shap_distribution(ex).assign(model=name))
        dep.append(app_build.shap_dependence(ex).assign(model=name))
    return tables | {"shap_distribution": pd.concat(dist), "shap_dependence": pd.concat(dep)}, \
        len(sample)


def real_results() -> dict | None:
    """Summary metrics of the real-data evaluation, if this checkout has them."""
    path = config.PROJECT_ROOT / TABLES["model_comparison"]
    if not path.exists():
        return None
    t = pd.read_csv(path)
    m = t[(t["split"] == "test") & (t["model"] == FINAL)].iloc[0]
    keys = ("loans", "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high", "pr_auc", "log_loss", "brier",
            "ks", "mean_predicted", "observed_rate")
    lr = t[(t["split"] == "test") & (t["model"] == "logreg_baseline__full__all__none")].iloc[0]
    return {k: float(m[k]) for k in keys} | {"logistic_regression_roc_auc": float(lr["roc_auc"])}


def statistics_tables(train: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"tests": research.run_all(train).results,
            "odds_ratios": inference.run_inference(train).odds_ratios}


# ------------------------------------------------------------------ all

def drop_tiny_cells(raw: pd.DataFrame) -> pd.DataFrame:
    """Leave out invented loans in year, grade and term cells too small to publish under the
    app's own minimum group size (a handful of grade G loans in the first years)."""
    mature = raw["id"].isin(select_population(raw, SNAPSHOT)[0]["id"])
    year = raw["issue_d"].dt.year.clip(lower=2009)
    cell = mature.groupby([year, raw["grade"], raw["term"]])
    size, ripe = cell.transform("size"), cell.transform("sum")
    small = (size < app_build.MIN_LOANS) | ripe.between(1, app_build.MIN_LOANS - 1)
    return raw[~small].reset_index(drop=True)


def build_demo(out: Path = DEMO_DIR, loans: int = LOANS) -> dict:
    import joblib

    raw = drop_tiny_cells(synthetic_loans(loans))
    population, _ = select_population(raw, SNAPSHOT)
    population, _ = clean_records(standardize(population))
    population = engineer_features(population).reset_index(drop=True)
    splits = chronological_split(population)
    log.info("%s synthetic loans, %s mature", f"{len(raw):,}", f"{len(population):,}")

    tables = portfolio_tables(raw, population) | {"risk_bands": risk_bands(population)}
    tables |= input_tables(raw, splits["validation"])
    train = splits["train"]
    with ProcessPoolExecutor(1) as pool:  # independent of the models, so it runs beside them
        statistics = pool.submit(statistics_tables, train)
        fitted, scores, decisions = fit_models(splits)
        tables |= model_tables(splits, scores, decisions)
        shap, sample = shap_tables(fitted, splits["validation"])
        tables |= shap | statistics.result()
    log.info("statistics and models done")
    if missing := set(TABLES) - set(tables):
        raise ValueError(f"tables not built: {sorted(missing)}")
    app_build.check_privacy({n: t for n, t in tables.items() if TABLES[n].startswith("app/data/")})

    for name, t in tables.items():
        path = out / TABLES[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(path, index=False, float_format="%.8g", lineterminator="\n")
    models = out / "models"
    models.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in (FINAL, INDEPENDENT):
        joblib.dump(fitted[name], models / f"{name}.joblib", compress=3)
        files[f"{name}.joblib"] = file_sha256(models / f"{name}.joblib")

    def dump(path: Path, content: dict) -> None:
        path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")

    dump(out / "reports" / "evaluation" / "frozen_decisions.json", {"decisions": {
        "synthetic": True, "calibration": {"strategy": "platt", "params": decisions["platt"]},
        "threshold": {"value": decisions["threshold"]}, "artifacts_sha256": files}})
    cube = tables["cube"]
    dump(out / "app" / "data" / "manifest.json", {
        "synthetic": True, "seed": SEED, "min_loans_per_group": app_build.MIN_LOANS,
        "pooled_loans": int(cube.loc[cube["purpose"] == POOLED, "loans"].sum()),
        "shap_sample": sample, "split_loans": {s: len(p) for s, p in splits.items()},
        "final_model_sha256": files[f"{FINAL}.joblib"]})
    if real := real_results():
        dump(out / REAL_RESULTS, real)
    m = tables["test_metrics"].iloc[0]
    return {"loans": len(raw), "mature": len(population), "default_rate": population[TARGET].mean(),
            **{s: len(p) for s, p in splits.items()}, "test_roc_auc": m["roc_auc"],
            "mean_predicted": m["mean_predicted"], "observed": m["observed_rate"],
            "threshold": m["threshold"]}
