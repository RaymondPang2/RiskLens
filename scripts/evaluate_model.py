"""Phase 7: freeze the model decisions, evaluate once on the test split, explain.

Usage:
    python scripts/evaluate_model.py                  # all stages, in order
    python scripts/evaluate_model.py --stage freeze   # validation only: calibration, threshold, freeze
    python scripts/evaluate_model.py --stage test     # test metrics, segments, drift (needs the freeze)
    python scripts/evaluate_model.py --stage explain  # SHAP and importance (needs the freeze)
    python scripts/evaluate_model.py --stage profiles # SHAP for the three fictional borrowers

The ``freeze`` stage reads train and validation only and writes
reports/evaluation/frozen_decisions.json. The test split cannot be loaded
before that file exists, and the file cannot change after test results exist.
No model is trained here: the Phase 6 artifacts are used as saved.

Writes reports/evaluation/, reports/explainability/ (aggregate tables),
models/final_model.joblib (+ .json) and models/phase7/ (loan-level predictions,
git-ignored).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import numpy as np
import pandas as pd

from risklens import config
from risklens.evaluation import calibration as cal
from risklens.evaluation import holdout, segments, thresholds
from risklens.evaluation.bootstrap import (
    N_BOOT,
    bootstrap_draws,
    metric_cis,
    percentile_ci,
    point_metrics,
    threshold_cis,
)
from risklens.evaluation.metrics import full_metrics, probability_metrics
from risklens.explainability import importance as imp
from risklens.explainability import shap_values as sv
from risklens.modeling.data import load_split
from risklens.modeling.imbalance import scale_pos_weight
from risklens.modeling.persistence import environment_info, file_sha256, load_model, save_model
from risklens.modeling.training import predict_pd
from risklens.preprocessing.target import TARGET
from risklens.webapp import borrower, scoring

log = logging.getLogger("evaluate_model")
OUT = holdout.EVALUATION_DIR
EXP = config.PROJECT_ROOT / "reports" / "explainability"
MODELING = config.PROJECT_ROOT / "reports" / "modeling"
PRED = config.MODEL_DIR / "phase7"
SEED = config.RANDOM_SEED
#: Comparison models, fixed before the test split is read (descriptive only).
COMPARISON_MODELS = ("dummy__full__all__none", "logreg_baseline__full__all__none",
                     "logreg_baseline__independent__all__none")
SHAP_SAMPLE = 20_000
BACKGROUND = 500  # training loans
PERMUTATION_SAMPLE = 20_000


def write(df: pd.DataFrame, directory, name: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    df.to_csv(directory / f"{name}.csv", index=False)


def sidecar(name: str) -> dict:
    return json.loads((config.MODEL_DIR / f"{name}.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ stage 1: freeze

def verify_phase6(validation: pd.DataFrame) -> pd.DataFrame:
    """Reload every Phase 6 model and reproduce its reported validation metrics."""
    reported = pd.read_csv(MODELING / "validation_metrics.csv").set_index("config_id")
    y = validation[TARGET].astype(int).to_numpy()
    rows = []
    for e in json.loads((MODELING / "model_registry.json").read_text(encoding="utf-8")):
        cid = e["config_id"]
        meta = sidecar(f"phase6/{cid}")
        pipe = load_model(config.MODEL_DIR / "phase6" / e["artifact"])  # checks the SHA-256
        m = probability_metrics(y, predict_pd(pipe, validation[meta["input_features"]]))
        diff = max(abs(m[k] - reported.loc[cid, k]) for k in ("roc_auc", "pr_auc", "log_loss",
                                                              "brier"))
        rows.append({"config_id": cid, "roc_auc": m["roc_auc"], "log_loss": m["log_loss"],
                     "max_abs_metric_difference": diff, "reproduced": diff < 1e-9})
    out = pd.DataFrame(rows)
    if not out.reproduced.all():
        raise RuntimeError(f"Phase 6 metrics not reproduced:\n{out}")
    return out


def imbalance_calibration(validation: pd.DataFrame, weight: float) -> pd.DataFrame:
    """How weighting and undersampling distort PDs, and what repairs them."""
    preds = pd.read_parquet(config.MODEL_DIR / "phase6" / "validation_predictions.parquet")
    if not np.array_equal(preds["id"], validation["id"]):
        raise ValueError("stored validation predictions are not aligned with the split")
    y = preds[TARGET].to_numpy()
    rows = []
    for model in ("logreg", "tree", "forest", "xgboost"):
        for strategy in ("none", "class_weight", "undersample"):
            p = preds[f"{model}__full__all__{strategy}"].to_numpy()
            versions = {"raw": p}
            if strategy != "none":
                versions["prior correction"] = cal.prior_correction(p, weight)
            versions["platt (cross-fitted)"] = cal.cross_fitted("platt", p, y, seed=SEED)
            versions["isotonic (cross-fitted)"] = cal.cross_fitted("isotonic", p, y, seed=SEED)
            for name, q in versions.items():
                rows.append({"model": model, "imbalance": strategy, "version": name,
                             **probability_metrics(y, q),
                             "ece": cal.expected_calibration_error(y, q),
                             **cal.calibration_fit(y, q)})
    return pd.DataFrame(rows)


def stage_freeze() -> None:
    validation = load_split("validation")
    y_train = load_split("train", columns=["issue_d", TARGET])[TARGET].astype(int)
    y = validation[TARGET].astype(int).to_numpy()
    write(verify_phase6(validation), OUT, "phase6_verification")
    log.info("Phase 6 artifacts reproduce their reported validation metrics")

    meta, meta_ind = sidecar("candidate_model"), sidecar("candidate_model_independent")
    pipe = load_model(config.MODEL_DIR / "candidate_model.joblib")
    p = predict_pd(pipe, validation[meta["input_features"]])

    # calibration
    assessment, p_late, late = cal.assess_calibrators(p, y, validation["issue_d"])
    chosen, reason = cal.choose_calibrator(assessment, p_late, y[late])
    write(assessment.assign(chosen=assessment.calibrator == chosen), OUT, "calibration_assessment")
    write(pd.concat([cal.reliability_table(y[late], q).assign(calibrator=n)
                     for n, q in p_late.items()]), OUT, "calibration_assessment_reliability")
    write(imbalance_calibration(validation, scale_pos_weight(y_train)), OUT,
          "imbalance_calibration")
    log.info("calibration: %s (%s)", chosen, reason)
    calibrator = cal.CALIBRATORS[chosen]().fit(p, y)
    final = cal.CalibratedPipeline(pipe, calibrator) if chosen != "none" else pipe
    # honest validation PDs: each loan calibrated without itself
    p_val = cal.cross_fitted(chosen, p, y, seed=SEED)

    # threshold
    amount = validation["loan_amnt"].to_numpy()
    table = thresholds.threshold_table(y, p_val, amount)
    threshold = thresholds.choose_threshold(table)
    write(table, OUT, "threshold_table")
    write(thresholds.scenario_summary(y, p_val, amount, table), OUT, "threshold_scenarios")
    log.info("frozen threshold %.3f", threshold)

    rank_threshold = float(calibrator.transform(np.array([meta["validation_metrics"]["threshold"]]))[0])
    write(pd.DataFrame([{"split": "validation", "threshold_name": n, "loans": len(y),
                         **full_metrics(y, p_val, t)}
                        for n, t in (("frozen", threshold), ("phase6_rank", rank_threshold),
                                     ("0.5", 0.5))]), OUT, "validation_metrics")
    write(pd.DataFrame([metric_cis(y, p_val, N_BOOT, SEED) | cal.calibration_fit(y, p_val)
                        | {"ece": cal.expected_calibration_error(y, p_val)}]), OUT,
          "validation_metric_cis")
    write(cal.reliability_table(y, p_val), OUT, "validation_reliability")
    write(cal.pd_band_table(y, p_val), OUT, "validation_pd_bands")
    write(segments.segment_performance(validation, p_val, threshold), OUT, "validation_segments")

    # comparison models, on the same validation loans
    comparison = {"candidate_model_independent": "candidate_model_independent.joblib"} | {
        c: f"phase6/{c}.joblib" for c in COMPARISON_MODELS}

    # final artifact; saved only when it differs from what is already there
    final_path = config.MODEL_DIR / "final_model.joblib"
    final_meta = {"config_id": meta["config_id"], "calibration": chosen,
                  "calibration_params": calibrator.describe(), "threshold": threshold}
    existing = json.loads(final_path.with_suffix(".json").read_text(encoding="utf-8")) \
        if final_path.exists() else {}
    if any(existing.get(k) != json.loads(json.dumps(v)) for k, v in final_meta.items()):
        save_model(final, config.MODEL_DIR, "final_model", final_meta | {
            "label": meta["label"], "feature_set": meta["feature_set"],
            "hyperparameters": meta["hyperparameters"],
            "base_artifact_sha256": meta["artifact_sha256"]})

    artifacts = ["final_model.joblib", "candidate_model.joblib", *comparison.values()]
    decisions = {
        "model": {"config_id": meta["config_id"], "label": meta["label"],
                  "feature_set": meta["feature_set"], "hyperparameters": meta["hyperparameters"],
                  "artifact": "final_model.joblib"},
        "independent_model": meta_ind["config_id"],
        "calibration": {"strategy": chosen, "params": calibrator.describe(), "reason": reason,
                        "adoption_rule": cal.ADOPTION_RULE},
        "threshold": {"value": threshold,
                      "rule": thresholds.FREEZING_RULE,
                      "scenario": thresholds.BASE_SCENARIO,
                      "phase6_rank_threshold": rank_threshold},
        "comparison_models": comparison,
        "evaluation_plan": {
            "metrics": ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "log_loss",
                        "brier", "ks", "confusion_matrix"],
            "bootstrap_draws": N_BOOT, "segment_bootstrap_draws": segments.SEGMENT_BOOT,
            "min_defaults_per_segment": segments.MIN_DEFAULTS, "seed": SEED,
            "test_window": [f"{d:%Y-%m}" for d in holdout.TEST_WINDOW]},
        "artifacts_sha256": {a: file_sha256(config.MODEL_DIR / a) for a in artifacts},
        "data_files_sha256": {n: file_sha256(config.PROCESSED_DATA_DIR / f"{n}.parquet")
                              for n in ("train", "validation")},
    }
    record = holdout.write_frozen(decisions)
    log.info("decisions frozen at %s", record["frozen_at"])


# ------------------------------------------------------------------ stage 2: test

def score_models(frozen: dict, df: pd.DataFrame) -> dict[str, np.ndarray]:
    """PDs of the final model, its uncalibrated form and the comparison models."""
    d = frozen["decisions"]
    out = {}
    paths = {"final_model": "final_model.joblib"}
    if d["calibration"]["strategy"] != "none":
        paths["candidate_uncalibrated"] = "candidate_model.joblib"
    for name, rel in (paths | d["comparison_models"]).items():
        pipe = load_model(config.MODEL_DIR / rel)
        inner = getattr(pipe, "pipeline", pipe)
        features = list(inner.named_steps["preprocess"].feature_names_in_)
        out[name] = predict_pd(pipe, df[features])
    return out


def compare_models(y, scores: dict[str, np.ndarray], split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metrics with CIs per model, and paired differences from the final model."""
    draws = {n: bootstrap_draws(y, p, N_BOOT, SEED) for n, p in scores.items()}
    points = {n: point_metrics(y, p) for n, p in scores.items()}
    rows, diffs = [], []
    for name, q in scores.items():
        row = {"split": split, "model": name, "loans": len(y)}
        for m, v in points[name].items():
            row[m] = v
            row[f"{m}_ci_low"], row[f"{m}_ci_high"] = percentile_ci(draws[name][m])
        row["mean_predicted"], row["observed_rate"] = float(q.mean()), float(np.mean(y))
        rows.append(row)
        if name != "final_model":
            for m in points[name]:
                low, high = percentile_ci(draws["final_model"][m] - draws[name][m])
                diffs.append({"split": split, "model": name, "metric": m,
                              "final_minus_model": points["final_model"][m] - points[name][m],
                              "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def stage_test() -> None:
    frozen = holdout.read_frozen()
    d = frozen["decisions"]
    threshold = d["threshold"]["value"]
    test = holdout.load_test_split()
    y = test[TARGET].astype(int).to_numpy()
    log.info("test split read: %s loans", f"{len(test):,}")
    scores = score_models(frozen, test)
    p = scores["final_model"]

    rows = []
    for name, t in (("frozen", threshold), ("phase6_rank", d["threshold"]["phase6_rank_threshold"]),
                    ("0.5", 0.5)):
        m = full_metrics(y, p, t)
        for k, (lo, hi) in threshold_cis(m["tn"], m["fp"], m["fn"], m["tp"], seed=SEED).items():
            m[f"{k}_ci_low"], m[f"{k}_ci_high"] = lo, hi
        rows.append({"split": "test", "threshold_name": name, "loans": len(y), **m})
    metrics = pd.DataFrame(rows)

    validation = load_split("validation")
    y_val = validation[TARGET].astype(int).to_numpy()
    val_scores = score_models(frozen, validation)
    strategy = d["calibration"]["strategy"]
    if strategy != "none":  # cross-fitted, so validation is not scored by its own calibrator
        val_scores["final_model"] = cal.cross_fitted(strategy, val_scores["candidate_uncalibrated"],
                                                     y_val, seed=SEED)
    comp, diff = zip(*(compare_models(yy, s, n) for n, yy, s in (
        ("validation", y_val, val_scores), ("test", y, scores))))
    write(pd.concat(comp), OUT, "model_comparison")
    write(pd.concat(diff), OUT, "model_differences")
    ref = []  # LendingClub's own sub-grade and rate, as rankings only
    for n, df_, yy in (("validation", validation, y_val), ("test", test, y)):
        for col in ("sub_grade_num", "int_rate"):
            r = bootstrap_draws(yy, df_[col].to_numpy(), N_BOOT, SEED)["roc_auc"]
            lo, hi = percentile_ci(r)
            ref.append({"split": n, "score": col, "ci_low": lo, "ci_high": hi,
                        "roc_auc": point_metrics(yy, df_[col].to_numpy())["roc_auc"]})
    write(pd.DataFrame(ref), OUT, "lendingclub_score_auc")
    log.info("model comparison done")

    # calibration
    cal_rows = [{"split": s, "model": n, **cal.calibration_fit(yy, q),
                 "ece": cal.expected_calibration_error(yy, q),
                 "mean_predicted": float(q.mean()), "observed_rate": float(yy.mean())}
                for s, yy, sc in (("validation", y_val, val_scores), ("test", y, scores))
                for n, q in sc.items()]
    write(pd.DataFrame(cal_rows), OUT, "calibration_summary")
    write(pd.concat([cal.reliability_table(y, q).assign(model=n) for n, q in scores.items()
                     if not n.startswith("dummy")]), OUT, "test_reliability")
    write(cal.pd_band_table(y, p), OUT, "test_pd_bands")

    # threshold scenarios at the frozen threshold (not re-optimized)
    amount = test["loan_amnt"].to_numpy()
    write(pd.DataFrame([{"scenario": s.name, **thresholds.scenario_cost(y, p, amount, threshold, s),
                         "cost_flag_none": thresholds.scenario_cost(y, p, amount, np.inf, s)["total_cost"],
                         "cost_flag_all": thresholds.scenario_cost(y, p, amount, -np.inf, s)["total_cost"]}
                        for s in thresholds.SCENARIOS]), OUT, "test_scenarios")

    write(segments.segment_performance(test, p, threshold), OUT, "test_segments")
    log.info("segments done")

    # drift, against 36-month training loans (validation and test hold no other term)
    train = load_split("train")
    train36 = train[train["term_months"] == 36]
    features = sidecar("candidate_model")["input_features"]
    drift = segments.feature_drift(train36, {"validation": validation, "test": test}, features)
    p_train36 = score_models({"decisions": {**d, "comparison_models": {}}}, train36)["final_model"]
    drift = pd.concat([pd.DataFrame([{"feature": "final_model_pd",
                                      "psi_validation": segments.psi(p_train36, val_scores["final_model"]),
                                      "psi_test": segments.psi(p_train36, p)}]), drift])
    write(drift, OUT, "drift_psi")

    PRED.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": test["id"], TARGET: y, **scores}).to_parquet(
        PRED / "test_predictions.parquet", index=False)
    pd.DataFrame({"id": validation["id"], TARGET: y_val, **val_scores}).to_parquet(
        PRED / "validation_predictions.parquet", index=False)
    write(metrics, OUT, "test_metrics")  # written last: its presence locks the frozen decisions
    (OUT / "manifest.json").write_text(json.dumps({
        "frozen_at": frozen["frozen_at"],
        "test_loans": len(y), "test_defaults": int(y.sum()),
        "test_file_sha256": file_sha256(config.PROCESSED_DATA_DIR / "test.parquet"),
        "environment": environment_info()}, indent=2), encoding="utf-8")
    log.info("test metrics written")


# ------------------------------------------------------------------ stage 3: explain

def stage_explain() -> None:
    frozen = holdout.read_frozen()
    holdout.verify_artifacts(frozen)
    validation, train = load_split("validation"), load_split("train")
    background = train.sample(BACKGROUND, random_state=SEED)
    sample = validation.sample(SHAP_SAMPLE, random_state=SEED)
    y = sample[TARGET].astype(int).to_numpy()
    final = load_model(config.MODEL_DIR / "final_model.joblib")
    models = {"full": final,
              "independent": load_model(config.MODEL_DIR / "candidate_model_independent.joblib")}
    checks, explained = [], {}
    for name, pipe in models.items():
        ex = sv.explain(pipe, sample, background if sv.is_linear(pipe) else None)
        explained[name] = ex
        write(ex.importance().rename_axis("feature").reset_index(), EXP, f"shap_importance_{name}")
        write(imp.concept_shap(ex), EXP, f"shap_concepts_{name}")
        checks.append({"check": f"additivity error ({name})", "value": ex.additivity_error()})
        log.info("SHAP %s: %s", name, checks[-1])
        perm = imp.permutation_importance(pipe, sample[list(ex.values.columns)], y, imp.CONCEPTS,
                                          seed=SEED)
        write(perm.assign(baseline_auc=perm.attrs["baseline_auc"]), EXP, f"permutation_concepts_{name}")
        log.info("permutation %s done", name)

    ex = explained["full"]
    write(sv.direction_table(ex), EXP, "shap_direction")
    write(pd.concat([sv.category_table(ex, c).assign(feature=c) for c in ex.values
                     if not pd.api.types.is_numeric_dtype(ex.data[c])]), EXP, "shap_categories")

    # comparison with model-specific importances, per input feature
    comparison = ex.importance().to_frame()
    try:
        comparison["gain_share"] = imp.gain_importance(final)
    except TypeError:
        log.info("no gain importance for this model")
    singles = {f: (f,) for f in ex.values.columns}
    perm = imp.permutation_importance(final, sample[list(ex.values.columns)], y, singles,
                                      n_repeats=1, seed=SEED)
    comparison["permutation_auc_drop"] = perm.set_index("name")["auc_drop"]
    logreg = load_model(config.MODEL_DIR / "phase6" / "logreg__full__all__none.joblib")
    comparison["logreg_mean_abs_shap"] = sv.explain(logreg, sample, background).importance()
    ranks = comparison.rank(ascending=False, method="min").astype(int).add_suffix("_rank")
    write(comparison.join(ranks).rename_axis("feature").reset_index(), EXP, "importance_comparison")
    write(comparison.corr("spearman").rename_axis("measure").reset_index(), EXP,
          "importance_rank_correlation")

    # stability: another reference distribution, and the test period (features only)
    n, linear = 1000, sv.is_linear(final)
    if not linear:
        other = sv.explain(final, sample.head(n), background)
        checks.append({"check": "rank correlation, path-dependent vs training background",
                       "value": other.importance().corr(
                           sv.Explanation(ex.values.head(n), 0, ex.output[:n], ex.data.head(n),
                                          ex.space).importance(), method="spearman")})
    test_x = holdout.load_test_split().drop(columns=TARGET).sample(SHAP_SAMPLE, random_state=SEED)
    test_ex = sv.explain(final, test_x, background if linear else None)
    checks.append({"check": "rank correlation, validation vs test loans",
                   "value": test_ex.importance().corr(ex.importance(), method="spearman")})
    write(pd.DataFrame(checks), EXP, "shap_checks")

    (EXP / "manifest.json").write_text(json.dumps({
        "model": frozen["decisions"]["model"]["config_id"], "output_space": ex.space,
        "base_value": ex.base_value, "sample": f"{SHAP_SAMPLE} random validation loans",
        "background": f"{BACKGROUND} random training loans", "seed": SEED,
        "environment": environment_info()}, indent=2), encoding="utf-8")


def stage_profiles() -> None:
    """Explain the app's three invented borrowers. No loan from the data is shown one by one."""
    holdout.verify_artifacts(holdout.read_frozen())
    final = load_model(config.MODEL_DIR / "final_model.joblib")
    rows = []
    for name, inputs in zip(("low", "moderate", "high"), borrower.PROFILES.values()):
        s = scoring.score(final, inputs)
        t = s.contributions
        rows.append(t.assign(profile=name, predicted_pd=s.probability, base_value=s.base_log_odds,
                             model_output=s.log_odds,
                             value=t["value"].map(lambda v: f"{v:.6g}" if isinstance(v, (float, int, np.number))
                                                  else str(v))))
    write(pd.concat(rows), EXP, "local_profiles")


STAGES = {"freeze": stage_freeze, "test": stage_test, "explain": stage_explain,
          "profiles": stage_profiles}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    args = parser.parse_args()
    config.LOG_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(config.LOG_DIR / "evaluate_model.log", encoding="utf-8")])
    for name in STAGES if args.stage == "all" else [args.stage]:
        start = time.perf_counter()
        STAGES[name]()
        log.info("stage %s finished in %.0fs", name, time.perf_counter() - start)
    return 0


if __name__ == "__main__":
    sys.exit(main())
