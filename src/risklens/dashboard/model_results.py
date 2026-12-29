"""Load the verified Phase 7 results into the ``model_*`` tables for Power BI.

Nothing is recomputed from the model: predictions come from the stored Phase 7
file and metrics from the committed Phase 7 tables. Before writing, the frozen
artifact hashes are checked and the metrics are recomputed from the stored
predictions; any disagreement stops the load.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
from sqlalchemy import Engine, text

from risklens import config
from risklens.db import quote_ident
from risklens.evaluation.holdout import EVALUATION_DIR, TEST_WINDOW, read_frozen, verify_artifacts
from risklens.evaluation.metrics import full_metrics

EXPLAINABILITY_DIR = config.PROJECT_ROOT / "reports" / "explainability"
PREDICTIONS = config.MODEL_DIR / "phase7" / "test_predictions.parquet"
FINAL = "final_model"

#: Comparison models in display order: Phase 7 name -> dashboard label.
MODEL_LABELS = {
    FINAL: "XGBoost, calibrated (final)",
    "logreg_baseline__full__all__none": "Logistic regression",
    "candidate_model_independent": "XGBoost without grade and rate",
    "logreg_baseline__independent__all__none": "Logistic regression without grade and rate",
    "dummy__full__all__none": "No-skill baseline",
}
#: Models drawn as curves (three lines at most, so the chart stays readable).
CURVE_MODELS = {FINAL: "Final model", "logreg_baseline__full__all__none": "Logistic regression"}
NO_SKILL = "No skill"

FEATURE_LABELS = {
    "sub_grade_num": "LendingClub sub-grade", "acc_open_past_24mths": "Accounts opened, last 24 months",
    "annual_inc": "Annual income", "int_rate": "Interest rate", "loan_to_income": "Loan-to-income ratio",
    "dti_incl_loan": "Debt-to-income including loan", "home_ownership": "Home ownership",
    "term_months": "Loan term", "fico_score": "FICO score",
    "mo_sin_old_rev_tl_op": "Age of oldest revolving account",
    "mths_since_recent_bc": "Months since newest bank card",
    "emp_length_years": "Employment length", "loan_amnt": "Loan amount",
}


def _curve_frame(curve: str, series: str, order: int, x, y) -> pd.DataFrame:
    return pd.DataFrame({"curve": curve, "series": series, "series_order": order,
                         "x": np.asarray(x, dtype="float64"), "y": np.asarray(y, dtype="float64")})


def roc_points(y, p, grid: np.ndarray) -> np.ndarray:
    """True-positive rate at each false-positive rate on the grid (linear, as in ROC-AUC)."""
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
    out = np.interp(grid, fpr, tpr)
    out[grid == 0] = tpr[fpr == 0].max()
    return out


def pr_points(y, p, grid: np.ndarray) -> np.ndarray:
    """Precision at the highest threshold whose recall reaches each grid value."""
    precision, recall, _ = precision_recall_curve(y, p)
    precision, recall = precision[::-1][1:], recall[::-1][1:]  # recall ascending, no (0, 1) end
    return precision[np.searchsorted(recall, grid - 1e-12, side="left").clip(max=len(recall) - 1)]


def build_curves(pred: pd.DataFrame, reliability: pd.DataFrame) -> pd.DataFrame:
    """ROC and PR curves on a 1% grid plus calibration by PD decile, in long form."""
    y = pred["default"].to_numpy()
    grid = np.round(np.arange(0, 101) / 100, 2)
    frames = []
    for i, (model, label) in enumerate(CURVE_MODELS.items(), 1):
        frames.append(_curve_frame("roc", label, i, grid, roc_points(y, pred[model], grid)))
        frames.append(_curve_frame("pr", label, i, grid[1:], pr_points(y, pred[model], grid[1:])))
    frames.append(_curve_frame("roc", NO_SKILL, 3, grid, grid))
    frames.append(_curve_frame("pr", NO_SKILL, 3, grid[1:], np.full(len(grid) - 1, y.mean())))
    r = reliability[reliability["model"] == FINAL]
    frames.append(_curve_frame("calibration", "Observed default rate", 1, r["mean_predicted"],
                               r["observed_rate"]))
    frames.append(_curve_frame("calibration", "Perfect calibration", 2, r["mean_predicted"],
                               r["mean_predicted"]))
    return pd.concat(frames, ignore_index=True)


def build_comparison(comparison: pd.DataFrame) -> pd.DataFrame:
    by = comparison.set_index(["split", "model"])
    rows = []
    for order, (model, label) in enumerate(MODEL_LABELS.items(), 1):
        t = by.loc[("test", model)]
        rows.append({"model_order": order, "model_label": label,
                     "validation_roc_auc": by.loc[("validation", model), "roc_auc"],
                     "test_roc_auc": t["roc_auc"], "test_roc_auc_ci_low": t["roc_auc_ci_low"],
                     "test_roc_auc_ci_high": t["roc_auc_ci_high"], "test_pr_auc": t["pr_auc"],
                     "test_ks": t["ks"], "test_log_loss": t["log_loss"], "test_brier": t["brier"]})
    return pd.DataFrame(rows)


def build_importance(shap: pd.DataFrame) -> pd.DataFrame:
    out = shap.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    label = out["feature"].map(FEATURE_LABELS)
    return pd.DataFrame({"importance_rank": out.index + 1, "feature": out["feature"],
                         "feature_label": label.fillna(out["feature"]),
                         "mean_abs_shap": out["mean_abs_shap"],
                         "shap_share": out["mean_abs_shap"] / out["mean_abs_shap"].sum()})


def load_phase7() -> dict[str, pd.DataFrame]:
    """Every ``model_*`` table, after checking hashes and metric agreement."""
    frozen = read_frozen()
    verify_artifacts(frozen)
    decisions = frozen["decisions"]
    threshold = decisions["threshold"]["value"]
    pred = pd.read_parquet(PREDICTIONS)
    metrics = pd.read_csv(EVALUATION_DIR / "test_metrics.csv").set_index("threshold_name")
    reported = metrics.loc["frozen"]
    recomputed = full_metrics(pred["default"].to_numpy(), pred[FINAL].to_numpy(), threshold)
    for key in ("roc_auc", "pr_auc", "log_loss", "brier", "ks", "precision", "recall", "f1",
                "tn", "fp", "fn", "tp"):
        if not np.isclose(recomputed[key], reported[key], rtol=0, atol=1e-9):
            raise ValueError(f"stored predictions do not reproduce Phase 7 {key}: "
                             f"{recomputed[key]} vs {reported[key]}")
    comparison = pd.read_csv(EVALUATION_DIR / "model_comparison.csv")
    final = comparison.set_index(["split", "model"]).loc[("test", FINAL)]
    info = pd.DataFrame([{
        "model_label": MODEL_LABELS[FINAL], "pd_threshold": threshold, "test_loans": len(pred),
        "test_first_month": TEST_WINDOW[0].date(), "test_last_month": TEST_WINDOW[1].date(),
        "roc_auc": reported["roc_auc"], "roc_auc_ci_low": final["roc_auc_ci_low"],
        "roc_auc_ci_high": final["roc_auc_ci_high"], "pr_auc": reported["pr_auc"],
        "ks": reported["ks"], "log_loss": reported["log_loss"], "brier": reported["brier"],
        "model_sha256": decisions["artifacts_sha256"]["final_model.joblib"]}])
    return {
        "model_test_score": pred.rename(columns={"id": "loan_id", FINAL: "predicted_pd",
                                                 "default": "default_flag"})[
            ["loan_id", "predicted_pd", "default_flag"]],
        "model_info": info,
        "model_comparison": build_comparison(comparison),
        "model_curve": build_curves(pred, pd.read_csv(EVALUATION_DIR / "test_reliability.csv")),
        "model_feature_importance": build_importance(
            pd.read_csv(EXPLAINABILITY_DIR / "shap_importance_full.csv")),
    }


def write_tables(engine: Engine, tables: dict[str, pd.DataFrame], schema: str) -> dict[str, int]:
    """Replace the contents of every table in one transaction; returns row counts."""
    with engine.begin() as conn:
        for name, df in tables.items():
            conn.execute(text(f"TRUNCATE {quote_ident(engine, schema)}.{quote_ident(engine, name)}"))
            df.to_sql(name, conn, schema=schema, if_exists="append", index=False, chunksize=10_000,
                      method="multi" if len(df) < 10_000 else None)
    return {name: len(df) for name, df in tables.items()}
