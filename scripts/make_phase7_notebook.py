"""Generate notebooks/07_model_evaluation_explainability.ipynb.

The notebook makes no decisions: it reads the outputs of
``scripts/evaluate_model.py``, recomputes the test metrics from the saved final
model to verify them, and saves the p7_* figures. Execute with
    jupyter nbconvert --to notebook --execute --inplace notebooks/07_model_evaluation_explainability.ipynb
"""

from __future__ import annotations

import nbformat as nbf

from risklens import config

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Phase 7: Final Model Evaluation and SHAP Explainability

**Goal.** Measure the frozen Phase 6 candidate once on the untouched chronological test split, check its probabilities,
study classification thresholds, and explain its predictions.

**Order of work.** Calibration strategy, threshold and comparison models were decided on validation data and written to
`reports/evaluation/frozen_decisions.json` **before** the test split was read. `risklens.evaluation.holdout` refuses to
load the test file without that record, checks the SHA-256 of every frozen model file, and refuses to change a decision
once test results exist. No model is trained in this phase.

**Populations.** Validation: loans issued 2015-01 to 2015-04. Test: 2015-05 to 2015-09. Both are 36-month loans from the
eligible mature cohort (final outcome known). Every default rate below uses one of these two populations as denominator.

**This is an educational risk-modelling exercise.** It is not an automated lending decision system, and nothing here is
a claim of regulatory compliance or production readiness."""),
    code("""import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="IProgress not found")
warnings.filterwarnings("ignore", message="All-NaN slice")  # beeswarm: categorical inputs have no numeric colour

from risklens import config
from risklens.evaluation import holdout, plots
from risklens.evaluation.metrics import full_metrics
from risklens.explainability import plots as xplots
from risklens.explainability import shap_values as sv
from risklens.modeling.data import load_split
from risklens.modeling.persistence import load_model
from risklens.modeling.training import predict_pd

plots.use_style()
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 140)
EVAL = config.PROJECT_ROOT / "reports" / "evaluation"
EXP = config.PROJECT_ROOT / "reports" / "explainability"
FIG = config.PROJECT_ROOT / "reports" / "figures"


def table(name, folder=EVAL):
    return pd.read_csv(folder / f"{name}.csv")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white")


frozen = holdout.read_frozen()
decisions = frozen["decisions"]
threshold = decisions["threshold"]["value"]
print("frozen at", frozen["frozen_at"])
print("model      ", decisions["model"]["config_id"], decisions["model"]["hyperparameters"])
print("calibration", decisions["calibration"]["strategy"], "-", decisions["calibration"]["reason"])
print("threshold  ", threshold, "|", decisions["threshold"]["rule"])"""),
    md("""## 1. Phase 6 verification

Every saved Phase 6 model is reloaded (its file hash must match) and re-scored on validation. The metrics must equal
the reported ones."""),
    code("""verification = table("phase6_verification")
assert verification.reproduced.all()
verification.style.format({"roc_auc": "{:.4f}", "log_loss": "{:.4f}", "max_abs_metric_difference": "{:.1e}"})"""),
    md("""## 2. Probability calibration (validation only)

Calibrators are fitted on loans issued 2015-01 to 02 and assessed on 2015-03 to 04. A calibrator is adopted only if it
lowers the out-of-time log loss with a paired 95% confidence interval entirely below zero and does not raise the Brier
score. Intercept 0 and slope 1 are ideal; a positive intercept means that PDs are too low."""),
    code("""a = table("calibration_assessment")
a[["calibrator", "chosen", "assessment_loans", "log_loss", "log_loss_change", "log_loss_change_ci_low",
   "log_loss_change_ci_high", "brier", "brier_change", "ece", "mean_predicted", "observed_rate",
   "calibration_intercept", "calibration_slope", "calibration_slope_ci_low", "calibration_slope_ci_high"]].style.format(
    {"assessment_loans": "{:,}", "mean_predicted": "{:.2%}", "observed_rate": "{:.2%}", "log_loss_change": "{:+.6f}",
     "log_loss_change_ci_low": "{:+.6f}", "log_loss_change_ci_high": "{:+.6f}", "brier_change": "{:+.6f}"}, precision=4)"""),
    code("""r = table("calibration_assessment_reliability")
labels = {"none": ("Uncalibrated", plots.BLUE, "-"), "platt": ("Platt scaling", plots.ORANGE, "-"),
          "isotonic": ("Isotonic regression", plots.AQUA, "-")}
fig = plots.reliability_figure([(f"{labels[n][0]}", {labels[n][0]: (r[r.calibrator == n], *labels[n][1:])})
                                for n in labels], top=0.4)
fig.suptitle("Reliability on the later validation months (calibrators fitted on the earlier ones; 95% CIs)",
             fontweight="bold", y=1.03)
save(fig, "p7_05_calibration_methods")"""),
    md("""### Class weighting and undersampling distort probabilities

Both strategies show the model far more defaults than exist, so its PDs estimate the wrong base rate. The distortion is
known, so dividing the odds by the training weight (*prior correction*) removes most of it without any data. Platt and
isotonic versions are cross-fitted."""),
    code("""imb = table("imbalance_calibration")
MODEL_LABELS = {"logreg": "Logistic", "tree": "Decision tree", "forest": "Random forest", "xgboost": "XGBoost"}
fig = plots.imbalance_figure(imb, MODEL_LABELS)
save(fig, "p7_06_imbalance_distortion")
imb.set_index(["model", "imbalance", "version"])[["roc_auc", "log_loss", "brier", "mean_predicted", "observed_rate",
    "ece", "calibration_intercept", "calibration_slope"]].style.format(
    {"mean_predicted": "{:.2%}", "observed_rate": "{:.2%}"}, precision=4)"""),
    md("""## 3. Classification threshold (validation only)

A loan is *flagged* when its PD is at or above the threshold. The costs are **round illustrative assumptions**, not
estimates from LendingClub cash flows: a missed default loses a share of the loan amount, and flagging a good loan
forgoes its net margin. The frozen threshold is the grid value with the lowest base-case cost."""),
    code("""thr, scen = table("threshold_table"), table("threshold_scenarios")
fig = plots.threshold_figure(thr, scen, threshold)
save(fig, "p7_07_threshold_performance")
display(scen.drop(columns="description").style.format(
    {c: "{:.2%}" for c in scen.columns if c not in ("scenario", "description")}).hide(axis="index"))
show = thr[thr.threshold.round(3).isin([0.05, 0.10, 0.15, round(threshold, 3), 0.20, 0.25, 0.30, 0.40, 0.50])]
show[["threshold", "flagged_share", "precision", "recall", "specificity", "false_positive_rate", "f1", "accuracy", "tp",
      "fp", "fn", "tn", "cost_mild", "cost_base", "cost_severe"]].style.format(
    {"tp": "{:,}", "fp": "{:,}", "fn": "{:,}", "tn": "{:,}"} |
    {c: "{:.2%}" for c in ("threshold", "flagged_share", "precision", "recall", "specificity", "false_positive_rate",
                           "f1", "accuracy", "cost_mild", "cost_base", "cost_severe")}).hide(axis="index")"""),
    md("""## 4. Final test evaluation

The test metrics are recomputed here from the saved model and must equal those in `reports/evaluation/`."""),
    code("""test = holdout.load_test_split()
y = test["default"].astype(int).to_numpy()
final = load_model(config.MODEL_DIR / "final_model.joblib")
features = list(final.named_steps["preprocess"].feature_names_in_)
p = predict_pd(final, test[features])
reported = table("test_metrics").set_index("threshold_name")
check = full_metrics(y, p, threshold)
assert max(abs(v - reported.loc["frozen", k]) for k, v in check.items()) < 1e-9
print(f"{len(y):,} test loans, {y.sum():,} defaults ({y.mean():.2%}); reported test metrics reproduced")

names = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "log_loss", "brier", "ks", "specificity",
         "false_positive_rate", "flagged_share", "mean_predicted", "observed_rate", "tn", "fp", "fn", "tp"]
val_metrics = table("validation_metrics").set_index("threshold_name")
pd.DataFrame({"validation, frozen threshold": val_metrics.loc["frozen", names],
              "test, frozen threshold": reported.loc["frozen", names],
              "test, Phase 6 rank threshold": reported.loc["phase6_rank", names],
              "test, 0.5 (reference)": reported.loc["0.5", names]}).astype(float).style.format(precision=4)"""),
    code("""comparison, differences = table("model_comparison"), table("model_differences")
fig = plots.split_comparison_figure(comparison)
save(fig, "p7_11_validation_vs_test")
cols = ["roc_auc", "roc_auc_ci_low", "roc_auc_ci_high", "pr_auc", "ks", "log_loss", "brier", "mean_predicted",
        "observed_rate"]
display(comparison.set_index(["split", "model"])[cols].style.format(precision=4))
print("Paired differences on the test split: final model minus comparison model")
differences[(differences.split == "test")].style.format(
    {"final_minus_model": "{:+.4f}", "ci_low": "{:+.4f}", "ci_high": "{:+.4f}"}).hide(axis="index")"""),
    md("""LendingClub's own sub-grade and interest rate, used only as rankings, give a reference for how much the model adds
to the lender's assessment."""),
    code("""table("lendingclub_score_auc").style.format(precision=4).hide(axis="index")"""),
    code("""preds = pd.read_parquet(config.MODEL_DIR / "phase7" / "test_predictions.parquet")
assert (preds["id"].to_numpy() == test["id"].to_numpy()).all()
scores = {c: preds[c].to_numpy() for c in preds.columns if c not in ("id", "default")}
T = comparison[comparison.split == "test"].set_index("model")
save(plots.roc_figure(y, scores, T.roc_auc, threshold), "p7_01_roc_curve")
save(plots.pr_figure(y, scores, T.pr_auc, threshold), "p7_02_precision_recall_curve")
plt.show()"""),
    code("""fig = plots.confusion_figure([("Validation", val_metrics.loc["frozen"]), ("Test", reported.loc["frozen"])])
save(fig, "p7_03_confusion_matrix")
fig = plots.distribution_figure(y, p, threshold)
save(fig, "p7_08_pd_distribution")"""),
    md("""### Calibration on the test split"""),
    code("""rel = table("test_reliability")
panels = [("Final model: validation and test", {
    "Validation": (table("validation_reliability"), plots.NEUTRAL, "-"),
    "Test": (rel[rel.model == "final_model"], plots.BLUE, "-")}),
    ("Comparison models, test", {plots.MODEL_STYLE[n][0]: (rel[rel.model == n], *plots.MODEL_STYLE[n][1:])
                                 for n in plots.MODEL_STYLE if n in set(rel.model) and n != "candidate_uncalibrated"})]
fig = plots.reliability_figure(panels, top=0.4)
save(fig, "p7_04_calibration_curve")
table("calibration_summary").style.format(precision=4).hide(axis="index")"""),
    code("""bands_val, bands_test = table("validation_pd_bands"), table("test_pd_bands")
fig = plots.band_figure(bands_test, bands_val)
save(fig, "p7_09_default_rate_by_risk_band")
bands_test.style.format({"loans": "{:,}", "defaults": "{:,}", "gap": "{:+.2%}"} |
    {c: "{:.2%}" for c in ("mean_predicted", "observed_rate", "observed_ci_low", "observed_ci_high")}).hide(axis="index")"""),
    code("""table("test_scenarios").style.format({c: "{:.2%}" for c in table("test_scenarios").columns[1:]}).hide(axis="index")"""),
    md("""## 5. Performance by borrower segment

Segments are the fixed Phase 4 business bands. AUC inside a segment is normally below the overall AUC, because the
segment variable is itself a risk factor and is held nearly constant. Metrics need at least 100 defaults. Differences
between segments are associations, not causes."""),
    code("""seg_val, seg = table("validation_segments"), table("test_segments")
fig = plots.segment_figure(seg, T.loc["final_model", "roc_auc"])
save(fig, "p7_10_segment_performance")"""),
    code("""view = ["dimension", "segment", "loans", "defaults", "default_rate", "mean_predicted", "calibration_gap", "roc_auc",
        "roc_auc_ci_low", "roc_auc_ci_high", "ks", "brier", "calibration_intercept", "calibration_slope", "recall",
        "false_positive_rate"]
seg[view].style.format({"loans": "{:,}", "defaults": "{:,}", "default_rate": "{:.2%}", "mean_predicted": "{:.2%}",
                        "calibration_gap": "{:+.2%}", "recall": "{:.1%}", "false_positive_rate": "{:.1%}"},
                       precision=3, na_rep="").hide(axis="index")"""),
    code("""fig = plots.month_figure(seg_val, seg)
save(fig, "p7_12_performance_by_month")"""),
    md("""### Input and score drift

Population stability index (PSI) against 36-month training loans. Rule of thumb: below 0.1 stable, 0.1 to 0.25 moderate,
above 0.25 large. `psi_*` counts missing values as a bin. Many credit-bureau fields were not collected before 2012, so
they score high for that reason alone; `psi_recorded_*` compares recorded values only."""),
    code("""drift = table("drift_psi")
score = drift[drift.feature == "final_model_pd"].iloc[0]
print(f"score PSI: validation {score.psi_validation:.4f}, test {score.psi_test:.4f}")
inputs = drift[drift.feature != "final_model_pd"]
print(f"inputs with test PSI of at least 0.1: {(inputs.psi_test >= 0.1).sum()} with missing as a bin, "
      f"{(inputs.psi_recorded_test >= 0.1).sum()} on recorded values")
inputs.sort_values("psi_recorded_test", ascending=False).head(12).style.format(precision=3).hide(axis="index")"""),
    md("""## 6. SHAP explanations

SHAP splits each prediction into additive contributions, measured in log-odds from the average training prediction. The
encoded columns of one input (one-hot levels, missing indicator) are summed, so each input has one value per loan. The
sample is 20,000 random validation loans.

**These are explanations of the model, not causal effects.** A feature can matter because it stands in for something
else, and changing it for a borrower would not change their risk by the SHAP amount."""),
    code("""manifest = json.loads((EXP / "manifest.json").read_text(encoding="utf-8"))
sample_size = int(manifest["sample"].split()[0])
validation = load_split("validation")
sample = validation.sample(sample_size, random_state=manifest["seed"])
background = load_split("train").sample(int(manifest["background"].split()[0]), random_state=manifest["seed"])
ex = sv.explain(final, sample, background if sv.is_linear(final) else None)
saved = table("shap_importance_full", EXP).set_index("feature").mean_abs_shap
assert np.allclose(ex.importance().reindex(saved.index), saved, atol=1e-6)
print("additivity error:", ex.additivity_error(), "| base value", round(ex.base_value, 4), ex.space)
display(table("shap_checks", EXP))
fig = xplots.bar_figure(ex.importance(), ex.space)
save(fig, "p7_13_shap_importance")"""),
    code("""fig = xplots.beeswarm_figure(ex)
save(fig, "p7_14_shap_beeswarm")"""),
    code("""FEATURES = {"int_rate": "Interest rate", "sub_grade_num": "LendingClub sub-grade (1 = A1)", "dti": "Debt-to-income ratio",
            "annual_inc": "Annual income ($)", "loan_to_income": "Loan-to-income ratio", "fico_score": "FICO score",
            "revol_util": "Revolving utilization", "credit_history_months": "Credit history (months)",
            "acc_open_past_24mths": "Accounts opened, 24 months", "delinq_2yrs": "Delinquencies, 2 years",
            "loan_amnt": "Loan amount ($)", "emp_length_years": "Employment length (years)"}
fig = xplots.dependence_figure(ex, {k: v for k, v in FEATURES.items() if k in ex.values})
save(fig, "p7_15_shap_dependence")"""),
    code("""table("shap_direction", EXP).merge(saved.reset_index(), on="feature").sort_values(
    "mean_abs_shap", ascending=False).head(20).style.format(precision=3).hide(axis="index")"""),
    code("""cat = table("shap_categories", EXP)
cat[cat.feature == "purpose"].style.format({"loans": "{:,}", "mean_shap": "{:+.3f}"}).hide(axis="index")"""),
    md("""### Three fictional borrowers

The invented example borrowers of the Streamlit app, scored by the final model. No single loan from the data is shown."""),
    code("""profiles = table("local_profiles", EXP)
for i, (name, title) in enumerate((("low", "Fictional low-risk borrower"), ("moderate", "Fictional moderate-risk borrower"),
                                   ("high", "Fictional high-risk borrower"))):
    q = profiles[profiles.profile == name]
    fig = xplots.waterfall_figure(q, f"{title}: final predicted PD {q.predicted_pd.iloc[0]:.1%}", ex.space)
    save(fig, f"p7_{16 + i}_waterfall_{name}_risk")"""),
    md("""## 7. Feature importance compared across methods

* **SHAP**: average size of a feature's contribution to predictions.
* **Gain**: share of the training-loss reduction from splits on the feature (XGBoost only).
* **Permutation**: fall in ROC-AUC when the values are shuffled across loans.
* **Logistic SHAP**: size of the standardized effect in the tuned logistic regression."""),
    code("""imp = table("importance_comparison", EXP)
display(imp.head(20).style.format(precision=4).hide(axis="index"))
table("importance_rank_correlation", EXP).style.format(precision=3).hide(axis="index")"""),
    md("""Correlated inputs share credit, so single-feature rankings understate themes measured by several fields. The next
figure scores each theme jointly, for the full model and for the model without LendingClub's grade and rate."""),
    code("""sf, si = table("shap_concepts_full", EXP), table("shap_concepts_independent", EXP)
pf, pi = table("permutation_concepts_full", EXP), table("permutation_concepts_independent", EXP)
fig = xplots.concept_figure(sf, si, pf, pi)
save(fig, "p7_19_risk_factor_groups")
groups = (sf.set_index("concept")[["mean_abs_shap", "share"]].add_suffix("_full")
          .join(si.set_index("concept")[["mean_abs_shap", "share"]].add_suffix("_independent"), how="outer")
          .join(pf.set_index("name").auc_drop.rename("auc_drop_full"))
          .join(pi.set_index("name").auc_drop.rename("auc_drop_independent")))
groups.sort_values("mean_abs_shap_full", ascending=False).style.format(precision=4, na_rep="")"""),
    md("""## 8. Limitations

* **36-month loans only.** No 60-month loan issued after 2013-09 had matured, so neither validation nor test contains one.
  Nothing here supports the model's 60-month predictions.
* **Selected population.** Only loans LendingClub approved are observed. Metrics do not carry over to all applicants, and
  no reject inference is done.
* **Historical lending bias.** Grade and interest rate encode LendingClub's past decisions. State and ZIP code are
  excluded, but other inputs may still act as proxies for protected characteristics, which the data do not contain, so
  no fairness test is possible.
* **Drift.** Validation and test cover nine months of 2015. Performance in another economic climate is unknown.
* **Bootstrap intervals** cover the sampling of loans, not model uncertainty or drift.
* **Loss scenarios** use invented round costs. The threshold is illustrative."""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
path = config.PROJECT_ROOT / "notebooks" / "07_model_evaluation_explainability.ipynb"
nbf.write(nb, path)
print(f"wrote {path}")
