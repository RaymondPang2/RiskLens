"""Generate notebooks/06_model_training.ipynb.

The notebook does not retrain the tuning grid: it reads the outputs of
``scripts/train_models.py`` (reports/modeling/, models/phase6/), recomputes the
validation metrics from the saved models to verify them, refits the selected
candidate from its saved configuration, and saves the p6_* figures. Execute with
    jupyter nbconvert --to notebook --execute --inplace notebooks/06_model_training.ipynb
"""

from __future__ import annotations

import nbformat as nbf

from risklens import config

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Phase 6: Machine Learning Model Development

**Goal.** Train probability-of-default (PD) models on origination-time information, compare them on the
chronological validation split, and select a candidate for the final evaluation in Phase 7.

**Data.** The Phase 3 eligible mature cohort (final outcome known; unresolved loans are excluded, never counted as
non-defaults). Training: loans issued 2007-06 to 2014-12. Validation: 2015-01 to 2015-04 (36-month loans only).
The **test split (2015-05 to 2015-09) is not read**: `risklens.modeling.data.load_split` refuses it.

**How this notebook relates to the code.** All training runs in `scripts/train_models.py` (modules in
`src/risklens/modeling/`), so nothing here depends on running cells by hand. This notebook reads the saved results,
**recomputes every validation metric from the saved model files** (checking their SHA-256 hashes), refits the
selected candidate from its saved configuration to show that training is reproducible, and draws the figures.

**Reading the metrics.** About 15% of loans default, so a model that predicts "no default" for everyone is 85%
accurate. Models are therefore compared on discrimination (ROC-AUC, PR-AUC) and on the quality of the
probabilities (log loss, Brier score, mean predicted PD versus the observed rate), not on accuracy."""),
    code("""import json
import time

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import precision_recall_curve, roc_curve

from risklens import config
from risklens.evaluation.metrics import calibration_table, probability_metrics
from risklens.modeling import data as mdata
from risklens.modeling.models import MODEL_NAMES, SPECS, build_pipeline
from risklens.modeling.persistence import load_model
from risklens.modeling.selection import select_candidate
from risklens.modeling.training import config_id, predict_pd

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 120)

# Validated reference palette (dataviz skill), as in Phases 4-5. Categorical slots in fixed order per model;
# line style is the secondary encoding for the feature set (solid = full, dashed = independent).
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
COLORS = {"logreg": BLUE, "logreg_baseline": BLUE, "tree": ORANGE, "forest": AQUA, "xgboost": YELLOW,
          "dummy": NEUTRAL}
LABELS = {"logreg": "Logistic regression (tuned)", "logreg_baseline": "Logistic regression (baseline)",
          "tree": "Decision tree", "forest": "Random forest", "xgboost": "XGBoost", "dummy": "Dummy (prior)"}
STYLE = {"full": "-", "independent": "--"}
plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                     "figure.dpi": 110, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "legend.frameon": False, "lines.linewidth": 2})
PCT = mtick.PercentFormatter(1.0, decimals=None)
FIG_DIR = config.PROJECT_ROOT / "reports" / "figures"
REP = config.PROJECT_ROOT / "reports" / "modeling"
MOD = config.MODEL_DIR / "phase6"


def save(fig, name):
    fig.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white")


manifest = json.loads((REP / "manifest.json").read_text(encoding="utf-8"))
metrics = pd.read_csv(REP / "validation_metrics.csv")
tuning = pd.read_csv(REP / "tuning_results.csv")
folds = pd.read_csv(REP / "cv_folds.csv")
boot = pd.read_csv(REP / "bootstrap_comparisons.csv")
registry = json.loads((REP / "model_registry.json").read_text(encoding="utf-8"))
preds = pd.read_parquet(MOD / "validation_predictions.parquet")
validation = mdata.load_split("validation")
train = mdata.load_split("train")
assert (preds["id"].to_numpy() == validation["id"].to_numpy()).all()
y_val = validation["default"].astype(int).to_numpy()
M = metrics.set_index("config_id")
print("run:", manifest["environment"]["git_commit"], "| seed", manifest["plan"]["seed"],
      "| total training time", round(manifest["timings"]["total_seconds"]), "s")"""),
    md("""## 1. Data preparation

The Phase 3 datasets are reused as they are: cleaned, engineered origination-time features, chronological splits.
Each model is a two-step scikit-learn pipeline, **Phase 3 preprocessor + classifier**, so the preprocessing
(winsorizing quantiles, imputation medians, scaling, category levels) is learned from whatever data the pipeline is
fitted on: each cross-validation training fold, and then the whole training split. Validation data never influence
it."""),
    code("""sizes = pd.DataFrame(manifest["data_summaries"]).T[
    ["n_features", "train_loans", "train_defaults", "train_default_rate", "train_first_issue", "train_last_issue",
     "validation_loans", "validation_defaults", "validation_default_rate"]]
sizes.style.format({"train_loans": "{:,}", "train_defaults": "{:,}", "validation_loans": "{:,}",
                    "validation_defaults": "{:,}", "train_default_rate": "{:.2%}",
                    "validation_default_rate": "{:.2%}"})"""),
    md("""### Feature sets

* **full**: the 76 Phase 3 origination-time inputs, including LendingClub's sub-grade and interest rate.
* **independent**: the full set minus LendingClub's own risk assessment and everything derived from it. `installment`
  is the amortized payment at LendingClub's interest rate, so with loan amount and term it reveals the rate exactly;
  `installment_to_income` and `dti_incl_loan` are built from it. The dropped list is computed from the engineered-feature
  definitions (`risklens.modeling.data.lendingclub_derived`), not typed by hand.

Neither set contains `grade`, `addr_state`, `zip_code`, identifiers, the target or any of the 38 post-origination
columns; `check_feature_set` raises if one appears."""),
    code("""full, ind = mdata.make_feature_set("full"), mdata.make_feature_set("independent")
for fs in (full, ind, mdata.make_feature_set("full", "36"), mdata.make_feature_set("independent", "36")):
    mdata.check_feature_set(fs)  # leakage, identifier, target and proxy guard
print("full:", len(full.all), "features | independent:", len(ind.all), "features")
print("removed from the independent set:", sorted(set(full.all) - set(ind.all)))
consistency = mdata.check_feature_consistency(train, validation, full)
print("feature consistency, train vs validation:", consistency)"""),
    code("""imb = pd.DataFrame({"split": ["train", "validation"],
                    "loans": [len(train), len(validation)],
                    "defaults": [int(train["default"].sum()), int(validation["default"].sum())]})
imb["default_rate"] = imb.defaults / imb.loans
imb["non_defaults_per_default"] = (imb.loans - imb.defaults) / imb.defaults
term_mix = train.groupby("term_months")["default"].agg(loans="size", default_rate="mean")
display(imb.style.format({"loans": "{:,}", "defaults": "{:,}", "default_rate": "{:.2%}",
                          "non_defaults_per_default": "{:.2f}"}))
term_mix"""),
    md("""### Chronological cross-validation

Hyperparameters are tuned on the training split only, with three expanding-window folds: each fold trains on every
loan issued before a four-month block of 2014 and validates on that block (the same shape as the real
train/validation split). Random K-fold would let models learn from loans issued after the ones they are scored on."""),
    code("""folds.style.format({"train_loans": "{:,}", "validation_loans": "{:,}", "train_default_rate": "{:.2%}",
                    "validation_default_rate": "{:.2%}"})"""),
    md("""## 2. Baselines

* **Dummy classifier** (`strategy='prior'`): predicts the training default rate for every loan. ROC-AUC 0.5 by
  construction; its log loss and Brier score are the no-information benchmark.
* **Logistic regression baseline**: default scikit-learn settings (L2 penalty, alpha = 1), unweighted, no tuning.
  It is the standard scorecard form and the benchmark any complex model must beat."""),
    code("""view_cols = ["roc_auc", "pr_auc", "log_loss", "brier", "mean_predicted", "accuracy", "precision", "recall", "f1",
             "accuracy_at_0_5", "recall_at_0_5", "fit_seconds"]
fmt = {c: "{:.4f}" for c in view_cols} | {"mean_predicted": "{:.2%}", "fit_seconds": "{:.1f}"}
base_ids = [config_id("dummy", "full"), config_id("logreg_baseline", "full"),
            config_id("logreg_baseline", "independent")]
M.loc[base_ids, view_cols].style.format(fmt)"""),
    md("""**The accuracy trap.** At the default 0.5 cut-off, accuracy is about 85% for every model, including the dummy,
because almost no loan gets a predicted PD above 50% (`recall_at_0_5`). Threshold metrics in this notebook therefore
use the **rank threshold**: the score that flags the riskiest 14.44% of *training* loans (the training default rate).
It is fixed from training predictions only and is comparable across models; business-cost thresholds are Phase 7."""),
    md("""## 3. Hyperparameter tuning

`RandomizedSearchCV` on the chronological folds, selecting by mean fold ROC-AUC, with log loss, Brier and PR-AUC
recorded for every draw. Every draw, its parameters, fold scores and fit time are in
`reports/modeling/tuning_results.csv`."""),
    code("""best = tuning[tuning["rank"] == 1].copy()
param_cols = [c for c in tuning.columns if c not in {"model", "feature_set", "candidate", "seed", "rank"}
              and not c.startswith("cv_") and not c.startswith("mean_")]
best["parameters"] = best.apply(lambda r: ", ".join(f"{c}={r[c]:.4g}" if isinstance(r[c], float) else f"{c}={r[c]}"
                                                    for c in param_cols if pd.notna(r[c])), axis=1)
search_time = tuning.groupby(["model", "feature_set"]).apply(
    lambda g: (g.mean_fit_seconds + g.mean_score_seconds).sum() * 3, include_groups=False).rename("cv_fit_seconds")
best = best.merge(search_time.reset_index(), on=["model", "feature_set"])
best["draws"] = best.apply(lambda r: int(((tuning.model == r.model) & (tuning.feature_set == r.feature_set)).sum()),
                           axis=1)
best[["model", "feature_set", "draws", "cv_roc_auc", "cv_roc_auc_std", "cv_log_loss", "cv_brier", "cv_pr_auc",
      "mean_fit_seconds", "cv_fit_seconds", "parameters"]].style.format(
    {"cv_roc_auc": "{:.4f}", "cv_roc_auc_std": "{:.4f}", "cv_log_loss": "{:.4f}", "cv_brier": "{:.4f}",
     "cv_pr_auc": "{:.4f}", "mean_fit_seconds": "{:.1f}", "cv_fit_seconds": "{:.0f}"})"""),
    code("""fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, fs in zip(axes, ("full", "independent")):
    for m in MODEL_NAMES:
        t = tuning[(tuning.model == m) & (tuning.feature_set == fs)]
        ax.scatter(t.mean_fit_seconds, t.cv_roc_auc, s=40, color=COLORS[m], edgecolor="white", linewidth=1,
                   label=LABELS[m] if m != "logreg" else "Logistic regression", zorder=3)
        b = t[t["rank"] == 1]
        ax.scatter(b.mean_fit_seconds, b.cv_roc_auc, s=140, facecolor="none", edgecolor=INK, linewidth=1.2, zorder=4)
    ax.set_xscale("log")
    ax.set_title(f"{fs.capitalize()} feature set")
    ax.set_xlabel("Mean fit time per fold (seconds, log scale)")
axes[0].set_ylabel("Mean CV ROC-AUC (3 chronological folds)")
axes[0].legend(loc="lower right")
fig.suptitle("Every tuning draw: discrimination versus fit time (circled = selected draw)", fontweight="bold")
fig.tight_layout()
save(fig, "p6_01_tuning_draws")"""),
    md("""## 4. Validation comparison of the tuned models

Each tuned configuration is refitted on the whole training split (all terms, unweighted) and scored once on the
validation split."""),
    code("""main = metrics[(metrics.term == "all") & (metrics.imbalance == "none")].sort_values(
    ["feature_set", "roc_auc"], ascending=[True, False])
main.set_index(["feature_set", "label"])[view_cols].style.format(fmt)"""),
    code("""fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
main_models = ["dummy", "logreg_baseline", *MODEL_NAMES]
for ax, kind in zip(axes, ("roc", "pr")):
    for fs in ("full", "independent"):
        for m in MODEL_NAMES:
            cid = config_id(m, fs)
            if kind == "roc":
                x, y, _ = roc_curve(y_val, preds[cid]); xlab, ylab = "False positive rate", "True positive rate (recall)"
            else:
                y, x, _ = precision_recall_curve(y_val, preds[cid]); xlab, ylab = "Recall", "Precision"
            score = M.loc[cid, "roc_auc" if kind == "roc" else "pr_auc"]
            ax.plot(x, y, color=COLORS[m], linestyle=STYLE[fs], linewidth=1.6,
                    label=f"{LABELS[m]}, {fs} ({score:.3f})")
    if kind == "roc":
        ax.plot([0, 1], [0, 1], color=NEUTRAL, linestyle=":", label="Dummy (0.500)")
        ax.set_title("ROC curves (validation; AUC in legend)")
    else:
        ax.axhline(y_val.mean(), color=NEUTRAL, linestyle=":", label=f"Dummy = default rate ({y_val.mean():.1%})")
        ax.set_title("Precision-recall curves (validation; average precision in legend)")
    ax.set_xlabel(xlab); ax.set_ylabel(ylab)
    ax.xaxis.set_major_formatter(PCT); ax.yaxis.set_major_formatter(PCT)
axes[0].legend(fontsize=7, loc="lower right"); axes[1].legend(fontsize=7, loc="upper right")
fig.tight_layout()
save(fig, "p6_02_roc_pr_curves")"""),
    code("""panels = [("roc_auc", "ROC-AUC (higher is better)"), ("pr_auc", "PR-AUC (higher is better)"),
          ("log_loss", "Log loss (lower is better)"), ("brier", "Brier score (lower is better)")]
order = ["logreg_baseline", *MODEL_NAMES]
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
for ax, (col, title) in zip(axes, panels):
    for i, m in enumerate(order):
        for fs, marker, face in (("full", "o", COLORS[m]), ("independent", "o", "white")):
            v = M.loc[config_id(m, fs), col]
            ax.scatter(v, i, s=70, marker=marker, facecolor=face, edgecolor=COLORS[m], linewidth=2, zorder=3,
                       label=f"{fs} feature set" if (m == "xgboost" and col == "roc_auc") else None)
    ax.axvline(M.loc[config_id("dummy", "full"), col], color=NEUTRAL, linestyle=":") if col in ("log_loss", "brier") \\
        else None
    ax.set_title(title); ax.margins(x=0.25)
axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([LABELS[m] for m in order]); axes[0].invert_yaxis()
handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=f, markeredgecolor=MUTED,
                      markeredgewidth=2) for f in (MUTED, "white")]
fig.legend(handles, ["full feature set (filled)", "independent feature set (hollow)"], loc="lower center", ncol=2,
           bbox_to_anchor=(0.5, -0.06))
fig.suptitle("Validation metrics by model and feature set (dotted line = dummy benchmark)", fontweight="bold")
fig.tight_layout()
save(fig, "p6_03_metric_comparison")"""),
    md("""### Probability reliability

A PD model's probabilities are used for pricing, expected loss and provisioning, so they must match observed default
rates. The reliability curve compares mean predicted PD with the observed default rate in ten equal-count score bins
of the validation split (a diagonal line is perfect calibration). Formal calibration analysis is part of Phase 7."""),
    code("""fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, fs in zip(axes, ("full", "independent")):
    for m in ["logreg_baseline", *MODEL_NAMES]:
        cal = calibration_table(y_val, preds[config_id(m, fs)])
        ax.plot(cal.mean_predicted, cal.observed_rate, marker="o", markersize=5, color=COLORS[m],
                linestyle="--" if m == "logreg_baseline" else "-", label=LABELS[m])
    lim = [0, 0.45]
    ax.plot(lim, lim, color=NEUTRAL, linestyle=":", label="Perfect calibration")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_title(f"{fs.capitalize()} feature set")
    ax.set_xlabel("Mean predicted PD (decile of validation scores)")
    ax.xaxis.set_major_formatter(PCT); ax.yaxis.set_major_formatter(PCT)
axes[0].set_ylabel("Observed default rate"); axes[0].legend(fontsize=7)
fig.suptitle("Reliability curves on validation (unweighted models)", fontweight="bold")
fig.tight_layout()
save(fig, "p6_04_reliability_curves")"""),
    md("""## 5. Class imbalance

Each tuned model (full feature set) is refitted with **class weighting** (`class_weight='balanced'`; XGBoost
`scale_pos_weight` = non-defaults / defaults) and with **1:1 random undersampling** of non-defaults. Undersampling
happens inside `fit` on the training data only (`UnderSampledClassifier`); validation is never resampled. SMOTE-style
oversampling is not used: it interpolates between loans in a one-hot/flag space where synthetic points are not real
applicants, and it would add fit time without changing the ranking problem."""),
    code("""imb_tab = metrics[(metrics.feature_set == "full") & (metrics.term == "all") & metrics.model.isin(MODEL_NAMES)]
imb_tab = imb_tab.set_index(["label", "imbalance"]).sort_index()
imb_tab[["train_loans", *view_cols]].style.format(fmt | {"train_loans": "{:,}"})"""),
    code("""fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
strategies = ["none", "class_weight", "undersample"]
names = {"none": "Unweighted", "class_weight": "Class-weighted", "undersample": "Undersampled 1:1"}
for ax, (col, title) in zip(axes, [("roc_auc", "ROC-AUC"), ("log_loss", "Log loss (lower is better)"),
                                   ("mean_predicted", "Mean predicted PD")]):
    for i, m in enumerate(MODEL_NAMES):
        vals = [M.loc[config_id(m, "full", "all", s), col] for s in strategies]
        ax.plot(vals, [i] * 3, color=GRID, linewidth=3, zorder=1)
        for s, v, mk in zip(strategies, vals, ("o", "s", "D")):
            ax.scatter(v, i, marker=mk, s=60, color=COLORS[m], edgecolor="white", linewidth=1, zorder=3,
                       label=names[s] if m == "logreg" else None)
    if col == "mean_predicted":
        ax.axvline(y_val.mean(), color=INK, linestyle=":", linewidth=1)
        ax.annotate("observed validation\\ndefault rate", (y_val.mean(), -0.4), fontsize=7, color=MUTED, ha="left",
                    xytext=(4, 0), textcoords="offset points")
        ax.xaxis.set_major_formatter(PCT)
    ax.set_title(title)
axes[0].set_yticks(range(4)); axes[0].set_yticklabels([LABELS[m] for m in MODEL_NAMES]); axes[0].invert_yaxis()
for h in axes[0].get_legend_handles_labels()[0]:
    h.set_color(MUTED)
axes[0].legend(loc="lower left", fontsize=7)
fig.suptitle("Class weighting and undersampling: ranking barely moves, probabilities are inflated", fontweight="bold")
fig.tight_layout()
save(fig, "p6_05_class_imbalance")"""),
    md("""## 6. Feature sets: can the models predict risk without LendingClub's grade and rate?

Paired bootstrap of the validation ROC-AUC difference (500 resamples of validation loans, both models scored on the
same resample)."""),
    code("""boot.style.format({"auc_a": "{:.4f}", "auc_b": "{:.4f}", "auc_diff": "{:+.4f}", "ci_low": "{:+.4f}",
                   "ci_high": "{:+.4f}"})"""),
    md("""## 7. Sensitivity: 36-month-only training

Validation (and test) contain only 36-month loans, because no 60-month cohort after 2013-09 has matured. Training
on 36-month loans only (term dropped, tuned hyperparameters reused) checks whether the 60-month loans in training help
or distort predictions for 36-month loans."""),
    code("""t36 = metrics[(metrics.imbalance == "none") & metrics.model.isin(MODEL_NAMES)]
t36 = t36.pivot_table(index=["feature_set", "label"], columns="term",
                      values=["train_loans", "roc_auc", "log_loss", "brier", "mean_predicted"])
t36.style.format("{:.4f}")"""),
    code("""fig, ax = plt.subplots(figsize=(8, 3.8))
rows = [(m, fs) for fs in ("full", "independent") for m in MODEL_NAMES]
for i, (m, fs) in enumerate(rows):
    a, b = M.loc[config_id(m, fs, "all"), "roc_auc"], M.loc[config_id(m, fs, "36"), "roc_auc"]
    ax.plot([a, b], [i, i], color=GRID, linewidth=3, zorder=1)
    ax.scatter(a, i, s=60, color=COLORS[m], marker="o", zorder=3, label="All terms" if i == 0 else None)
    ax.scatter(b, i, s=60, facecolor="white", edgecolor=COLORS[m], linewidth=2, marker="o", zorder=3,
               label="36-month only" if i == 0 else None)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{LABELS[m]} ({fs})" for m, fs in rows]); ax.invert_yaxis()
ax.set_xlabel("Validation ROC-AUC")
leg = ax.legend(loc="lower left", fontsize=8)
for h in leg.legend_handles:
    h.set_edgecolor(MUTED)
leg.legend_handles[0].set_facecolor(MUTED)
ax.set_title("Training population sensitivity: all terms (filled) vs 36-month only (hollow)")
fig.tight_layout()
save(fig, "p6_06_term36_sensitivity")"""),
    md("""## 8. Training time"""),
    code("""tt = metrics[(metrics.term == "all") & (metrics.imbalance == "none") & (metrics.model != "dummy")].copy()
tt = tt.merge(best[["model", "feature_set", "cv_fit_seconds"]], on=["model", "feature_set"], how="left")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
order = ["logreg_baseline", *MODEL_NAMES]
for ax, col, title in ((axes[0], "fit_seconds", "Final fit on 378,587 training loans (seconds)"),
                       (axes[1], "cv_fit_seconds", "Tuning: total fold fit + score time (seconds)")):
    for j, fs in enumerate(("full", "independent")):
        for i, m in enumerate(order):
            r = tt[(tt.model == m) & (tt.feature_set == fs)]
            if r.empty or pd.isna(r[col].iloc[0]):
                continue
            v = r[col].iloc[0]
            ax.barh(i + (j - 0.5) * 0.38, v, height=0.36, color=COLORS[m] if fs == "full" else "white",
                    edgecolor=COLORS[m], linewidth=1.5)
            ax.text(v, i + (j - 0.5) * 0.38, f" {v:,.0f}" if v >= 10 else f" {v:.1f}", va="center", fontsize=7,
                    color=INK)
    ax.set_title(title); ax.margins(x=0.15)
axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([LABELS[m] for m in order]); axes[0].invert_yaxis()
handles = [plt.Rectangle((0, 0), 1, 1, facecolor=f, edgecolor=MUTED) for f in (MUTED, "white")]
fig.legend(handles, ["full feature set (filled)", "independent (hollow)"], loc="lower center", ncol=2,
           bbox_to_anchor=(0.5, -0.07))
fig.tight_layout()
save(fig, "p6_07_training_time")
print({k: round(v) for k, v in manifest["timings"].items()})"""),
    md("""## 9. Candidate selection

Rules fixed before looking at the validation results (`risklens.modeling.selection`):

1. Pool: configurations trained on **all terms** (the model must also score 60-month applications); 36-month-only fits
   are a sensitivity analysis.
2. Probability gate: log loss and Brier score better than the dummy, and mean predicted PD within 2 percentage points
   of the observed validation default rate (usable as PDs without recalibration).
3. Highest validation ROC-AUC among those that pass.
4. Models within 0.001 AUC of the best count as tied; the lowest log loss wins.

Accuracy is not a criterion."""),
    code("""chosen, pool = select_candidate(metrics)
chosen_ind, _ = select_candidate(metrics, feature_set="independent")
assert chosen.config_id == manifest["selected"]["config_id"]
assert chosen_ind.config_id == manifest["selected_independent"]["config_id"]
print("selected candidate:", chosen.config_id, "| best independent:", chosen_ind.config_id)
pool[["label", "feature_set", "imbalance", "roc_auc", "pr_auc", "log_loss", "brier", "log_loss_skill", "brier_skill",
      "calibration_gap", "passes_gate", "contender", "selected"]].style.format(
    {"roc_auc": "{:.4f}", "pr_auc": "{:.4f}", "log_loss": "{:.4f}", "brier": "{:.4f}", "log_loss_skill": "{:.4f}",
     "brier_skill": "{:.4f}", "calibration_gap": "{:+.2%}"})"""),
    code("""fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, cid in zip(axes, [chosen.config_id, chosen_ind.config_id, config_id("logreg_baseline", "full")]):
    r = M.loc[cid]
    cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
    ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1.4)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}\\n({v / cm[i].sum():.1%} of row)", ha="center", va="center", fontsize=8, color=INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Predicted repaid", "Predicted default"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Fully paid", "Defaulted"])
    ax.grid(False)
    ax.set_title(f"{r.label} ({r.feature_set})\\nthreshold {r.threshold:.3f}: precision {r.precision:.1%}, "
                 f"recall {r.recall:.1%}", fontsize=8)
fig.suptitle("Validation confusion matrices at the rank threshold (riskiest 14.44% of training scores flagged)",
             fontweight="bold")
fig.tight_layout()
save(fig, "p6_08_confusion_matrices")"""),
    md("""## 10. Reproducibility checks

1. Every saved model is reloaded (its SHA-256 must match the metadata) and re-scored on validation; the metrics must
   equal those written by the training script.
2. The selected candidate is **refitted from scratch** from its saved configuration and seed; its validation
   predictions must match the saved model's."""),
    code("""rows = []
for entry in registry:
    pipe = load_model(MOD / entry["artifact"])  # raises if the file hash differs from its metadata
    meta = json.loads((MOD / entry["artifact"]).with_suffix(".json").read_text(encoding="utf-8"))
    p = predict_pd(pipe, validation[meta["input_features"]])
    m = probability_metrics(y_val, p)
    rows.append({"config_id": entry["config_id"], "MB": entry["artifact_bytes"] / 1e6,
                 **{f"diff_{k}": abs(m[k] - M.loc[entry["config_id"], k]) for k in ("roc_auc", "log_loss", "brier")},
                 "max_pred_diff_vs_saved": float(np.abs(p - preds[entry["config_id"]]).max())})
repro = pd.DataFrame(rows)
assert (repro.filter(like="diff").to_numpy() < 1e-9).all()
repro.style.format({"MB": "{:.1f}", "diff_roc_auc": "{:.1e}", "diff_log_loss": "{:.1e}", "diff_brier": "{:.1e}",
                    "max_pred_diff_vs_saved": "{:.1e}"})"""),
    code("""meta = json.loads((config.MODEL_DIR / "candidate_model.json").read_text(encoding="utf-8"))
prep = mdata.prepare(train, validation, meta["feature_set"], meta["term"])
refit = build_pipeline(meta["model"] if meta["model"] != "logreg_baseline" else "logreg", prep.features,
                       meta["hyperparameters"], meta["imbalance"], y=prep.y_train, seed=meta["random_seed"])
start = time.perf_counter()
refit.fit(prep.X_train, prep.y_train)
print(f"refit {meta['config_id']} in {time.perf_counter() - start:.1f}s")
p_refit = predict_pd(refit, prep.X_val)
p_saved = predict_pd(load_model(config.MODEL_DIR / "candidate_model.joblib"), prep.X_val)
max_diff = float(np.abs(p_refit - p_saved).max())
print("max |refit - saved| predicted PD:", max_diff)
assert max_diff < 1e-6"""),
    md("""## 11. Limitations of this evaluation

* **Retrospective, single period.** Validation covers four months of 2015 originations; performance can drift with the
  economic cycle, LendingClub's underwriting and marketing, and the borrower mix. The test split (2015-05 to 09) is the
  only further out-of-time check, in Phase 7.
* **Accepted loans only.** Models learn default among loans LendingClub approved; rejected applicants were never
  observed (no reject inference), so scores are not valid for a through-the-door population.
* **36-month validation only.** No 60-month cohort after 2013-09 has matured, so 60-month performance is learned from
  2010-2013 loans and cannot be validated out of time.
* **The validation split was used to choose the candidate.** Its metrics are therefore slightly optimistic for the
  chosen model; the untouched test split gives the unbiased estimate.
* **Tuning budget.** Randomized search draws a limited number of configurations; nearby configurations may do
  marginally better. CV folds are all 2014 vintages.
* **Outcome timing.** CV folds use loans' final outcomes, which were not yet known when later loans were issued; the
  folds test generalization across vintages, not a true real-time deployment.
* **Weighted/undersampled probabilities** are inflated by construction; they could be recalibrated, but recalibration
  is not done in Phase 6."""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
path = config.PROJECT_ROOT / "notebooks" / "06_model_training.ipynb"
nbf.write(nb, path)
print(f"wrote {path}")
