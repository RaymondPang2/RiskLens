"""Phase 7 performance figures. Each function returns a matplotlib Figure.

Colour roles are fixed across the project: blue = repaid or the final model,
orange = default, neutral grey = reference. All rates are drawn as percents.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
PCT = mtick.PercentFormatter(1.0, decimals=None)
MODEL_STYLE = {
    "final_model": ("Final model", BLUE, "-"),
    "candidate_uncalibrated": ("Final model, uncalibrated", BLUE, ":"),
    "candidate_model_independent": ("Best independent model", AQUA, "-"),
    "logreg_baseline__full__all__none": ("Logistic baseline, full", ORANGE, "-"),
    "logreg_baseline__independent__all__none": ("Logistic baseline, independent", YELLOW, "-"),
}


def use_style() -> None:
    plt.rcParams.update({
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "figure.dpi": 110, "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2})


def _percent_axes(ax, x=True, y=True):
    if x:
        ax.xaxis.set_major_formatter(PCT)
    if y:
        ax.yaxis.set_major_formatter(PCT)


def roc_figure(y, scores: dict[str, np.ndarray], auc: dict[str, float], threshold: float):
    fig, ax = plt.subplots(figsize=(6, 5.4))
    for name, (label, color, ls) in MODEL_STYLE.items():
        if name in scores and name != "candidate_uncalibrated":  # same ranking as the final model
            fpr, tpr, _ = roc_curve(y, scores[name])
            ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=1.8, label=f"{label} ({auc[name]:.3f})")
    ax.plot([0, 1], [0, 1], color=NEUTRAL, linestyle="--", linewidth=1.2, label="No information (0.500)")
    flagged = scores["final_model"] >= threshold
    x0, y0 = flagged[y == 0].mean(), flagged[y == 1].mean()
    ax.scatter(x0, y0, s=60, color=BLUE, edgecolor="white", linewidth=1.5, zorder=5)
    ax.annotate(f"frozen threshold {threshold:.1%}", (x0, y0), xytext=(10, -14),
                textcoords="offset points", fontsize=8, color=INK)
    ax.set(xlabel="False-positive rate (repaid loans flagged)", ylabel="Recall (defaults flagged)",
           title=f"ROC curve, test split ({len(y):,} loans; AUC in legend)")
    _percent_axes(ax)
    ax.legend(loc="lower right", fontsize=8)
    return fig


def pr_figure(y, scores, ap: dict[str, float], threshold: float):
    fig, ax = plt.subplots(figsize=(6, 5.4))
    for name, (label, color, ls) in MODEL_STYLE.items():
        if name in scores and name != "candidate_uncalibrated":
            pr, rc, _ = precision_recall_curve(y, scores[name])
            keep = rc >= 0.005  # the first few loans give a meaninglessly noisy precision
            ax.plot(rc[keep], pr[keep], color=color, linestyle=ls, linewidth=1.8,
                    label=f"{label} ({ap[name]:.3f})")
    base = float(np.mean(y))
    ax.axhline(base, color=NEUTRAL, linestyle="--", linewidth=1.2, label=f"No information ({base:.3f})")
    flagged = scores["final_model"] >= threshold
    rc0, pr0 = flagged[y == 1].mean(), y[flagged].mean()
    ax.scatter(rc0, pr0, s=60, color=BLUE, edgecolor="white", linewidth=1.5, zorder=5)
    ax.annotate(f"frozen threshold {threshold:.1%}", (rc0, pr0), xytext=(8, 8),
                textcoords="offset points", fontsize=8, color=INK)
    ax.set(xlabel="Recall", ylabel="Precision", ylim=(0, None),
           title="Precision-recall curve, test split (average precision in legend)")
    _percent_axes(ax)
    ax.legend(loc="upper right", fontsize=8)
    return fig


def confusion_figure(rows: list[tuple[str, pd.Series]]):
    fig, axes = plt.subplots(1, len(rows), figsize=(4.6 * len(rows), 3.9), squeeze=False)
    for ax, (title, r) in zip(axes[0], rows):
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]], dtype=float)
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1.5)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{int(v):,}\n{share[i, j]:.1%} of row", ha="center", va="center", color=INK)
        ax.set_xticks([0, 1], ["Not flagged", "Flagged"])
        ax.set_yticks([0, 1], ["Fully paid", "Defaulted"])
        ax.grid(False)
        ax.set_title(f"{title}\nPD threshold {r.threshold:.1%}: precision {r.precision:.1%}, recall {r.recall:.1%}")
    fig.tight_layout()
    return fig


def _reliability(ax, tables: dict[str, tuple[pd.DataFrame, str, str]], top: float):
    ax.plot([0, top], [0, top], color=NEUTRAL, linestyle="--", linewidth=1.2, label="Perfect calibration")
    for label, (t, color, ls) in tables.items():
        ax.errorbar(t.mean_predicted, t.observed_rate,
                    yerr=[t.observed_rate - t.observed_ci_low, t.observed_ci_high - t.observed_rate],
                    color=color, linestyle=ls, marker="o", markersize=5, linewidth=1.6, elinewidth=1,
                    label=label)
    ax.set(xlabel="Mean predicted PD", ylabel="Observed default rate", xlim=(0, top), ylim=(0, top))
    _percent_axes(ax)
    ax.legend(loc="upper left", fontsize=8)


def reliability_figure(panels: list[tuple[str, dict]], top: float = 0.5):
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.8), squeeze=False)
    for ax, (title, tables) in zip(axes[0], panels):
        _reliability(ax, tables, top)
        ax.set_title(title)
    fig.tight_layout()
    return fig


def threshold_figure(table: pd.DataFrame, scenarios: pd.DataFrame, threshold: float):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    left = (("precision", "Precision", ORANGE), ("recall", "Recall (sensitivity)", BLUE),
            ("f1", "F1", AQUA))
    mid = (("recall", "Sensitivity", BLUE), ("specificity", "Specificity", AQUA),
           ("false_positive_rate", "False-positive rate", ORANGE))
    for ax, series, title in ((axes[0], left, "Precision and recall"),
                              (axes[1], mid, "Sensitivity, specificity and FPR")):
        for col, label, color in series:
            ax.plot(table.threshold, table[col], color=color, label=label)
        ax.set(title=title, xlabel="PD threshold", ylim=(0, 1))
        _percent_axes(ax)
        ax.legend(fontsize=8)
    for name, color in (("mild", AQUA), ("base", BLUE), ("severe", ORANGE)):
        s = scenarios.set_index("scenario").loc[name]
        axes[2].plot(table.threshold, table[f"cost_{name}"], color=color,
                     label=f"{name}: lose {s.loss_rate:.0%}, margin {s.margin_rate:.0%}")
        axes[2].scatter(s.best_threshold, s.cost_at_best, s=55, color=color, edgecolor="white",
                        linewidth=1.5, zorder=5)
    axes[2].set(title="Illustrative cost (dot = minimum)", xlabel="PD threshold",
                ylabel="Cost, share of amount originated", ylim=(0, None))
    _percent_axes(axes[2])
    axes[2].legend(fontsize=8, loc="lower right")
    for ax in axes:
        ax.axvline(threshold, color=INK, linewidth=1, linestyle=":")
    fig.suptitle(f"Threshold analysis on validation (dotted line = frozen threshold {threshold:.1%})",
                 fontweight="bold")
    fig.tight_layout()
    return fig


def distribution_figure(y, p, threshold: float):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    top = min(1.0, float(np.quantile(p, 0.999)))
    bins = np.linspace(0, top, 60)
    for flag, label, color in ((0, "Fully paid", BLUE), (1, "Defaulted", ORANGE)):
        v = p[y == flag]
        ax.hist(v, bins=bins, weights=np.full(len(v), 1 / len(v)), histtype="stepfilled", alpha=0.35,
                color=color)
        ax.hist(v, bins=bins, weights=np.full(len(v), 1 / len(v)), histtype="step", linewidth=1.8,
                color=color, label=f"{label} ({len(v):,} loans, median PD {np.median(v):.1%})")
    ax.axvline(threshold, color=INK, linewidth=1, linestyle=":", label=f"Frozen threshold {threshold:.1%}")
    ax.set(xlabel="Predicted PD", ylabel="Share of loans in the outcome group",
           title="Predicted default probability by outcome, test split")
    _percent_axes(ax)
    ax.legend(fontsize=8)
    return fig


def band_figure(test: pd.DataFrame, validation: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (t, title) in zip(axes, ((validation, "Validation"), (test, "Test"))):
        x = np.arange(len(t))
        ax.bar(x, t.observed_rate, width=0.62, color=ORANGE, label="Observed default rate (95% CI)")
        ax.errorbar(x, t.observed_rate, yerr=[t.observed_rate - t.observed_ci_low,
                                              t.observed_ci_high - t.observed_rate],
                    fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        ax.scatter(x, t.mean_predicted, s=55, color=BLUE, edgecolor="white", linewidth=1.5, zorder=5,
                   label="Mean predicted PD")
        ax.set_xticks(x, [f"{b}\nn={n:,}" for b, n in zip(t.band, t.loans)], fontsize=7.5)
        ax.set(title=title, xlabel="Predicted PD band")
        ax.grid(axis="x", visible=False)
        _percent_axes(ax, x=False)
    axes[0].set_ylabel("Default rate")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Default rate by predicted risk band", fontweight="bold")
    fig.tight_layout()
    return fig


def segment_figure(seg: pd.DataFrame, overall_auc: float,
                   dims=(("income", "Annual income"), ("loan_amount", "Loan amount"),
                         ("grade", "LendingClub grade"), ("purpose", "Loan purpose"))):
    """Top row: predicted vs observed default rate. Bottom row: ROC-AUC with CI."""
    fig, axes = plt.subplots(2, len(dims), figsize=(4.4 * len(dims), 9), sharey="col",
                             gridspec_kw={"hspace": 0.28, "wspace": 0.62})
    for j, (dim, title) in enumerate(dims):
        t = seg[(seg.dimension == dim) & seg.enough_defaults].reset_index(drop=True)
        pos = np.arange(len(t))
        a, b = axes[0, j], axes[1, j]
        a.errorbar(t.default_rate, pos, xerr=[t.default_rate - t.default_rate_ci_low,
                                              t.default_rate_ci_high - t.default_rate],
                   fmt="o", color=ORANGE, markersize=6, elinewidth=1.4, label="Observed (95% CI)")
        a.scatter(t.mean_predicted, pos, s=40, color=BLUE, zorder=5, marker="D", label="Mean predicted PD")
        a.set(title=title, xlabel="Default rate")
        a.set_yticks(pos, [str(s).replace("_", " ").replace("$", r"\$") for s in t.segment], fontsize=8)
        a.xaxis.set_major_locator(mtick.MaxNLocator(4))
        _percent_axes(a, y=False)
        b.errorbar(t.roc_auc, pos, xerr=[t.roc_auc - t.roc_auc_ci_low, t.roc_auc_ci_high - t.roc_auc],
                   fmt="o", color=BLUE, markersize=6, elinewidth=1.4)
        b.axvline(overall_auc, color=NEUTRAL, linestyle="--", linewidth=1.2)
        b.set(xlabel="ROC-AUC within segment (95% CI)")
        a.invert_yaxis()
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle(f"Performance by borrower segment, test split (dashed line = overall AUC {overall_auc:.3f}; "
                 "segments with at least 100 defaults)", fontweight="bold", y=0.94)
    return fig


def month_figure(val: pd.DataFrame, test: pd.DataFrame):
    t = pd.concat([val[val.dimension == "issue_month"], test[test.dimension == "issue_month"]],
                  ignore_index=True)
    split_at = (val.dimension == "issue_month").sum() - 0.5
    x = np.arange(len(t))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].errorbar(x, t.default_rate, yerr=[t.default_rate - t.default_rate_ci_low,
                                              t.default_rate_ci_high - t.default_rate],
                     color=ORANGE, marker="o", elinewidth=1, label="Observed (95% CI)")
    axes[0].plot(x, t.mean_predicted, color=BLUE, marker="D", markersize=5, label="Mean predicted PD")
    axes[0].set(title="Default rate by issue month", ylabel="Default rate", ylim=(0, None))
    _percent_axes(axes[0], x=False)
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].errorbar(x, t.roc_auc, yerr=[t.roc_auc - t.roc_auc_ci_low, t.roc_auc_ci_high - t.roc_auc],
                     color=BLUE, marker="o", elinewidth=1)
    axes[1].set(title="ROC-AUC by issue month (95% CI)", ylabel="ROC-AUC")
    for ax in axes:
        ax.set_xticks(x, t.segment, rotation=45, ha="right", fontsize=8)
        ax.axvline(split_at, color=INK, linewidth=1, linestyle=":")
        low, top = ax.get_ylim()
        top += 0.12 * (top - low)  # headroom for the split labels
        ax.set_ylim(low, top)
        ax.text(split_at - 0.1, top, "validation", ha="right", va="top", fontsize=8, color=MUTED)
        ax.text(split_at + 0.1, top, "test", ha="left", va="top", fontsize=8, color=MUTED)
    fig.tight_layout()
    return fig


def imbalance_figure(t: pd.DataFrame, labels: dict[str, str]):
    """Mean predicted PD of raw and corrected versions of each strategy."""
    names = (("raw", "Raw", "o", ORANGE), ("prior correction", "Prior correction", "s", AQUA),
             ("platt (cross-fitted)", "Platt", "D", BLUE))
    strategies = (("none", "Unweighted"), ("class_weight", "Class-weighted"), ("undersample", "Undersampled 1:1"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    rows = [(m, s) for m in labels for s, _ in strategies]
    for ax, col, title in ((axes[0], "mean_predicted", "Mean predicted PD (dashed = observed rate)"),
                           (axes[1], "log_loss", "Log loss (lower is better)")):
        for version, label, marker, color in names:
            pts = [(t[(t.model == m) & (t.imbalance == s) & (t.version == version)][col], i)
                   for i, (m, s) in enumerate(rows)]
            xs, ys = zip(*[(v.iloc[0], i) for v, i in pts if len(v)])
            ax.scatter(xs, ys, s=45, marker=marker, color=color, edgecolor="white", linewidth=0.8,
                       label=label, zorder=3)
        ax.set_title(title)
    axes[0].axvline(t.observed_rate.iloc[0], color=NEUTRAL, linestyle="--", linewidth=1.2)
    axes[0].xaxis.set_major_formatter(PCT)
    axes[0].set_yticks(range(len(rows)), [f"{labels[m]}, {dict(strategies)[s].lower()}" for m, s in rows],
                       fontsize=8)
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8)
    fig.suptitle("Weighting and undersampling inflate PDs; a known correction or Platt scaling repairs them "
                 "(validation)", fontweight="bold")
    fig.tight_layout()
    return fig


def split_comparison_figure(comparison: pd.DataFrame):
    metrics = (("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("ks", "KS"), ("log_loss", "Log loss (lower is better)"),
               ("brier", "Brier (lower is better)"))
    names = [n for n in MODEL_STYLE if n in set(comparison.model) and n != "candidate_uncalibrated"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 3.4), sharey=True)
    for ax, (m, title) in zip(axes, metrics):
        for split, dy, face in (("validation", -0.14, False), ("test", 0.14, True)):
            t = comparison[comparison.split == split].set_index("model").loc[names]
            pos = np.arange(len(names)) + dy
            ax.errorbar(t[m], pos, xerr=[t[m] - t[f"{m}_ci_low"], t[f"{m}_ci_high"] - t[m]], fmt="o",
                        color=BLUE, markerfacecolor=BLUE if face else "white", markersize=6,
                        elinewidth=1.2, label=split.capitalize())
        ax.set_title(title, fontsize=9)
    axes[0].set_yticks(range(len(names)), [MODEL_STYLE[n][0] for n in names])
    axes[0].invert_yaxis()
    fig.suptitle("Validation versus test, with 95% bootstrap intervals", fontweight="bold")
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.06))
    return fig
