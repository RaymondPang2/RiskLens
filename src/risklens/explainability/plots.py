"""Phase 7 explanation figures. Orange raises the predicted risk, blue lowers it."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from risklens.evaluation.calibration import expit
from risklens.evaluation.plots import BLUE, INK, MUTED, NEUTRAL, ORANGE
from risklens.explainability.shap_values import Explanation

LOW_HIGH = LinearSegmentedColormap.from_list("low_high", [BLUE, "#c9c9c9", ORANGE])
UNIT = {"log-odds": "log-odds of default", "probability": "probability of default"}


def bar_figure(importance: pd.Series, space: str, top: int = 20):
    t = importance.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(t) + 1.2))
    ax.barh(t.index, t.to_numpy(), color=BLUE, height=0.68)
    for i, v in enumerate(t):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8, color=INK)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.1)
    ax.set(title=f"Global SHAP importance (top {len(t)} features)", xlabel=f"Mean |SHAP value| ({UNIT[space]})")
    fig.tight_layout()
    return fig


def beeswarm_figure(ex: Explanation, top: int = 20):
    """Categorical inputs have no low-high order, so their points are grey."""
    data = pd.DataFrame({c: ex.data[c].astype("float64") if pd.api.types.is_numeric_dtype(ex.data[c])
                         else np.nan for c in ex.data}, index=ex.data.index)
    e = shap.Explanation(ex.values.to_numpy(), np.full(len(data), ex.base_value), data.to_numpy(),
                         feature_names=list(ex.values.columns))
    fig = plt.figure()
    # shap jitters points with the global random state; keep the figure reproducible
    state = np.random.get_state()
    np.random.seed(0)
    shap.plots.beeswarm(e, max_display=top, color=LOW_HIGH, show=False, group_remaining_features=False,
                        plot_size=(8.5, 0.36 * top + 1.2))
    np.random.set_state(state)
    ax = fig.axes[0]
    ax.set_xlabel(f"SHAP value (effect on the predicted {UNIT[ex.space]})", fontsize=9)
    ax.set_title("SHAP values by loan (grey = categorical or missing value)", fontsize=10)
    ax.tick_params(labelsize=9)
    return fig


def dependence_figure(ex: Explanation, features: dict[str, str], sample: int = 6000, seed: int = 0):
    """SHAP value against feature value, with the mean in 20 quantile bins."""
    cols = 4
    rows = int(np.ceil(len(features) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.7 * cols, 3.1 * rows), squeeze=False)
    idx = np.random.default_rng(seed).permutation(len(ex.data))[:sample]
    for ax, (f, title) in zip(axes.flat, features.items()):
        x, v = ex.data[f].astype("float64"), ex.values[f]
        low, high = x.quantile([0.005, 0.995])
        ax.axhline(0, color=NEUTRAL, linewidth=1)
        ax.scatter(x.iloc[idx], v.iloc[idx], s=5, alpha=0.2, color=NEUTRAL, linewidth=0)
        ok = x.notna()
        bins = pd.qcut(x[ok], 20, duplicates="drop")
        g = pd.DataFrame({"x": x[ok], "v": v[ok]}).groupby(bins, observed=True).mean()
        ax.plot(g.x, g.v, color=BLUE, marker="o", markersize=3)
        ax.set_xlim(low, high)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_title(title, fontsize=9)
    for ax in axes.flat[len(features):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"SHAP value ({ex.space})")
    fig.suptitle("SHAP dependence (grey = single loans, blue = mean by value bin)", fontweight="bold")
    fig.tight_layout()
    return fig


def _value(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v).replace("$", r"\$")
    if np.isnan(v):
        return "missing"
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3g}"


def waterfall_figure(profile: pd.DataFrame, title: str, space: str, top: int = 10):
    """Contributions of one loan from the average output to its own output."""
    head, tail = profile.head(top), profile.iloc[top:]
    base = float(profile.base_value.iloc[0])
    names = [f"{f} = {_value(v)}" for f, v in zip(head.feature, head.value)]
    steps = list(head.shap_value)
    names.append(f"{len(tail)} other features")
    steps.append(float(tail.shap_value.sum()))
    starts = base + np.concatenate([[0], np.cumsum(steps)[:-1]])
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for i, (s, d) in enumerate(zip(starts, steps)):
        ax.barh(i, d, left=s, color=ORANGE if d > 0 else BLUE, height=0.62)
        ax.text(max(s, s + d), i, f" {d:+.2f}", va="center", fontsize=8, color=INK)
        if i + 1 < len(steps):
            ax.plot([s + d] * 2, [i + 0.31, i + 0.69], color=MUTED, linewidth=0.8)
    end = base + sum(steps)
    prob = expit if space == "log-odds" else (lambda v: v)
    ax.axvline(base, color=NEUTRAL, linestyle="--", linewidth=1.2)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.invert_yaxis()
    ax.use_sticky_edges = False
    ax.margins(x=0.14, y=0.02)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel=f"Model output ({UNIT[space]})",
           title=f"{title}\nfrom the reference {base:.2f} (PD {prob(base):.1%}) to {end:.2f} (PD {prob(end):.1%})")
    fig.tight_layout()
    return fig


def concept_figure(full: pd.DataFrame, independent: pd.DataFrame, perm_full: pd.DataFrame,
                   perm_independent: pd.DataFrame):
    """Grouped SHAP importance and permutation AUC loss, full vs independent model."""
    order = [c for c in full.concept if c != "Other features"]
    order += [c for c in independent.concept if c not in order and c != "Other features"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    for ax, a, b, col, label in (
            (axes[0], full.set_index("concept"), independent.set_index("concept"), "mean_abs_shap",
             "Mean |summed SHAP value| (log-odds)"),
            (axes[1], perm_full.set_index("name"), perm_independent.set_index("name"), "auc_drop",
             "Fall in ROC-AUC when shuffled")):
        pos = np.arange(len(order))
        ax.barh(pos - 0.2, a[col].reindex(order), height=0.36, color=BLUE, label="Full feature set")
        ax.barh(pos + 0.2, b[col].reindex(order), height=0.36, color="#a8cbf3", label="Independent feature set")
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), order)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Importance of risk-factor groups, with and without LendingClub's grade and rate (validation)",
                 fontweight="bold")
    fig.tight_layout()
    return fig
