"""Plotly figures. Each takes a small table and returns a figure; none reads a file.

Colors have fixed jobs: teal is the main series, blue and orange identify other
series, and in explanations orange raises and teal lowers the predicted risk.
The three pass the color-blind checks (worst adjacent difference 11.7 OKLab).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from risklens.webapp.labels import category_label, feature_label, format_value

TEAL, BLUE, ORANGE = "#0d9488", "#2b5fa8", "#e8622c"
INK, MUTED, GRID, NEUTRAL, SURFACE = "#14233b", "#5b6b80", "#e4e9ef", "#a3adb9", "#ffffff"
LEVELS = {0: NEUTRAL, 1: "#8fd3cb", 2: "#53b3aa", 3: "#2a8a92", 4: "#1f5f82", 5: "#16325c"}
LEVEL_NAMES = {1: "Lowest fifth", 2: "2nd", 3: "3rd", 4: "4th", 5: "Highest fifth", 0: "No order"}
LEVEL_TEXT = {1: "lowest fifth of values", 2: "second fifth of values", 3: "middle fifth of values",
              4: "fourth fifth of values", 5: "highest fifth of values", 0: "category or missing value"}
FONT = "Source Sans, Source Sans Pro, Segoe UI, sans-serif"


def _style(fig: go.Figure, height: int = 340, legend: bool = False, left: int = 10) -> go.Figure:
    fig.update_layout(
        height=height, margin={"l": left, "r": 16, "t": 34 if legend else 12, "b": 10},
        font={"family": FONT, "size": 13, "color": INK}, paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE, showlegend=legend, bargap=0.35,
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "title": None},
        hoverlabel={"bgcolor": "#0f1f3d", "font": {"color": "#ffffff", "family": FONT}},
        barcornerradius=4)
    fig.update_xaxes(gridcolor=GRID, linecolor=GRID, zerolinecolor=GRID, automargin=True,
                     title_font_color=MUTED, tickfont_color=MUTED, title_standoff=8)
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID, zerolinecolor=GRID, automargin=True,
                     title_font_color=MUTED, tickfont_color=MUTED, title_standoff=8)
    return fig


def _reference(fig: go.Figure, value: float, text: str, axis: str = "y",
               position: str | None = None) -> None:
    """Dashed reference line with its name and number."""
    if axis == "y":
        fig.add_hline(y=value, line={"color": MUTED, "width": 1.5, "dash": "dash"},
                      annotation_text=text, annotation_position=position or "top left",
                      annotation_font={"color": MUTED, "size": 12})
    else:
        fig.add_vline(x=value, line={"color": MUTED, "width": 1.5, "dash": "dash"},
                      annotation_text=text, annotation_position=position or "top right",
                      annotation_font={"color": MUTED, "size": 12})


# ------------------------------------------------------------------ portfolio

def columns(x, y, hover: list[str], y_title: str, y_format: str, height: int = 320) -> go.Figure:
    fig = go.Figure(go.Bar(x=list(x), y=list(y), marker_color=TEAL, hovertext=hover,
                           hoverinfo="text"))
    fig.update_xaxes(type="category", showgrid=False)
    fig.update_yaxes(title=y_title, tickformat=y_format)
    return _style(fig, height)


def monthly_volume(t: pd.DataFrame, column: str, y_title: str, prefix: str = "") -> go.Figure:
    fig = go.Figure(go.Scatter(x=t["issue_month"], y=t[column], mode="lines",
                               line={"color": TEAL, "width": 2}, fill="tozeroy",
                               fillcolor="rgba(13,148,136,0.10)",
                               hovertemplate=f"%{{x|%b %Y}}<br>{prefix}%{{y:,.0f}}<extra></extra>"))
    fig.update_yaxes(title=y_title, tickprefix=prefix, tickformat="~s", rangemode="tozero")
    fig.update_layout(hovermode="x")
    return _style(fig, 320)


def ranked_bars(labels, values, hover: list[str], x_title: str, x_format: str,
                height: int | None = None) -> go.Figure:
    """Horizontal bars in the given order, first on top."""
    fig = go.Figure(go.Bar(y=list(labels), x=list(values), orientation="h", marker_color=TEAL,
                           hovertext=hover, hoverinfo="text"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title=x_title, tickformat=x_format)
    return _style(fig, height or 90 + 26 * len(list(labels)))


def vintage_lines(t: pd.DataFrame) -> go.Figure:
    """Mature-cohort default rate by issue year, one line per term, with 95% intervals."""
    fig = go.Figure()
    years = sorted(t["issue_year"].unique())
    for term, color in ((36, TEAL), (60, ORANGE)):
        d = t[(t["term_months"] == term) & t["default_rate"].notna()]
        if d.empty:
            continue
        fig.add_scatter(
            x=d["issue_year"], y=d["default_rate"], mode="lines+markers", name=f"{term} months",
            line={"color": color, "width": 2}, marker={"size": 8, "color": color},
            error_y={"type": "data", "symmetric": False, "array": d["ci_high"] - d["default_rate"],
                     "arrayminus": d["default_rate"] - d["ci_low"], "color": color,
                     "thickness": 1, "width": 3},
            customdata=np.stack([d["mature_loans"], d["ci_low"], d["ci_high"]], axis=-1),
            hovertemplate=(f"Issued %{{x}}, {term} months<br><b>%{{y:.1%}}</b> defaulted "
                           "(95% CI %{customdata[1]:.1%} to %{customdata[2]:.1%})<br>"
                           "%{customdata[0]:,} mature loans<extra></extra>"))
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=years, showgrid=False)
    fig.update_yaxes(title="Default rate", tickformat=".0%", rangemode="tozero")
    return _style(fig, 340, legend=True)


# ------------------------------------------------------------------ risk analytics

def rate_bars(t: pd.DataFrame, reference: float | None = None, horizontal: bool = False,
              height: int = 330) -> go.Figure:
    """Default rate per segment with 95% intervals. Needs segment, loans, defaults, CI columns."""
    names = [category_label(s) for s in t["segment"]]
    error = {"type": "data", "symmetric": False, "array": t["ci_high"] - t["default_rate"],
             "arrayminus": t["default_rate"] - t["ci_low"], "color": INK, "thickness": 1.2,
             "width": 4}
    data = np.stack([names, t["loans"].map("{:,}".format), t["defaults"].map("{:,}".format),
                     t["default_rate"].map("{:.1%}".format), t["ci_low"].map("{:.1%}".format),
                     t["ci_high"].map("{:.1%}".format)], axis=-1)
    hover = ("%{customdata[0]}<br><b>%{customdata[3]}</b> defaulted (95% CI %{customdata[4]} to "
             "%{customdata[5]})<br>%{customdata[2]} of %{customdata[1]} loans<extra></extra>")
    if horizontal:
        fig = go.Figure(go.Bar(y=names, x=t["default_rate"], orientation="h", error_x=error,
                               marker_color=TEAL, customdata=data, hovertemplate=hover))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(title="Default rate", tickformat=".0%", rangemode="tozero")
        height = 90 + 26 * len(t)
    else:
        fig = go.Figure(go.Bar(x=names, y=t["default_rate"], error_y=error, marker_color=TEAL,
                               customdata=data, hovertemplate=hover))
        fig.update_xaxes(type="category", showgrid=False)
        fig.update_yaxes(title="Default rate", tickformat=".0%", rangemode="tozero")
    if reference is not None:
        _reference(fig, reference, f"All loans {reference:.1%}", "x" if horizontal else "y",
                   # beside the short bars, so that no bar runs through the text
                   "bottom right" if horizontal else
                   "top left" if t["default_rate"].iloc[0] < reference else "top right")
    return _style(fig, height)


def rate_heatmap(t: pd.DataFrame, x_title: str) -> go.Figure:
    """Default rate by grade (rows) and segment (columns); cells need 100 loans."""
    t = t.assign(rate=t["default_rate"].where(t["loans"] >= 100))
    order = t.sort_values("segment_order")["segment"].drop_duplicates().tolist()
    rate = t.pivot(index="scope", columns="segment", values="rate")[order]
    loans = t.pivot(index="scope", columns="segment", values="loans")[order]
    fig = go.Figure(go.Heatmap(
        z=rate, x=[category_label(c) for c in order], y=[f"Grade {g}" for g in rate.index],
        customdata=loans, xgap=2, ygap=2, zmin=0,
        colorscale=[[0, "#e6f4f2"], [0.5, "#7cc7bf"], [0.75, "#2b7f8c"], [1, "#16325c"]],
        colorbar={"tickformat": ".0%", "title": {"text": "Default<br>rate"}, "thickness": 12},
        hovertemplate="%{y}, %{x}<br><b>%{z:.1%}</b> of %{customdata:,} loans<extra></extra>"))
    top = np.nanmax(rate.to_numpy())
    for g, row in rate.iterrows():
        for c, v in row.dropna().items():
            fig.add_annotation(x=category_label(c), y=f"Grade {g}", text=f"{v:.0%}", showarrow=False,
                               font={"size": 12, "color": SURFACE if v > 0.68 * top else INK})
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title=x_title, type="category", showgrid=False)
    return _style(fig, 360)


def gap_chart(t: pd.DataFrame, material_gap: float) -> go.Figure:
    """Default-rate gap (percentage points) per question, with 95% intervals."""
    fig = go.Figure()
    fig.add_vrect(x0=-100 * material_gap, x1=100 * material_gap, fillcolor=NEUTRAL, opacity=0.18,
                  line_width=0)
    for material, color, name in ((True, TEAL, "Material"), (False, NEUTRAL, "Not material")):
        d = t[t["material"] == material]
        gap, low, high = (100 * d[c] for c in ("rate_gap", "rate_gap_ci_low", "rate_gap_ci_high"))
        fig.add_scatter(
            x=gap, y=d["label"], mode="markers", name=name, marker={"size": 11, "color": color},
            error_x={"type": "data", "symmetric": False, "array": high - gap,
                     "arrayminus": gap - low, "color": color, "thickness": 2, "width": 4},
            customdata=np.stack([low, high], axis=-1),
            hovertemplate=("%{y}<br><b>%{x:+.1f} points</b> (95% CI %{customdata[0]:+.1f} to "
                           "%{customdata[1]:+.1f})<extra></extra>"))
    fig.add_vline(x=0, line={"color": MUTED, "width": 1})
    fig.update_yaxes(categoryorder="array", categoryarray=t["label"].tolist()[::-1], showgrid=False)
    fig.update_xaxes(title="Default-rate gap (points)", ticksuffix="")
    return _style(fig, 90 + 36 * len(t), legend=True)


def odds_chart(t: pd.DataFrame) -> go.Figure:
    """Adjusted odds ratios with 95% intervals on a log axis, one color per model."""
    fig = go.Figure()
    order = t["label"].drop_duplicates().tolist()
    for (model, d), color, shift in zip(t.groupby("series", sort=False), (TEAL, ORANGE),
                                        (-0.14, 0.14)):
        y = [order.index(x) + shift for x in d["label"]]
        fig.add_scatter(
            x=d["odds_ratio"], y=y, mode="markers", name=model, marker={"size": 9, "color": color},
            error_x={"type": "data", "symmetric": False, "array": d["or_ci_high"] - d["odds_ratio"],
                     "arrayminus": d["odds_ratio"] - d["or_ci_low"], "color": color,
                     "thickness": 1.5, "width": 3},
            customdata=np.stack([d["label"], d["or_ci_low"].map("{:.2f}".format),
                                 d["or_ci_high"].map("{:.2f}".format)], axis=-1),
            hovertemplate=("%{customdata[0]}<br><b>Odds ratio %{x:.2f}</b> (95% CI "
                           "%{customdata[1]} to %{customdata[2]})<extra></extra>"))
    fig.add_vline(x=1, line={"color": MUTED, "width": 1.5, "dash": "dash"})
    fig.update_yaxes(tickvals=list(range(len(order))), ticktext=order, autorange="reversed",
                     showgrid=False, zeroline=False)
    fig.update_xaxes(type="log", tickvals=[0.6, 0.8, 1, 1.25, 1.5, 2, 2.5],
                     title="Odds ratio (log scale)")
    return _style(fig, 90 + 34 * len(order), legend=True)


# ------------------------------------------------------------------ prediction

def probability_scale(probability: float, benchmarks: dict[str, float],
                      categories: pd.DataFrame) -> go.Figure:
    """The prediction on a 0-60% scale with the illustrative categories and benchmarks."""
    top = max(0.60, min(1.0, np.ceil(probability * 10 + 0.5) / 10))
    fig = go.Figure()
    for c, color in zip(categories.itertuples(), ("#d8efec", "#a9d9d3", "#7fb3c4", "#6586a8")):
        high = top if c.high >= 1 else c.high
        fig.add_bar(x=[high - c.low], base=[c.low], y=["PD"], orientation="h", width=0.5,
                    marker={"color": color, "line": {"color": SURFACE, "width": 2},
                            "cornerradius": 0},
                    hovertemplate=(f"{c.category}: {c.low:.0%} "
                                   + ("or more" if c.high >= 1 else f"to {c.high:.0%}")
                                   + f"<br>{c.observed_rate:.1%} of {c.loans:,} test loans defaulted"
                                   "<extra></extra>"))
        fig.add_annotation(x=(c.low + high) / 2, y=-0.42, text=c.category, showarrow=False,
                           font={"size": 12, "color": MUTED})
    for i, (name, value) in enumerate(benchmarks.items()):
        fig.add_scatter(x=[value, value], y=[-0.25, 0.25], mode="lines",
                        line={"color": INK, "width": 1.5, "dash": "dot"},
                        hovertemplate=f"{name}: {value:.1%}<extra></extra>")
        fig.add_annotation(x=value, y=0.36 + 0.17 * i, text=f"{name} {value:.1%}", showarrow=False,
                           font={"size": 12, "color": MUTED})
    fig.add_scatter(x=[probability], y=["PD"], mode="markers",
                    marker={"size": 20, "color": ORANGE, "symbol": "diamond",
                            "line": {"color": SURFACE, "width": 2}},
                    hovertemplate=f"This borrower: {probability:.1%}<extra></extra>")
    fig.update_xaxes(range=[0, top], tickformat=".0%", showgrid=False,
                     title="Predicted probability of default")
    fig.update_yaxes(visible=False, range=[-0.55, 0.45 + 0.17 * len(benchmarks)])
    fig.update_layout(barmode="overlay")
    return _style(fig, 190)


def waterfall(contributions: pd.DataFrame, base: float, top: int = 10) -> go.Figure:
    """Steps in log-odds from the average loan to this borrower."""
    head, rest = contributions.head(top), contributions.iloc[top:]
    names = [f"{feature_label(f)}: {format_value(f, v)}" for f, v in zip(head.feature, head.value)]
    steps = head["shap_value"].tolist()
    if len(rest):
        names.append(f"{len(rest)} other inputs")
        steps.append(float(rest["shap_value"].sum()))
    end = base + sum(steps)
    starts = base + np.concatenate([[0.0], np.cumsum(steps)[:-1]])
    rows = ["Average loan", *names, "This borrower"]
    fig = go.Figure(go.Bar(
        y=names, x=steps, base=starts, orientation="h", text=[f"{s:+.2f}" for s in steps],
        textposition="outside", cliponaxis=False, constraintext="none",
        marker_color=[ORANGE if s > 0 else TEAL for s in steps],
        hovertemplate="%{y}<br><b>%{text}</b> log-odds<extra></extra>"))
    # the two totals are points, not bars: the axis does not start at zero
    fig.add_scatter(y=[rows[0], rows[-1]], x=[base, end], mode="markers+text",
                    text=[f"{base:.2f}", f"{end:.2f}"], textposition="middle right",
                    marker={"size": 13, "color": BLUE, "symbol": "diamond"},
                    hovertemplate="%{y}<br><b>%{text}</b> log-odds<extra></extra>")
    for i, x in enumerate([base, *(starts + np.array(steps))]):
        fig.add_shape(type="line", x0=x, x1=x, y0=i, y1=i + 1, layer="below",
                      line={"color": NEUTRAL, "width": 1})
    points = np.concatenate([starts, [end]])
    pad = 0.2 * max(np.ptp(points), 0.3)
    fig.update_xaxes(range=[points.min() - pad, points.max() + pad],
                     title="Log-odds, before calibration")
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=rows,
                     range=[len(rows) - 0.5, -0.5], showgrid=False)
    return _style(fig, 110 + 32 * len(names))


# ------------------------------------------------------------------ performance

SERIES_COLORS = {"final_model": TEAL, "candidate_model_independent": BLUE,
                 "logreg_baseline__full__all__none": ORANGE}


def curve(t: pd.DataFrame, labels: dict[str, str], kind: str, baseline: float) -> go.Figure:
    fig = go.Figure()
    roc = kind == "roc"
    names = ("False-positive rate", "Recall (true-positive rate)") if roc else ("Recall",
                                                                                "Precision")
    for model, label in labels.items():
        d = t[(t["curve"] == kind) & (t["model"] == model)]
        fig.add_scatter(x=d["x"], y=d["y"], mode="lines", name=label,
                        line={"color": SERIES_COLORS[model], "width": 2},
                        hovertemplate=f"{label}: %{{y:.1%}}<extra></extra>")
    fig.add_scatter(x=[0, 1], y=[0, 1] if roc else [baseline, baseline], mode="lines",
                    name="No skill", line={"color": NEUTRAL, "width": 1.5, "dash": "dash"},
                    hoverinfo="skip")
    fig.update_xaxes(title=names[0], tickformat=".0%", range=[0, 1], hoverformat=".0%")
    fig.update_yaxes(title=names[1], tickformat=".0%", range=[0, 1] if roc else [0, 0.7])
    fig.update_layout(hovermode="x unified")
    fig = _style(fig, 400, legend=True)
    fig.update_layout(hoverlabel={"bgcolor": SURFACE, "font": {"color": INK}},
                      margin={"t": 64})
    return fig


def metric_dots(t: pd.DataFrame, metric: str, title: str) -> go.Figure:
    """One metric with its 95% interval for each model; the final model is highlighted."""
    fig = go.Figure(go.Scatter(
        x=t[metric], y=t["label"], mode="markers",
        marker={"size": 11, "color": [TEAL if m == "final_model" else NEUTRAL for m in t["model"]]},
        error_x={"type": "data", "symmetric": False, "array": t[f"{metric}_ci_high"] - t[metric],
                 "arrayminus": t[metric] - t[f"{metric}_ci_low"], "color": MUTED, "thickness": 1.5,
                 "width": 4},
        customdata=np.stack([t[f"{metric}_ci_low"].map("{:.4f}".format),
                             t[f"{metric}_ci_high"].map("{:.4f}".format)], axis=-1),
        hovertemplate=("%{y}<br><b>%{x:.4f}</b> (95% CI %{customdata[0]} to %{customdata[1]})"
                       "<extra></extra>")))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title=title)
    return _style(fig, 270)


def confusion(tn: int, fp: int, fn: int, tp: int) -> go.Figure:
    z = [[tn, fp], [fn, tp]]
    n = tn + fp + fn + tp
    names = [["Repaid, not flagged", "Repaid, but flagged"],
             ["Defaulted, but missed", "Defaulted and flagged"]]
    text = [[f"<b>{v:,}</b><br>{v / n:.1%} of loans<br>{name}" for v, name in zip(row, r)]
            for row, r in zip(z, names)]
    fig = go.Figure(go.Heatmap(
        z=z, x=["Not flagged", "Flagged as higher risk"], y=["Repaid", "Defaulted"], text=text,
        texttemplate="%{text}", colorscale=[[0, "#e6f4f2"], [1, "#53b3aa"]], showscale=False,
        xgap=3, ygap=3, hovertemplate="%{text}<extra></extra>",
        textfont={"color": INK, "size": 13}))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="top")
    return _style(fig, 300)


def calibration(t: pd.DataFrame, labels: dict[str, str]) -> go.Figure:
    fig = go.Figure()
    top = 0.45
    fig.add_scatter(x=[0, top], y=[0, top], mode="lines", name="Perfect calibration",
                    line={"color": NEUTRAL, "width": 1.5, "dash": "dash"}, hoverinfo="skip")
    for model, label in labels.items():
        d = t[t["model"] == model]
        fig.add_scatter(
            x=d["mean_predicted"], y=d["observed_rate"], mode="lines+markers", name=label,
            line={"color": SERIES_COLORS[model], "width": 2}, marker={"size": 8},
            error_y={"type": "data", "symmetric": False,
                     "array": d["observed_ci_high"] - d["observed_rate"],
                     "arrayminus": d["observed_rate"] - d["observed_ci_low"], "thickness": 1,
                     "width": 3},
            customdata=d["loans"],
            hovertemplate=(f"{label}<br>predicted %{{x:.1%}}, observed <b>%{{y:.1%}}</b><br>"
                           "%{customdata:,} loans<extra></extra>"))
    fig.update_xaxes(title="Mean predicted probability", tickformat=".0%", range=[0, top])
    fig.update_yaxes(title="Observed default rate", tickformat=".0%", range=[0, top])
    fig = _style(fig, 400, legend=True)
    fig.update_layout(margin={"t": 64})
    return fig


def predicted_vs_observed(t: pd.DataFrame, segment: str, x_title: str) -> go.Figure:
    """Grouped bars: mean predicted PD beside the observed default rate."""
    fig = go.Figure()
    names = [category_label(s) for s in t[segment]]
    for column, name, color in (("mean_predicted", "Predicted", BLUE),
                                ("observed", "Observed", TEAL)):
        extra = {} if column == "mean_predicted" else {"error_y": {
            "type": "data", "symmetric": False, "array": t["ci_high"] - t["observed"],
            "arrayminus": t["observed"] - t["ci_low"], "color": INK, "thickness": 1.2, "width": 3}}
        fig.add_bar(x=names, y=t[column], name=name, marker_color=color, customdata=t["loans"],
                    hovertemplate=(f"%{{x}}<br>{name} <b>%{{y:.1%}}</b><br>%{{customdata:,}} test "
                                   "loans<extra></extra>"), **extra)
    fig.update_xaxes(type="category", title=x_title, showgrid=False)
    fig.update_yaxes(title="Default rate", tickformat=".0%", rangemode="tozero")
    fig.update_layout(barmode="group", bargroupgap=0.06)
    return _style(fig, 340, legend=True)


def threshold_lines(t: pd.DataFrame, threshold: float) -> go.Figure:
    fig = go.Figure()
    for column, name, color in (("recall", "Recall", TEAL), ("precision", "Precision", ORANGE),
                                ("flagged_share", "Share of loans flagged", BLUE)):
        fig.add_scatter(x=t["threshold"], y=t[column], mode="lines", name=name,
                        line={"color": color, "width": 2},
                        hovertemplate=f"{name}: %{{y:.1%}}<extra></extra>")
    _reference(fig, threshold, f"Illustrative threshold {threshold:.1%}", "x")
    fig.update_xaxes(title="Flag loans with a predicted probability of at least", tickformat=".0%",
                     hoverformat=".1%")
    fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
    fig.update_layout(hovermode="x unified")
    fig = _style(fig, 360, legend=True)
    fig.update_layout(hoverlabel={"bgcolor": SURFACE, "font": {"color": INK}})
    return fig


# ------------------------------------------------------------------ explainability

def importance(t: pd.DataFrame, top: int = 15) -> go.Figure:
    t = t.head(top)
    share = t["mean_abs_shap"] / t.attrs.get("total", t["mean_abs_shap"].sum())
    hover = [f"{feature_label(f)}<br><b>{v:.3f}</b> mean absolute SHAP value<br>{s:.1%} of the total"
             for f, v, s in zip(t["feature"], t["mean_abs_shap"], share)]
    return ranked_bars([feature_label(f) for f in t["feature"]], t["mean_abs_shap"], hover,
                       "Mean absolute SHAP value", ".2f")


def beeswarm(t: pd.DataFrame, features: list[str], loans_per_dot: int = 40) -> go.Figure:
    """One dot per ~40 loans that share a SHAP-value range and a feature-value fifth."""
    fig = go.Figure()
    points = {level: ([], [], []) for level in LEVELS}
    for row, f in enumerate(features):
        d = t[t["feature"] == f].sort_values(["bin", "value_level"])
        dots = np.maximum(1, np.round(d["loans"] / loans_per_dot)).astype(int)
        widest = dots.groupby(d["bin"]).sum().max()
        used: dict[int, int] = {}
        for r, n in zip(d.itertuples(), dots):
            for _ in range(n):
                k = used.get(r.bin, 0)
                used[r.bin] = k + 1
                offset = ((k + 1) // 2) * (1 if k % 2 else -1) / max(widest / 0.8, 14)
                x, y, h = points[r.value_level]
                x.append(r.shap_value)
                y.append(row + offset)
                h.append(f"{feature_label(f)}<br>SHAP value {r.shap_value:+.2f}, "
                         f"{LEVEL_TEXT[r.value_level]}<br>{r.loans:,} loans like this")
    for level in (1, 2, 3, 4, 5, 0):
        x, y, h = points[level]
        if x:
            fig.add_scattergl(x=x, y=y, mode="markers", name=LEVEL_NAMES[level], hovertext=h,
                              hoverinfo="text", marker={"size": 5, "color": LEVELS[level]})
    fig.add_vline(x=0, line={"color": MUTED, "width": 1})
    fig.update_yaxes(tickvals=list(range(len(features))),
                     ticktext=[feature_label(f) for f in features],
                     range=[len(features) - 0.4, -0.6], showgrid=False, zeroline=False)
    fig.update_xaxes(title="SHAP value")
    fig = _style(fig, 110 + 40 * len(features), legend=True)
    fig.update_layout(legend={"itemsizing": "constant", "xref": "container", "x": 0.02, "font": {"size": 12}},
                      margin={"t": 60})
    return fig


def dependence(t: pd.DataFrame, feature: str) -> go.Figure:
    """Mean SHAP value and 10-90% range across the values of one input."""
    title = "Mean SHAP value (log-odds)"
    if (t["category"].fillna("") != "").any():
        t = t.sort_values("mean_shap", ascending=False)
        fig = go.Figure(go.Bar(
            y=[category_label(c) for c in t["category"]], x=t["mean_shap"], orientation="h",
            marker_color=[ORANGE if v > 0 else TEAL for v in t["mean_shap"]],
            customdata=t["loans"],
            hovertemplate="%{y}<br><b>%{x:+.3f}</b><br>%{customdata:,} loans<extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(title=title)
        return _style(fig, max(260, 90 + 28 * len(t)))
    text = [format_value(feature, v) for v in t["value"]]
    fig = go.Figure()
    fig.add_scatter(x=t["value"], y=t["p90"], mode="lines", line={"width": 0}, hoverinfo="skip",
                    showlegend=False)
    fig.add_scatter(x=t["value"], y=t["p10"], mode="lines", line={"width": 0}, fill="tonexty",
                    fillcolor="rgba(13,148,136,0.15)", hoverinfo="skip", name="Middle 80% of loans")
    fig.add_scatter(x=t["value"], y=t["mean_shap"], mode="lines+markers", name="Mean",
                    line={"color": TEAL, "width": 2}, marker={"size": 8}, text=text,
                    customdata=t["loans"],
                    hovertemplate=("%{text}<br><b>%{y:+.3f}</b> mean SHAP value<br>%{customdata:,} "
                                   "loans<extra></extra>"))
    fig.add_hline(y=0, line={"color": MUTED, "width": 1})
    step = max(1, len(t) // 7)
    picked = t.iloc[::step]
    low, high = t["value"].min(), t["value"].max()
    ticks, last = [], -np.inf  # drop ticks that would overlap
    for v in picked["value"]:
        if v - last >= 0.09 * (high - low):
            ticks.append(v)
            last = v
    fig.update_xaxes(title=feature_label(feature), tickvals=ticks,
                     ticktext=[format_value(feature, v) for v in ticks])
    fig.update_yaxes(title=title)
    return _style(fig, 380, legend=True)


def concept_bars(full: pd.DataFrame, independent: pd.DataFrame) -> go.Figure:
    """Share of SHAP importance per risk-factor group, full beside independent model."""
    order = [c for c in full["concept"] if c != "Other features"] + ["Other features"]
    fig = go.Figure()
    for t, name, color in ((full, "With LendingClub grade and rate", TEAL),
                           (independent, "Without grade and rate", BLUE)):
        share = t.set_index("concept")["share"].reindex(order)
        fig.add_bar(y=order, x=share, orientation="h", name=name, marker_color=color,
                    hovertemplate=f"%{{y}}<br>{name}: <b>%{{x:.1%}}</b><extra></extra>")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title="Share of total SHAP importance", tickformat=".0%")
    fig.update_layout(barmode="group", bargroupgap=0.08)
    return _style(fig, 90 + 36 * len(order), legend=True)
