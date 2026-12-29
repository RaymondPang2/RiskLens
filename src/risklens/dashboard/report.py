"""Generate the four-page Power BI report (PBIR text format) and its theme."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from risklens.dashboard.measures import BY_NAME
from risklens.dashboard.semantic_model import MEASURE_TABLE, NAME, TABLE
from risklens.evaluation.holdout import EVALUATION_DIR

SCHEMA = "https://developer.microsoft.com/json-schemas/fabric/item/report"
VERSIONS = {"visualContainer": "2.4.0", "page": "2.0.0", "report": "3.0.0", "pagesMetadata": "1.0.0",
            "versionMetadata": "1.0.0"}
THEME_FILE = "RiskLensTheme.json"
WIDTH, HEIGHT, MARGIN, GAP = 1600, 900, 24, 14

BLUE, ORANGE, NAVY, GRAY = "#257de0", "#f47230", "#12355b", "#8a94a3"
INK, MUTED, SURFACE, CANVAS, LINE = "#1c2733", "#5b6675", "#ffffff", "#f3f5f8", "#dfe4ea"


# ------------------------------------------------------------------ PBIR building blocks

def lit(value) -> dict:
    """A literal formatting value in Power BI expression syntax."""
    if isinstance(value, bool):
        text = str(value).lower()
    elif isinstance(value, int | float):
        text = f"{value}D"
    else:
        text = "'" + value.replace("'", "''") + "'"
    return {"expr": {"Literal": {"Value": text}}}


def color(hex_code: str) -> dict:
    return {"solid": {"color": lit(hex_code)}}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:45]


def field(ref: str) -> dict:
    """``Table[Column]`` or a measure name -> field expression. Unknown names raise."""
    match = re.fullmatch(r"(.+)\[(.+)\]", ref)
    if match and match[1] in TABLE:
        table, column = match.groups()
        if column not in {c.name for c in TABLE[table].cols}:
            raise KeyError(f"no column {ref}")
        kind, entity, prop = "Column", table, column
    else:
        kind, entity, prop = "Measure", MEASURE_TABLE, BY_NAME[ref].name
    return {kind: {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}}


def _projection(ref: str, active: bool = False) -> dict:
    f = field(ref)
    body = next(iter(f.values()))
    entity, prop = body["Expression"]["SourceRef"]["Entity"], body["Property"]
    out = {"field": f, "queryRef": f"{entity}.{prop}", "nativeQueryRef": prop}
    return out | {"active": True} if active else out


def visual(kind: str, box: tuple, title: str, roles: dict[str, list[str]], *, subtitle: str = "",
           sort: tuple[str, str] | None = None, objects: dict | None = None,
           curve: str | None = None, top: int | None = None, sync: str | None = None,
           alt: str = "") -> dict:
    """One visual container. ``roles`` maps a field well to field references; the first
    field of a multi-field category is the starting drill level."""
    x, y, w, h = box
    state = {role: {"projections": [_projection(r, active=role in ("Category", "Rows") and i == 0)
                                    for i, r in enumerate(refs)]} for role, refs in roles.items()}
    container = {"title": [{"properties": {"show": lit(True), "text": lit(title)}}],
                 "general": [{"properties": {"altText": lit(alt or f"{title}. {subtitle}")}}]}
    if subtitle:
        container["subTitle"] = [{"properties": {"show": lit(True), "text": lit(subtitle)}}]
    body = {"visualType": kind, "query": {"queryState": state}, "visualContainerObjects": container,
            "drillFilterOtherVisuals": True}
    if sort:
        body["query"]["sortDefinition"] = {"sort": [{"field": field(sort[0]), "direction": sort[1]}],
                                           "isDefaultSort": False}
    if objects:
        body["objects"] = objects
    if sync:
        body["syncGroup"] = {"groupName": sync, "fieldChanges": True, "filterChanges": True}
    out = {"$schema": f"{SCHEMA}/definition/visualContainer/{VERSIONS['visualContainer']}/schema.json",
           "name": _slug(f"{kind}_{title}"),
           "position": {"x": x, "y": y, "z": 0, "width": w, "height": h, "tabOrder": 0},
           "visual": body}
    if curve:
        out["filterConfig"] = {"filters": [_in_filter("Model Curves", "Curve", f"'{curve}'")]}
    if top:
        out["filterConfig"] = {"filters": [_at_most("Feature Importance", "Importance Rank", top)]}
    return out


def _filter(table: str, column: str, kind: str, condition: dict) -> dict:
    return {"name": _slug(f"filter_{table}_{column}"), "field": field(f"{table}[{column}]"),
            "type": kind, "filter": {
                "Version": 2, "From": [{"Name": "t", "Entity": table, "Type": 0}],
                "Where": [{"Condition": condition}]}}


def _filter_column(column: str) -> dict:
    return {"Column": {"Expression": {"SourceRef": {"Source": "t"}}, "Property": column}}


def _in_filter(table: str, column: str, value: str) -> dict:
    return _filter(table, column, "Categorical", {"In": {
        "Expressions": [_filter_column(column)], "Values": [[{"Literal": {"Value": value}}]]}})


def _at_most(table: str, column: str, value: int) -> dict:
    return _filter(table, column, "Advanced", {"Comparison": {
        "ComparisonKind": 4, "Left": _filter_column(column),  # 4 = less than or equal
        "Right": {"Literal": {"Value": f"{value}L"}}}})


def textbox(name: str, box: tuple, paragraphs: list[list[tuple[str, dict]]], card: bool = False) -> dict:
    x, y, w, h = box
    runs = [{"textRuns": [{"value": v, "textStyle": s} for v, s in p]} for p in paragraphs]
    chrome = {k: [{"properties": {"show": lit(card)}}] for k in ("background", "border")}
    return {"$schema": f"{SCHEMA}/definition/visualContainer/{VERSIONS['visualContainer']}/schema.json",
            "name": _slug(f"text_{name}"),
            "position": {"x": x, "y": y, "z": 0, "width": w, "height": h, "tabOrder": 0},
            "visual": {"visualType": "textbox", "objects": {
                "general": [{"properties": {"paragraphs": runs}}]},
                "visualContainerObjects": chrome, "drillFilterOtherVisuals": True}}


# ------------------------------------------------------------------ shared layout

def header(title: str, question: str) -> dict:
    return textbox("header", (MARGIN, 12, 760, 72), [
        [(title, {"fontFamily": "Segoe UI Semibold", "fontSize": "20pt", "color": INK})],
        [(question, {"fontFamily": "Segoe UI", "fontSize": "11pt", "color": MUTED})]])


def slicers() -> list[dict]:
    """Five slicers in one row, synchronized across the first three pages."""
    specs = (("Issue date", "Date[Date]", 268, "Between"), ("Grade", "Grade[Grade]", 100, "Dropdown"),
             ("Purpose", "Purpose[Purpose]", 140, "Dropdown"),
             ("Income", "Income Band[Income Band]", 130, "Dropdown"), ("Term", "Term[Term]", 110, "Dropdown"))
    out, x = [], WIDTH - MARGIN - sum(s[2] for s in specs) - 8 * (len(specs) - 1)
    for title, ref, w, mode in specs:
        out.append(visual("slicer", (x, 12, w, 72), title, {"Values": [ref]}, sync=title, objects={
            "data": [{"properties": {"mode": lit(mode)}}],
            "header": [{"properties": {"show": lit(False)}}],
            "slider": [{"properties": {"show": lit(False)}}]}, alt=f"Filter by {title.lower()}"))
        x += w + 8
    return out


def _labels(units: float, precision: int) -> dict:
    """Data labels in fixed display units (1 = every digit), so small values do not read as zero."""
    return {"labels": [{"properties": {"show": lit(True), "labelDisplayUnits": lit(units),
                                       "labelPrecision": lit(precision)}}]}


THOUSAND, MILLION, BILLION = 1e3, 1e6, 1e9
KPI_UNITS = {"Total Originated Principal": _labels(BILLION, 1),
             "Outstanding Principal at Snapshot": _labels(BILLION, 1),
             **{m: _labels(1, 0) for m in ("Total Loans", "Average Loan Amount", "Mature-Cohort Loans",
                                           "Observed Defaults", "High-Risk Loans")}}
EVERY_CATEGORY = {"categoryAxis": [{"properties": {"axisType": lit("Categorical")}}]}
#: Room for long category names (percent of the chart width).
WIDE_NAMES = {"categoryAxis": [{"properties": {"maxMarginFactor": lit(45)}}]}


def kpis(cards: list[tuple[str, str, str]], y: int = 94, h: int = 112) -> list[dict]:
    """A row of KPI cards: (measure, title, what the number covers)."""
    w = (WIDTH - 2 * MARGIN - GAP * (len(cards) - 1)) / len(cards)
    return [visual("card", (round(MARGIN + i * (w + GAP), 1), y, round(w, 1), h), title,
                   {"Values": [measure]}, subtitle=note, objects=KPI_UNITS.get(measure)) for i, (measure, title, note) in enumerate(cards)]


def grid(row: int, widths: list[float], top: int = 220, split: float = 0.5) -> list[tuple]:
    """Boxes for one of two chart rows; ``widths`` are relative, ``split`` is the top row's height share."""
    free = HEIGHT - top - MARGIN - GAP
    y, h = (top, free * split) if row == 0 else (top + free * split + GAP, free * (1 - split))
    usable = WIDTH - 2 * MARGIN - GAP * (len(widths) - 1)
    x, boxes = float(MARGIN), []
    for w in widths:
        px = usable * w / sum(widths)
        boxes.append((round(x, 1), round(y, 1), round(px, 1), round(h, 1)))
        x += px + GAP
    return boxes


def fill(hex_code: str, labels: bool = True) -> dict:
    return {"dataPoint": [{"properties": {"fill": color(hex_code)}}],
            "labels": [{"properties": {"show": lit(labels)}}]}


def series_fill(colors: dict[str, str], ref: str | None = None) -> dict:
    """Fixed color per series: measure names, or values of the column ``ref``."""
    points = []
    for key, hex_code in colors.items():
        if ref is None:
            selector = {"metadata": f"{MEASURE_TABLE}.{key}"}
        else:
            selector = {"data": [{"scopeId": {"Comparison": {
                "ComparisonKind": 0, "Left": field(ref), "Right": {"Literal": {"Value": f"'{key}'"}}}}}]}
        points.append({"properties": {"fill": color(hex_code)}, "selector": selector})
    return {"dataPoint": points, "labels": [{"properties": {"show": lit(False)}}],
            "legend": [{"properties": {"show": lit(True), "position": lit("Top"),
                                       "showTitle": lit(False)}}]}


def axis(name: str, **props) -> dict:
    return {name: [{"properties": {k: lit(v) for k, v in props.items()}}]}


RATE_TIPS = ["Mature-Cohort Loans", "Observed Defaults", "Default Rate CI Low", "Default Rate CI High"]
VOLUME_TIPS = ["Total Loans", "Average Loan Amount", "Average Interest Rate"]
TEST_TIPS = ["Scored Test Loans", "Predicted Minus Observed"]


def rate_chart(box, title: str, ref: list[str], *, bars: bool = False, sort=None,
               note: str = "Mature cohort only") -> dict:
    return visual("clusteredBarChart" if bars else "clusteredColumnChart", box, title,
                  {"Category": ref, "Y": ["Observed Default Rate"], "Tooltips": RATE_TIPS},
                  subtitle=note, sort=sort or (ref[0], "Ascending"),
                  objects=fill(ORANGE) | (WIDE_NAMES if bars else {}))


# ------------------------------------------------------------------ pages

def page_overview() -> list[dict]:
    a, b = grid(0, [1.75, 1]), grid(1, [1.1, 0.85, 1.5])
    return [
        header("Executive Overview", "How much was lent, to whom, and how did it perform?"), *slicers(),
        *kpis([("Total Loans", "Total loans", "All loans issued 2007-2018"),
               ("Total Originated Principal", "Originated principal", "Lent at origination, not balance owed"),
               ("Average Loan Amount", "Average loan", "All loans"),
               ("Observed Default Rate", "Observed default rate", "Mature cohort only"),
               ("Outstanding Principal at Snapshot", "Principal still owed", "At the 2019-03 snapshot")]),
        visual("clusteredColumnChart", a[0], "Originated principal by issue date",
               {"Category": ["Date[Year]", "Date[Quarter]", "Date[Month]"],
                "Y": ["Total Originated Principal"], "Tooltips": [*VOLUME_TIPS, "YoY Origination Growth"]},
               subtitle="All loans. Drill down for quarters and months", sort=("Date[Year]", "Ascending"),
               objects=fill(BLUE) | _labels(MILLION, 0) | EVERY_CATEGORY),
        visual("clusteredBarChart", a[1], "Which loans can enter a default rate?",
               {"Category": ["Population[Population]"], "Y": ["Total Loans"],
                "Tooltips": ["Total Originated Principal", "Outstanding Principal at Snapshot"]},
               subtitle="All loans. Only the mature cohort counts",
               sort=("Total Loans", "Descending"), objects=fill(BLUE) | _labels(1, 0) | WIDE_NAMES),
        visual("clusteredBarChart", b[0], "Share of originated principal by purpose",
               {"Category": ["Purpose[Purpose Group]", "Purpose[Purpose]"],
                "Y": ["Portfolio Concentration %"], "Tooltips": ["Total Originated Principal", *VOLUME_TIPS]},
               subtitle="All loans. Drill down from group to purpose",
               sort=("Portfolio Concentration %", "Descending"), objects=fill(BLUE)),
        visual("clusteredColumnChart", b[1], "Share of originated principal by grade",
               {"Category": ["Grade[Grade]", "Grade[Sub-Grade]"], "Y": ["Portfolio Concentration %"],
                "Tooltips": ["Total Originated Principal", *VOLUME_TIPS]},
               subtitle="All loans. Drill down to sub-grade", sort=("Grade[Grade]", "Ascending"),
               objects=fill(BLUE)),
        visual("clusteredColumnChart", b[2], "Year-over-year growth in originations",
               {"Category": ["Date[Year]"], "Y": ["YoY Origination Growth"],
                "Tooltips": ["Total Originated Principal", "Originated Principal, Prior Year"]},
               subtitle="All loans. 2008 is blank: 2007 covers 7 months", sort=("Date[Year]", "Ascending"),
               objects=fill(BLUE) | _labels(1, 1) | EVERY_CATEGORY),
    ]


def page_credit_risk() -> list[dict]:
    a, b = grid(0, [0.85, 1.1, 1.05], split=0.385), grid(1, [1.2, 1.1, 1], split=0.385)
    return [
        header("Credit Risk Analysis", "Which loans default most, and where does the risk concentrate?"),
        *slicers(),
        *kpis([("Mature-Cohort Loans", "Mature loans", "Final outcome known"),
               ("Observed Defaults", "Observed defaults", "Charged Off or Default"),
               ("Observed Default Rate", "Observed default rate", "Defaults / mature loans"),
               ("Mature Share of Loans", "Share of loans that matured", "Mature loans / all loans"),
               ("Average Interest Rate", "Average interest rate", "All loans"),
               ("Average DTI", "Average debt-to-income", "All loans with a valid DTI")]),
        rate_chart(a[0], "Default rate by credit grade", ["Grade[Grade]", "Grade[Sub-Grade]"]),
        rate_chart(a[1], "Default rate by income", ["Income Band[Income Band]"]),
        rate_chart(a[2], "Default rate by debt-to-income", ["DTI Band[DTI Band]"]),
        visual("lineChart", b[0], "Default rate by issue year and term",
               {"Category": ["Date[Year]"], "Series": ["Term[Term]"], "Y": ["Observed Default Rate"],
                "Tooltips": RATE_TIPS},
               subtitle="Mature cohort only: 36 months to 2015-09, 60 months to 2013-09",
               sort=("Date[Year]", "Ascending"),
               objects=series_fill({"36 months": BLUE, "60 months": NAVY}, "Term[Term]")
               | EVERY_CATEGORY | axis("valueAxis", start=0)),
        rate_chart(b[1], "Default rate by loan purpose", ["Purpose[Purpose]"], bars=True,
                   sort=("Observed Default Rate", "Descending")),
        visual("clusteredColumnChart", b[2], "Where is risk concentrated?",
               {"Category": ["Grade[Grade]"], "Y": ["Share of Mature Loans", "Share of Defaults"],
                "Tooltips": ["Mature-Cohort Loans", "Observed Defaults"]},
               subtitle="Mature cohort only. Orange above blue: more than its share of defaults",
               sort=("Grade[Grade]", "Ascending"),
               objects=series_fill({"Share of Mature Loans": BLUE, "Share of Defaults": ORANGE})),
    ]


def page_segmentation() -> list[dict]:
    a, b = grid(0, [1.1, 1, 1.1, 0.9]), grid(1, [1, 1.5])
    return [
        header("Borrower Risk Segmentation", "Who are the borrowers, and does predicted risk match outcomes?"),
        *slicers(),
        *kpis([("Average Predicted PD", "Average predicted PD", "Test split: 36-month, 2015-05 to 09"),
               ("Observed Default Rate (Test)", "Observed default rate", "Same test loans"),
               ("Predicted Minus Observed", "Predicted minus observed", "Percentage points, test split"),
               ("High-Risk Loans", "High-risk loans", f"PD of {test_metrics()['threshold']:.1%}+, illustrative, test split"),
               ("High-Risk Share", "Share flagged high risk", "Of scored test loans")]),
        visual("clusteredBarChart", a[0], "Loans by borrower income",
               {"Category": ["Income Band[Income Band]"], "Y": ["Total Loans"],
                "Tooltips": ["Total Originated Principal", "Average Loan Amount", "Average DTI"]},
               subtitle="All loans. Income is self-reported",
               sort=("Income Band[Income Band]", "Ascending"), objects=fill(BLUE) | _labels(THOUSAND, 0)),
        rate_chart(a[1], "Default rate by loan-to-income", ["Loan-to-Income Band[Loan-to-Income Band]"]),
        rate_chart(a[2], "Default rate by credit utilization", ["Utilization Band[Utilization Band]"]),
        rate_chart(a[3], "Default rate by recent delinquencies",
                   ["Delinquency Band[Delinquency Band]"], note="Mature cohort only. Prior 2 years"),
        visual("clusteredColumnChart", b[0], "Loans by predicted risk band",
               {"Category": ["PD Band[PD Band]"], "Y": ["Scored Test Loans"], "Tooltips": [
                   "Average Predicted PD", "Observed Default Rate (Test)"]},
               subtitle="Test split only", sort=("PD Band[PD Band]", "Ascending"),
               objects=fill(BLUE) | _labels(1, 0)),
        visual("clusteredColumnChart", b[1], "Predicted versus observed default rate by risk band",
               {"Category": ["PD Band[PD Band]"], "Y": ["Average Predicted PD", "Observed Default Rate (Test)"],
                "Tooltips": TEST_TIPS},
               subtitle="Test split only. Matching bars mean well-calibrated probabilities",
               sort=("PD Band[PD Band]", "Ascending"),
               objects=series_fill({"Average Predicted PD": BLUE, "Observed Default Rate (Test)": ORANGE})
               | _labels(1, 1)),
    ]


def _curve_chart(box, title: str, subtitle: str, curve: str, colors: dict, x: str, y: str) -> dict:
    axes = axis("categoryAxis", axisType="Scalar", showAxisTitle=True, titleText=x, titleFontSize=10) | axis(
        "valueAxis", showAxisTitle=True, titleText=y, titleFontSize=10, start=0)
    return visual("lineChart", box, title, {"Category": ["Model Curves[X]"], "Series": ["Model Curves[Series]"],
                                            "Y": ["Curve Value"]},
                  subtitle=subtitle, sort=("Model Curves[X]", "Ascending"), curve=curve,
                  objects=series_fill(colors, "Model Curves[Series]") | axes)


def test_metrics() -> pd.Series:
    """Phase 7 test metrics at the frozen threshold, for numbers quoted in captions."""
    return pd.read_csv(EVALUATION_DIR / "test_metrics.csv").set_index("threshold_name").loc["frozen"]


def limitations() -> list[str]:
    """Model limitations, with every number read from the Phase 7 tables."""
    m = test_metrics()
    s = pd.read_csv(EVALUATION_DIR / "test_segments.csv").set_index(["dimension", "segment"])
    low = s.loc[("income", "<$30k")]
    return [
        "Tested on 36-month loans only. Predictions for 60-month loans are unverified.",
        ("Approved loans only, issued 2015-05 to 2015-09. Results may not hold for other applicants "
        "or economic conditions."),
        (f"Weaker below $30k income: ROC-AUC {low['roc_auc']:.3f}, and "
        f"{low['false_positive_rate']:.1%} of repaid loans are flagged."),
        f"The {m['threshold']:.1%} threshold rests on assumed costs. It is not a lending rule.",
        ("Grade and interest rate carry LendingClub's own past judgement. Fairness cannot be "
        "tested with these data."),
        "SHAP shows association with the prediction, not cause.",
    ]


def page_model() -> list[dict]:
    a, b = grid(0, [1, 1, 1, 1.25], split=0.58), grid(1, [2.05, 0.9, 1.35], split=0.58)
    m = test_metrics()
    at = f"At the {m['threshold']:.1%} threshold"
    lines = {"Final model": BLUE, "Logistic regression": NAVY, "No skill": GRAY}
    body = {"fontFamily": "Segoe UI", "fontSize": "10.5pt", "color": INK}
    bold = body | {"fontFamily": "Segoe UI Semibold", "fontSize": "12pt"}
    return [
        header("Machine Learning Performance",
               "How well does the frozen model rank and price risk on loans it never saw?"),
        textbox("scope", (WIDTH - MARGIN - 700, 24, 700, 50), [[(
            (f"Final XGBoost model on the held-out test split: {int(m['loans']):,} 36-month loans issued 2015-05 to "
            "2015-09. Slicers on other pages do not apply here."),
            {"fontFamily": "Segoe UI", "fontSize": "10pt", "color": MUTED})]]),
        *kpis([("Test ROC-AUC", "ROC-AUC", "0.5 is no skill"), ("Test PR-AUC", "PR-AUC", f"No skill: {m['observed_rate']:.3f}"),
               ("Precision", "Precision", at), ("Recall", "Recall", at),
               ("F1-Score", "F1-score", at), ("Test Brier Score", "Brier score", "Lower is better")]),
        _curve_chart(a[0], "ROC curve", "Test split", "roc", lines, "False-positive rate", "True-positive rate"),
        _curve_chart(a[1], "Precision-recall curve", "Test split", "pr", lines, "Recall", "Precision"),
        _curve_chart(a[2], "Probability calibration", "Test split, ten equal groups by PD", "calibration",
                     {"Observed default rate": ORANGE, "Perfect calibration": GRAY},
                     "Mean predicted PD", "Observed default rate"),
        visual("clusteredBarChart", a[3], "Top 10 features by SHAP importance",
               {"Category": ["Feature Importance[Feature]"], "Y": ["Mean Absolute SHAP"]},
               subtitle="Mean effect on log-odds, 20,000 validation loans",
               sort=("Mean Absolute SHAP", "Descending"), top=10, objects=fill(BLUE) | WIDE_NAMES),
        visual("tableEx", b[0], "Model comparison", {"Values": [f"Model Comparison[{c}]" for c in (
            "Model", "Validation ROC-AUC", "Test ROC-AUC", "Test PR-AUC", "KS", "Log Loss", "Brier Score")]},
               subtitle="Lower is better for log loss and Brier score",
               sort=("Model Comparison[Model]", "Ascending"),
               objects={"total": [{"properties": {"totals": lit(False)}}]}),
        visual("pivotTable", b[1], "Confusion matrix", {
            "Rows": ["Test Predictions[Actual Outcome]"], "Columns": ["Test Predictions[Model Flag]"],
            "Values": ["Scored Test Loans"]}, subtitle=f"Test loans, flagged at a PD of {m['threshold']:.1%} or more"),
        textbox("limitations", b[2], [[("Model limitations", bold)],
                                      *([("•  " + t, body)] for t in limitations())], card=True),
    ]


PAGES = (("overview", "Executive Overview", page_overview),
         ("credit_risk", "Credit Risk Analysis", page_credit_risk),
         ("segmentation", "Borrower Risk Segmentation", page_segmentation),
         ("model", "Machine Learning Performance", page_model))


# ------------------------------------------------------------------ theme and files

def theme() -> dict:
    text = {"fontFace": "Segoe UI", "color": INK}
    return {
        "name": "RiskLens", "dataColors": [BLUE, ORANGE, NAVY, GRAY, "#7fb2ee", "#f9b48f", "#4f6f95", "#c3cad4"],
        "background": SURFACE, "foreground": INK, "tableAccent": BLUE,
        "good": BLUE, "neutral": GRAY, "bad": ORANGE, "maximum": BLUE, "center": LINE, "minimum": "#dbe9fb",
        "textClasses": {
            "title": text | {"fontSize": 12, "fontFace": "Segoe UI Semibold"},
            "label": text | {"fontSize": 10, "color": MUTED},
            "callout": text | {"fontSize": 24, "fontFace": "Segoe UI Semibold"},
            "header": text | {"fontSize": 11, "fontFace": "Segoe UI Semibold"}},
        "visualStyles": {
            "*": {"*": {
                "background": [{"show": True, "color": {"solid": {"color": SURFACE}}, "transparency": 0}],
                "border": [{"show": True, "color": {"solid": {"color": LINE}}, "radius": 6}],
                "title": [{"show": True, "fontSize": 12, "bold": False, "titleWrap": True,
                           "fontColor": {"solid": {"color": INK}}}],
                "subTitle": [{"fontSize": 9, "titleWrap": True, "fontColor": {"solid": {"color": MUTED}}}],
                "categoryAxis": [{"showAxisTitle": False, "gridlineShow": False, "fontSize": 9}],
                "valueAxis": [{"showAxisTitle": False, "gridlineShow": True, "fontSize": 9,
                               "gridlineColor": {"solid": {"color": "#edf0f4"}}}],
                "labels": [{"fontSize": 9, "color": {"solid": {"color": INK}}}],
                "legend": [{"fontSize": 9}]}},
            "card": {"*": {"categoryLabels": [{"show": False}],
                           "labels": [{"fontSize": 24, "color": {"solid": {"color": INK}}}]}},
            **{kind: {"*": {part: [{"fontSize": 9}] for part in (
                "columnHeaders", "rowHeaders", "values", "total", "subTotals", "grandTotal")}}
               for kind in ("tableEx", "pivotTable")},
            "lineChart": {"*": {"lineStyles": [{"strokeWidth": 2}]}},
            "slicer": {"*": {"title": [{"show": True, "fontSize": 9}]}},
            "page": {"*": {"background": [{"color": {"solid": {"color": CANVAS}}, "transparency": 0}]}}},
    }


def files() -> dict[str, str]:
    """Relative path -> content of every report file."""
    base = f"{NAME}.Report"

    def schema(kind: str) -> str:
        return f"{SCHEMA}/definition/{kind}/{VERSIONS[kind]}/schema.json"

    out: dict[str, dict] = {
        f"{NAME}.pbip": {
            "$schema": "https://developer.microsoft.com/json-schemas/fabric/pbip/pbipProperties/1.0.0/schema.json",
            "version": "1.0", "artifacts": [{"report": {"path": base}}],
            "settings": {"enableAutoRecovery": True}},
        f"{base}/definition.pbir": {
            "$schema": f"{SCHEMA}/definitionProperties/2.0.0/schema.json", "version": "4.0",
            "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}}},
        f"{base}/definition/version.json": {"$schema": schema("versionMetadata"), "version": "2.0.0"},
        f"{base}/definition/report.json": {
            "$schema": schema("report"),
            "themeCollection": {"customTheme": {"name": THEME_FILE, "type": "RegisteredResources",
                                                "reportVersionAtImport": {
                                                    "visual": VERSIONS["visualContainer"],
                                                    "page": VERSIONS["page"], "report": VERSIONS["report"]}}},
            "resourcePackages": [{"name": "RegisteredResources", "type": "RegisteredResources", "items": [
                {"name": THEME_FILE, "path": THEME_FILE, "type": "CustomTheme"}]}],
            # viewers can export chart totals but never the underlying loans
            "settings": {"exportDataMode": "AllowSummarized", "useEnhancedTooltips": True,
                         "defaultFilterActionIsDataFilter": True, "defaultDrillFilterOtherVisuals": True}},
        f"{base}/definition/pages/pages.json": {
            "$schema": schema("pagesMetadata"), "pageOrder": [p[0] for p in PAGES],
            "activePageName": PAGES[0][0]},
        f"{base}/StaticResources/RegisteredResources/{THEME_FILE}": theme(),
    }
    for key, title, build in PAGES:
        folder = f"{base}/definition/pages/{key}"
        out[f"{folder}/page.json"] = {"$schema": schema("page"), "name": key, "displayName": title,
                                      "displayOption": "FitToPage", "height": HEIGHT, "width": WIDTH}
        for order, v in enumerate(build()):
            v["position"] |= {"z": order * 1000, "tabOrder": order * 1000}
            path = f"{folder}/visuals/{v['name']}/visual.json"
            if path in out:
                raise ValueError(f"duplicate visual {path}")
            out[path] = v
    return {k: json.dumps(v, indent=2, ensure_ascii=False) + "\n" for k, v in out.items()}


def write(root: Path) -> list[Path]:
    written = []
    for rel, content in files().items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        written.append(path)
    return written
