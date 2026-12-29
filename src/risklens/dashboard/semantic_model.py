"""Generate the Power BI semantic model (star schema) as TMDL text files."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from risklens.dashboard.measures import MEASURES

NAME = "RiskLens"
MEASURE_TABLE = "_Measures"


@dataclass(frozen=True)
class Col:
    name: str
    source: str
    type: str = "string"  # TMDL data type
    fmt: str | None = None
    hidden: bool = False
    key: bool = False
    sort_by: str | None = None


@dataclass(frozen=True)
class Table:
    name: str
    view: str
    description: str
    cols: tuple[Col, ...]
    band_type: str | None = None  # rows of vw_pbi_dim_band to keep
    is_date: bool = False
    hierarchies: dict = field(default_factory=dict)


def _band(name: str, band_type: str, what: str) -> Table:
    return Table(name, "vw_pbi_dim_band", f"Fixed bands of {what}.", (
        Col("Band Key", "band_order", "int64", hidden=True, key=True),
        Col(name, "band_label", sort_by="Band Key")), band_type=band_type)


_KEYS = (
    Col("Issue Date", "issue_date", "dateTime", "yyyy-mm-dd", hidden=True),
    Col("Sub-Grade Key", "sub_grade", hidden=True), Col("Purpose Key", "purpose", hidden=True),
    Col("State Key", "state_code", hidden=True), Col("Term Key", "term_months", "int64", hidden=True),
    Col("Income Band Key", "income_band_order", "int64", hidden=True),
    Col("DTI Band Key", "dti_band_order", "int64", hidden=True),
    Col("Loan Amount Band Key", "loan_amount_band_order", "int64", hidden=True),
    Col("Loan-to-Income Band Key", "loan_to_income_band_order", "int64", hidden=True),
    Col("Utilization Band Key", "revol_util_band_order", "int64", hidden=True),
    Col("Delinquency Band Key", "delinq_band_order", "int64", hidden=True),
)

TABLES = (
    Table("Loans", "vw_pbi_fact_loan",
          "Fact: full historical portfolio, one row per loan. Default Flag is blank unless the loan "
          "is in the mature cohort.",
          (*_KEYS, Col("Population Key", "population_status", hidden=True),
           Col("Outcome", "outcome", hidden=True),
           Col("Loan Amount", "loan_amount", "double", hidden=True),
           Col("Interest Rate", "interest_rate", "double", hidden=True),
           Col("DTI", "dti", "double", hidden=True),
           Col("Outstanding Principal", "outstanding_principal", "double", hidden=True),
           Col("Default Flag", "default_flag", "int64", hidden=True))),
    Table("Test Predictions", "vw_pbi_fact_test_score",
          "Fact: the 114,159 loans of the Phase 7 test split with their frozen predicted PD. "
          "Separate from Loans so that model results never mix with the portfolio.",
          (*_KEYS, Col("PD Band Key", "pd_band_order", "int64", hidden=True),
           Col("Predicted PD", "predicted_pd", "double", hidden=True),
           Col("Default Flag", "default_flag", "int64", hidden=True),
           Col("Actual Outcome", "actual_outcome"), Col("Model Flag", "model_flag"))),
    Table("Date", "vw_pbi_dim_date", "Daily calendar, 2007 to 2018. Loans join on the first day of "
          "their issue month.", (
              Col("Date", "date", "dateTime", "yyyy-mm-dd", key=True),
              Col("Year", "year", "int64", "0"), Col("Quarter", "quarter"),
              Col("Month", "month", sort_by="Month Number"),
              Col("Month Number", "month_number", "int64", "0", hidden=True),
              Col("Month Start", "month_start", "dateTime", "mmm yyyy")),
          is_date=True, hierarchies={"Calendar": ("Year", "Quarter", "Month")}),
    Table("Grade", "vw_pbi_dim_grade", "LendingClub credit grade and sub-grade.", (
        Col("Sub-Grade", "sub_grade", key=True, sort_by="Sub-Grade Order"), Col("Grade", "grade"),
        Col("Sub-Grade Order", "sub_grade_order", "int64", hidden=True)),
          hierarchies={"Credit Grade": ("Grade", "Sub-Grade")}),
    Table("Purpose", "dim_purpose", "Stated loan purpose.", (
        Col("Purpose Key", "purpose", hidden=True, key=True), Col("Purpose", "purpose_label"),
        Col("Purpose Group", "purpose_group")),
          hierarchies={"Loan Purpose": ("Purpose Group", "Purpose")}),
    Table("State", "dim_state", "US state and Census region.", (
        Col("State Key", "state_code", key=True), Col("State", "state_name"),
        Col("Census Region", "census_region")), hierarchies={"Geography": ("Census Region", "State")}),
    Table("Term", "vw_pbi_dim_term", "Contract length.", (
        Col("Term Key", "term_months", "int64", hidden=True, key=True),
        Col("Term", "term", sort_by="Term Key"))),
    _band("Income Band", "income", "self-reported annual income"),
    _band("DTI Band", "dti", "debt-to-income ratio, excluding the new loan"),
    _band("Loan Amount Band", "loan_amount", "requested loan amount"),
    _band("Loan-to-Income Band", "loan_to_income", "loan amount as a share of annual income"),
    _band("Utilization Band", "revol_util", "revolving credit utilization"),
    _band("Delinquency Band", "delinq_2yrs", "delinquencies in the two years before application"),
    _band("PD Band", "predicted_pd", "predicted probability of default"),
    Table("Population", "vw_pbi_dim_population", "Why a loan may or may not enter a default rate.", (
        Col("Population Key", "population_status", hidden=True, key=True),
        Col("Population Order", "population_order", "int64", hidden=True),
        Col("Population", "population", sort_by="Population Order"),
        Col("Is Mature Cohort", "is_mature_cohort", "boolean"))),
    Table("Model Info", "model_info", "One row: frozen final model and its Phase 7 test metrics.", (
        Col("Model", "model_label"), Col("PD Threshold", "pd_threshold", "double", "0.0%"),
        Col("ROC-AUC", "roc_auc", "double", "0.0000"), Col("PR-AUC", "pr_auc", "double", "0.0000"),
        Col("Brier Score", "brier", "double", "0.0000"))),
    Table("Model Comparison", "model_comparison", "Phase 7 comparison models.", (
        Col("Model Order", "model_order", "int64", hidden=True, key=True),
        Col("Model", "model_label", sort_by="Model Order"),
        Col("Validation ROC-AUC", "validation_roc_auc", "double", "0.0000"),
        Col("Test ROC-AUC", "test_roc_auc", "double", "0.0000"),
        Col("Test PR-AUC", "test_pr_auc", "double", "0.0000"),
        Col("KS", "test_ks", "double", "0.0000"), Col("Log Loss", "test_log_loss", "double", "0.0000"),
        Col("Brier Score", "test_brier", "double", "0.0000"))),
    Table("Model Curves", "model_curve", "ROC, precision-recall and calibration points (test split).", (
        Col("Curve", "curve"), Col("Series", "series", sort_by="Series Order"),
        Col("Series Order", "series_order", "int64", hidden=True),
        Col("X", "x", "double", "0.00"), Col("Y", "y", "double", "0.000", hidden=True))),
    Table("Feature Importance", "model_feature_importance", "Global SHAP importance per model input.", (
        Col("Importance Rank", "importance_rank", "int64", key=True),
        Col("Feature", "feature_label", sort_by="Importance Rank"),
        Col("Mean Absolute SHAP", "mean_abs_shap", "double", "0.000", hidden=True))),
)
TABLE = {t.name: t for t in TABLES}

_SHARED = {"Issue Date": ("Date", "Date"), "Sub-Grade Key": ("Grade", "Sub-Grade"),
           "Purpose Key": ("Purpose", "Purpose Key"), "State Key": ("State", "State Key"),
           "Term Key": ("Term", "Term Key"),
           **{f"{b} Key": (b, "Band Key") for b in (
               "Income Band", "DTI Band", "Loan Amount Band", "Loan-to-Income Band",
               "Utilization Band", "Delinquency Band")}}
#: (fact, fact column, dimension, dimension column); all many-to-one, single direction.
RELATIONSHIPS = tuple(
    [(fact, c, d, k) for fact in ("Loans", "Test Predictions") for c, (d, k) in _SHARED.items()]
    + [("Loans", "Population Key", "Population", "Population Key"),
       ("Test Predictions", "PD Band Key", "PD Band", "Band Key")])


def q(name: str) -> str:
    """Quote a TMDL object name when it is not a plain identifier."""
    return name if re.fullmatch(r"\w+", name) else "'" + name.replace("'", "''") + "'"


def _indent(textblock: str, tabs: int) -> str:
    return "\n".join("\t" * tabs + line if line else "" for line in textblock.split("\n"))


def _source(t: Table) -> str:
    lines = ["let", "    Source = PostgreSQL.Database(PostgresServer, PostgresDatabase),",
             f'    Data = Source{{[Schema = AnalyticsSchema, Item = "{t.view}"]}}[Data],']
    last = "Data"
    if t.band_type:
        lines.append(f'    Rows = Table.SelectRows(Data, each [band_type] = "{t.band_type}"),')
        last = "Rows"
    cols = ", ".join(f'"{c.source}"' for c in t.cols)
    return "\n".join([*lines, f"    Columns = Table.SelectColumns({last}, {{{cols}}})", "in",
                      "    Columns"])


def table_tmdl(t: Table) -> str:
    out = [f"/// {t.description}", f"table {q(t.name)}"]
    if t.is_date:
        out.append("\tdataCategory: Time")
    for c in t.cols:
        out += ["", f"\tcolumn {q(c.name)}", f"\t\tdataType: {c.type}"]
        if c.hidden:
            out.append("\t\tisHidden")
        if c.key:
            out.append("\t\tisKey")
        if c.fmt:
            out.append(f"\t\tformatString: {c.fmt}")
        out += ["\t\tsummarizeBy: none", f"\t\tsourceColumn: {c.source}"]
        if c.sort_by:
            out.append(f"\t\tsortByColumn: {q(c.sort_by)}")
    for name, levels in t.hierarchies.items():
        out += ["", f"\thierarchy {q(name)}"]
        for level in levels:
            out += ["", f"\t\tlevel {q(level)}", f"\t\t\tcolumn: {q(level)}"]
    out += ["", f"\tpartition {q(t.name)} = m", "\t\tmode: import", "\t\tsource =",
            _indent(_source(t), 4), ""]
    return "\n".join(out)


def measures_tmdl() -> str:
    out = ["/// Every measure of the report. Definitions: docs/dax_measures.md.",
           f"table {MEASURE_TABLE}"]
    for m in MEASURES:
        out += ["", f"\t/// {m.purpose} Population: {m.population}. Denominator: {m.denominator}."]
        if "\n" in m.dax:
            out += [f"\tmeasure {q(m.name)} =", _indent(m.dax, 3)]
        else:
            out.append(f"\tmeasure {q(m.name)} = {m.dax}")
        out += [f"\t\tformatString: {m.fmt}", f"\t\tdisplayFolder: {m.folder}"]
    out += ["", "\tcolumn Placeholder", "\t\tdataType: string", "\t\tisHidden",
            "\t\tsummarizeBy: none", "\t\tsourceColumn: Placeholder", "",
            f"\tpartition {MEASURE_TABLE} = m", "\t\tmode: import",
            "\t\tsource = #table(type table [Placeholder = text], {})", ""]
    return "\n".join(out)


def files() -> dict[str, str]:
    """Relative path -> content of every semantic model file."""
    base = f"{NAME}.SemanticModel"
    schema = "https://developer.microsoft.com/json-schemas/fabric/item/semanticModel"
    out = {
        f"{base}/definition.pbism": json.dumps({
            "$schema": f"{schema}/definitionProperties/1.0.0/schema.json",
            "version": "4.2", "settings": {}}, indent=2) + "\n",
        f"{base}/definition/database.tmdl": "database\n\tcompatibilityLevel: 1601\n",
        f"{base}/definition/model.tmdl": "\n".join([
            "model Model", "\tculture: en-US", "\tdefaultPowerBIDataSourceVersion: powerBI_V3",
            "\tdiscourageImplicitMeasures", "\tsourceQueryCulture: en-US", "",
            "annotation __PBI_TimeIntelligenceEnabled = 0", "",
            *(f"ref table {q(n)}" for n in (MEASURE_TABLE, *TABLE)), ""]),
        f"{base}/definition/expressions.tmdl": "\n".join(
            f'expression {name} = "{value}" meta [IsParameterQuery=true, Type="Text", '
            "IsParameterQueryRequired=true]\n"
            for name, value in (("PostgresServer", "localhost:5432"),
                                ("PostgresDatabase", "risklens"), ("AnalyticsSchema", "analytics"))),
        f"{base}/definition/relationships.tmdl": "\n".join(
            f"relationship '{fact} to {dim}'\n\tfromColumn: {q(fact)}.{q(fc)}\n"
            f"\ttoColumn: {q(dim)}.{q(dc)}\n" for fact, fc, dim, dc in RELATIONSHIPS),
        f"{base}/definition/tables/{MEASURE_TABLE}.tmdl": measures_tmdl(),
    }
    for t in TABLES:
        out[f"{base}/definition/tables/{t.name}.tmdl"] = table_tmdl(t)
    return out


def write(root: Path) -> list[Path]:
    written = []
    for rel, content in files().items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        written.append(path)
    return written
