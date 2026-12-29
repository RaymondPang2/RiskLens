"""Every DAX measure in the dashboard, with its purpose, population and denominator.

This list is the single source for both the semantic model and
``docs/dax_measures.md``, so the documentation cannot drift from the report.
"""

from __future__ import annotations

from dataclasses import dataclass

FULL = "Full portfolio (all loans)"
MATURE = "Mature cohort (final outcome known)"
TEST = "Phase 7 test split"
MODEL = "Phase 7 test split (stored result)"

INT, USD, USD_SHORT = "#,0", "\\$#,0", "\\$#,0,,.0\\ \\M"
PCT1, PCT2, DEC3, DEC4 = "0.0%", "0.00%", "0.000", "0.0000"
SIGNED_PCT, SIGNED_POINTS = "+0.0%;-0.0%;0.0%", "+0.00%;-0.00%;0.00%"


@dataclass(frozen=True)
class Measure:
    name: str
    folder: str
    fmt: str
    dax: str
    purpose: str
    population: str
    denominator: str = "None (count or total)"


MEASURES = (
    # ------------------------------------------------------------------ portfolio
    Measure("Total Loans", "1 Portfolio", INT, "COUNTROWS ( 'Loans' )",
            "Number of loans issued. Loans has one row per loan, checked in SQL.", FULL),
    Measure("Total Originated Principal", "1 Portfolio", USD, "SUM ( 'Loans'[Loan Amount] )",
            "Dollars lent at origination. Not the balance still owed.", FULL),
    Measure("Average Loan Amount", "1 Portfolio", USD,
            "DIVIDE ( [Total Originated Principal], [Total Loans] )",
            "Mean loan size.", FULL, "All loans in the selection"),
    Measure("Average Interest Rate", "1 Portfolio", PCT2, "AVERAGE ( 'Loans'[Interest Rate] )",
            "Mean contractual rate, each loan counted equally.", FULL,
            "All loans in the selection"),
    Measure("Amount-Weighted Interest Rate", "1 Portfolio", PCT2,
            "DIVIDE (\n    SUMX ( 'Loans', 'Loans'[Loan Amount] * 'Loans'[Interest Rate] ),\n"
            "    [Total Originated Principal]\n)",
            "Mean rate per dollar lent.", FULL, "Originated principal in the selection"),
    Measure("Average DTI", "1 Portfolio", PCT2, "AVERAGE ( 'Loans'[DTI] )",
            "Mean debt-to-income ratio, excluding the new loan.", FULL,
            "Loans with a valid DTI (0-100%); others are blank and skipped"),
    Measure("Outstanding Principal at Snapshot", "1 Portfolio", USD,
            "SUM ( 'Loans'[Outstanding Principal] )",
            "Balance still owed at the 2019-03 snapshot. Current exposure, not lending volume.",
            FULL),
    Measure("Unresolved Loans", "1 Portfolio", INT,
            "CALCULATE ( [Total Loans], 'Loans'[Outcome] = \"unresolved\" )",
            "Loans still current, in grace or late at the snapshot. Never counted as repaid.", FULL),
    Measure("Portfolio Concentration %", "1 Portfolio", PCT1,
            "DIVIDE (\n    [Total Originated Principal],\n"
            "    CALCULATE ( [Total Originated Principal], ALLSELECTED () )\n)",
            "Share of originated principal held by each segment of a chart.", FULL,
            "Originated principal of everything selected by slicers and filters"),
    Measure("Months With Originations", "1 Portfolio", INT, "DISTINCTCOUNT ( 'Loans'[Issue Date] )",
            "Number of different issue months. Guards the growth measure against partial years.",
            FULL),
    Measure("Originated Principal, Prior Year", "1 Portfolio", USD,
            "CALCULATE ( [Total Originated Principal], SAMEPERIODLASTYEAR ( 'Date'[Date] ) )",
            "Originated principal in the same period one year earlier.", FULL),
    Measure("YoY Origination Growth", "1 Portfolio", SIGNED_PCT,
            "VAR PriorMonths =\n"
            "    CALCULATE ( [Months With Originations], SAMEPERIODLASTYEAR ( 'Date'[Date] ) )\n"
            "VAR Prior = [Originated Principal, Prior Year]\n"
            "RETURN\n"
            "    IF (\n"
            "        HASONEVALUE ( 'Date'[Year] ) && PriorMonths = [Months With Originations],\n"
            "        DIVIDE ( [Total Originated Principal] - Prior, Prior )\n"
            "    )",
            "Growth in originated principal on the year before. Blank when several years are "
            "selected or the two periods cover different numbers of months (2008 against the seven "
            "months of 2007).", FULL, "Originated principal in the same period one year earlier"),
    # ------------------------------------------------------------------ mature cohort
    Measure("Mature-Cohort Loans", "2 Observed default", INT,
            "CALCULATE ( [Total Loans], FILTER ( 'Population', 'Population'[Is Mature Cohort] ) )",
            "Loans whose full term plus 6 months has passed and whose final outcome is known.",
            MATURE),
    Measure("Observed Defaults", "2 Observed default", INT,
            "CALCULATE ( SUM ( 'Loans'[Default Flag] ), "
            "FILTER ( 'Population', 'Population'[Is Mature Cohort] ) )",
            "Mature loans that ended Charged Off or Default.", MATURE),
    Measure("Observed Default Rate", "2 Observed default", PCT1,
            "DIVIDE ( [Observed Defaults], [Mature-Cohort Loans] )",
            "Lifetime default rate by count. Blank where no loan has matured.", MATURE,
            "Mature-cohort loans only; unresolved loans are in neither part"),
    Measure("Default Rate CI Low", "2 Observed default", PCT1,
            "VAR n = [Mature-Cohort Loans]\nVAR p = [Observed Default Rate]\nVAR z = 1.959964\n"
            "RETURN\n    IF ( n > 0,\n"
            "        DIVIDE ( p + z * z / ( 2 * n )\n"
            "            - z * SQRT ( p * ( 1 - p ) / n + z * z / ( 4 * n * n ) ), 1 + z * z / n )\n"
            "    )",
            "Lower end of the 95% Wilson interval of the observed default rate.", MATURE,
            "Mature-cohort loans"),
    Measure("Default Rate CI High", "2 Observed default", PCT1,
            "VAR n = [Mature-Cohort Loans]\nVAR p = [Observed Default Rate]\nVAR z = 1.959964\n"
            "RETURN\n    IF ( n > 0,\n"
            "        DIVIDE ( p + z * z / ( 2 * n )\n"
            "            + z * SQRT ( p * ( 1 - p ) / n + z * z / ( 4 * n * n ) ), 1 + z * z / n )\n"
            "    )",
            "Upper end of the 95% Wilson interval of the observed default rate.", MATURE,
            "Mature-cohort loans"),
    Measure("Mature Share of Loans", "2 Observed default", PCT1,
            "DIVIDE ( [Mature-Cohort Loans], [Total Loans] )",
            "How much of the selection has a known final outcome.", FULL,
            "All loans in the selection"),
    Measure("Share of Mature Loans", "2 Observed default", PCT1,
            "DIVIDE ( [Mature-Cohort Loans], CALCULATE ( [Mature-Cohort Loans], ALLSELECTED () ) )",
            "A segment's share of mature loans.", MATURE, "All selected mature-cohort loans"),
    Measure("Share of Defaults", "2 Observed default", PCT1,
            "DIVIDE ( [Observed Defaults], CALCULATE ( [Observed Defaults], ALLSELECTED () ) )",
            "A segment's share of defaults. Above its share of mature loans means risk is "
            "concentrated there.", MATURE, "All selected observed defaults"),
    # ------------------------------------------------------------------ model on test split
    Measure("Scored Test Loans", "3 Model predictions", INT, "COUNTROWS ( 'Test Predictions' )",
            "Loans scored in the one final evaluation.", TEST),
    Measure("Average Predicted PD", "3 Model predictions", PCT2,
            "AVERAGE ( 'Test Predictions'[Predicted PD] )",
            "Mean calibrated probability of default.", TEST, "Scored test loans"),
    Measure("Observed Default Rate (Test)", "3 Model predictions", PCT2,
            "DIVIDE ( SUM ( 'Test Predictions'[Default Flag] ), [Scored Test Loans] )",
            "Observed default rate of the scored loans. All of them have a final outcome.", TEST,
            "Scored test loans"),
    Measure("Predicted Minus Observed", "3 Model predictions", SIGNED_POINTS,
            "IF (\n    [Scored Test Loans] > 0,\n"
            "    [Average Predicted PD] - [Observed Default Rate (Test)]\n)",
            "Calibration gap in percentage points. Negative means default was under-predicted.",
            TEST, "Scored test loans (both rates)"),
    Measure("Illustrative PD Threshold", "3 Model predictions", PCT1,
            "MAX ( 'Model Info'[PD Threshold] )",
            "The threshold frozen in Phase 7. It rests on assumed costs and is not a lending rule.",
            MODEL, "None (constant)"),
    Measure("High-Risk Loans", "3 Model predictions", INT,
            "VAR Threshold = [Illustrative PD Threshold]\nRETURN\n    CALCULATE (\n"
            "        [Scored Test Loans],\n"
            "        FILTER ( 'Test Predictions', 'Test Predictions'[Predicted PD] >= Threshold )\n"
            "    )",
            "Scored loans with a PD at or above the illustrative threshold.", TEST),
    Measure("High-Risk Share", "3 Model predictions", PCT1,
            "DIVIDE ( [High-Risk Loans], [Scored Test Loans] )",
            "Share of scored loans flagged.", TEST, "Scored test loans"),
    # ------------------------------------------------------------------ threshold metrics
    Measure("True Positives", "4 Model performance", INT,
            "CALCULATE ( [High-Risk Loans], 'Test Predictions'[Default Flag] = 1 )",
            "Flagged loans that defaulted.", TEST),
    Measure("False Positives", "4 Model performance", INT,
            "CALCULATE ( [High-Risk Loans], 'Test Predictions'[Default Flag] = 0 )",
            "Flagged loans that were repaid.", TEST),
    Measure("Precision", "4 Model performance", PCT1,
            "DIVIDE ( [True Positives], [High-Risk Loans] )",
            "Share of flagged loans that defaulted.", TEST, "Flagged test loans"),
    Measure("Recall", "4 Model performance", PCT1,
            "DIVIDE ( [True Positives], SUM ( 'Test Predictions'[Default Flag] ) )",
            "Share of defaults that were flagged.", TEST, "Test loans that defaulted"),
    Measure("F1-Score", "4 Model performance", DEC3,
            "DIVIDE ( 2 * [Precision] * [Recall], [Precision] + [Recall] )",
            "Harmonic mean of precision and recall.", TEST, "Precision plus recall"),
    Measure("Test ROC-AUC", "4 Model performance", DEC4, "MAX ( 'Model Info'[ROC-AUC] )",
            "Chance that a random defaulter scores above a random repaid loan. Loaded from "
            "Phase 7; it does not react to slicers.", MODEL, "None (stored result)"),
    Measure("Test PR-AUC", "4 Model performance", DEC4, "MAX ( 'Model Info'[PR-AUC] )",
            "Average precision. The no-skill level is the default rate. Loaded from Phase 7.",
            MODEL, "None (stored result)"),
    Measure("Test Brier Score", "4 Model performance", DEC4, "MAX ( 'Model Info'[Brier Score] )",
            "Mean squared error of the PD; lower is better. Loaded from Phase 7.", MODEL,
            "None (stored result)"),
    # ------------------------------------------------------------------ chart helpers
    Measure("Curve Value", "5 Chart helpers", DEC3, "AVERAGE ( 'Model Curves'[Y] )",
            "Height of the ROC, precision-recall or calibration curve at one point.", MODEL,
            "One stored point per series and x"),
    Measure("Mean Absolute SHAP", "5 Chart helpers", DEC3,
            "SUM ( 'Feature Importance'[Mean Absolute SHAP] )",
            "Average size of a feature's effect on the log-odds, before calibration.",
            "20,000 validation loans (Phase 7)", "Stored average per loan"),
)

BY_NAME = {m.name: m for m in MEASURES}
