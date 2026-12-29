"""Fixed segmentation bands for portfolio analytics.

The bands are business conventions chosen before looking at default rates
(round amounts, 5-point DTI steps); they are not learned from the data. The
same edges are stored in the SQL table ``analytics.dim_band``
(``sql/analytics/ddl/01_reference_tables.sql``); a test checks the two match.

Edges are half-open ``[lower, upper)``; ``upper = None`` means open-ended.
Values that are missing or invalid (income <= 0, DTI outside 0-100%) fall in
:data:`MISSING_LABEL`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MISSING_LABEL = "Missing / invalid"
MISSING_ORDER = 99


@dataclass(frozen=True)
class Band:
    order: int
    label: str
    lower: float
    upper: float | None


#: Annual income in USD (self-reported; joint applications report the main applicant).
INCOME_BANDS = (
    Band(1, "<$30k", 0, 30_000),
    Band(2, "$30k-50k", 30_000, 50_000),
    Band(3, "$50k-75k", 50_000, 75_000),
    Band(4, "$75k-100k", 75_000, 100_000),
    Band(5, "$100k-150k", 100_000, 150_000),
    Band(6, "$150k+", 150_000, None),
)

#: Debt-to-income ratio in percent, excluding the new loan (LendingClub definition).
DTI_BANDS = (
    Band(1, "0-5%", 0, 5),
    Band(2, "5-10%", 5, 10),
    Band(3, "10-15%", 10, 15),
    Band(4, "15-20%", 15, 20),
    Band(5, "20-25%", 20, 25),
    Band(6, "25-30%", 25, 30),
    Band(7, "30-35%", 30, 35),
    Band(8, "35%+", 35, None),
)

#: Requested loan amount in USD.
LOAN_AMOUNT_BANDS = (
    Band(1, "<$5k", 0, 5_000),
    Band(2, "$5k-10k", 5_000, 10_000),
    Band(3, "$10k-15k", 10_000, 15_000),
    Band(4, "$15k-20k", 15_000, 20_000),
    Band(5, "$20k-25k", 20_000, 25_000),
    Band(6, "$25k-30k", 25_000, 30_000),
    Band(7, "$30k+", 30_000, None),
)

#: Loan amount as a percent of annual income (dashboard, Phase 8).
LOAN_TO_INCOME_BANDS = (
    Band(1, "0-10%", 0, 10),
    Band(2, "10-20%", 10, 20),
    Band(3, "20-30%", 20, 30),
    Band(4, "30-40%", 30, 40),
    Band(5, "40-50%", 40, 50),
    Band(6, "50%+", 50, None),
)

#: Revolving credit utilization in percent; can exceed 100 when over limit.
REVOL_UTIL_BANDS = (
    Band(1, "0-20%", 0, 20),
    Band(2, "20-40%", 20, 40),
    Band(3, "40-60%", 40, 60),
    Band(4, "60-80%", 60, 80),
    Band(5, "80%+", 80, None),
)

#: Number of 30+ day delinquencies in the two years before the application.
DELINQUENCY_BANDS = (
    Band(1, "None", 0, 1),
    Band(2, "1", 1, 2),
    Band(3, "2", 2, 3),
    Band(4, "3+", 3, None),
)

#: Predicted probability of default in percent (same edges as Phase 7's PD bands).
PREDICTED_PD_BANDS = (
    Band(1, "0-5%", 0, 5),
    Band(2, "5-10%", 5, 10),
    Band(3, "10-15%", 10, 15),
    Band(4, "15-20%", 15, 20),
    Band(5, "20-25%", 20, 25),
    Band(6, "25-30%", 25, 30),
    Band(7, "30-40%", 30, 40),
    Band(8, "40%+", 40, None),
)

BAND_TYPES = {
    "income": INCOME_BANDS, "dti": DTI_BANDS, "loan_amount": LOAN_AMOUNT_BANDS,
    "loan_to_income": LOAN_TO_INCOME_BANDS, "revol_util": REVOL_UTIL_BANDS,
    "delinq_2yrs": DELINQUENCY_BANDS, "predicted_pd": PREDICTED_PD_BANDS,
}


def band_labels(bands: tuple[Band, ...], include_missing: bool = True) -> list[str]:
    """Labels in display order."""
    labels = [b.label for b in sorted(bands, key=lambda b: b.order)]
    return labels + [MISSING_LABEL] if include_missing else labels


def assign_band(values: pd.Series, bands: tuple[Band, ...]) -> pd.Series:
    """Band label for each value; missing or below the first edge -> MISSING_LABEL."""
    ordered = sorted(bands, key=lambda b: b.order)
    edges = [b.lower for b in ordered] + [ordered[-1].upper if ordered[-1].upper else np.inf]
    out = pd.cut(values.astype("float64"), bins=edges, labels=[b.label for b in ordered],
                 right=False)
    return out.astype(object).where(out.notna(), MISSING_LABEL)


def valid_income(annual_inc: pd.Series) -> pd.Series:
    """Income with non-positive values treated as invalid (missing), as in Phase 3."""
    return annual_inc.where(annual_inc > 0)


def valid_dti(dti_pct: pd.Series) -> pd.Series:
    """DTI (percent) with values outside 0-100% treated as invalid, as in Phase 3."""
    return dti_pct.where((dti_pct >= 0) & (dti_pct <= 100))
