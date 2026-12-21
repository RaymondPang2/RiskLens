"""Shared parsing helpers for raw LendingClub values."""

from __future__ import annotations

import pandas as pd

#: LendingClub encodes month-level dates as e.g. ``"Dec-2015"``.
MONTH_YEAR_FORMAT = "%b-%Y"


def parse_month_year(s: pd.Series) -> pd.Series:
    """Parse ``"Mon-YYYY"`` strings to the first day of that month (NaT if invalid)."""
    return pd.to_datetime(s, format=MONTH_YEAR_FORMAT, errors="coerce")
