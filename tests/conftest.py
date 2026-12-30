"""Shared fixtures.

Test data here is a handful of hand-written rows in the real column layout,
used only to exercise the pipeline. It is not a substitute for the dataset.
"""

from __future__ import annotations

import gzip
import uuid

import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from risklens import config
from risklens.db import apply_schema_scripts, drop_schema
from risklens.ingestion.schema import COLUMN_SPEC

#: The public repository leaves out the results computed from real loans.
HAS_REAL_RESULTS = (config.PROJECT_ROOT / "reports/evaluation/test_metrics.csv").exists()


def pytest_collection_modifyitems(items):
    if not HAS_REAL_RESULTS:
        for item in items:
            if "real_results" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="real-data results are not published"))


def make_row(**values) -> dict:
    """A minimal valid loan record; override fields with keyword arguments."""
    row = dict.fromkeys(COLUMN_SPEC)
    row.update({
        "id": "1001", "loan_amnt": "10000.0", "funded_amnt": "10000.0",
        "funded_amnt_inv": "9975.0", "term": " 36 months", "int_rate": "13.56",
        "installment": "339.65", "grade": "C", "sub_grade": "C1",
        "issue_d": "Dec-2015", "loan_status": "Fully Paid",
        "earliest_cr_line": "Aug-2003", "delinq_2yrs": "0.0", "fico_range_low": "675.0",
        "annual_inc": "55000.0", "desc": "multi-line\ndescription, with comma",
    })
    row.update(values)
    return row


def frame(rows: list[dict]) -> pd.DataFrame:
    """Build a chunk the way the pipeline reads it: text values, missing as NA."""
    return pd.DataFrame(rows, columns=list(COLUMN_SPEC), dtype=object)


def write_source(path, rows: list[dict]):
    """Write rows to a gzip CSV in the source layout."""
    df = pd.DataFrame(rows, columns=list(COLUMN_SPEC))
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        df.to_csv(f, index=False)
    return path


@pytest.fixture(scope="session")
def engine():
    eng = config.get_engine()
    try:
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except OperationalError:
        pytest.skip("PostgreSQL not reachable with .env settings")
    yield eng
    eng.dispose()


@pytest.fixture
def test_schema(engine):
    """An isolated, throwaway schema with the raw tables applied."""
    name = f"test_{uuid.uuid4().hex[:10]}"
    apply_schema_scripts(engine, schema=name, include_database_level=False)
    yield name
    drop_schema(engine, name)
