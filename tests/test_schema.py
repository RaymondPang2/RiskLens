"""The Python column spec and the SQL DDL must describe the same table."""

import re

from risklens import config
from risklens.ingestion.schema import (
    COLUMN_GROUP,
    COLUMN_SPEC,
    PG_TYPES,
    REQUIRED_COLUMNS,
    leakage_risk,
)

DDL = (config.PROJECT_ROOT / "sql" / "schema" / "02_raw_loans.sql").read_text(encoding="utf-8")
COL_RE = re.compile(r'^\s+"?(\w+)"?\s+(BIGINT|INTEGER|NUMERIC|DATE|TEXT)( NOT NULL)?,', re.MULTILINE)
DDL_COLUMNS = {m[0]: (m[1], bool(m[2])) for m in COL_RE.findall(DDL)}


def test_source_has_151_columns():
    assert len(COLUMN_SPEC) == 151


def test_every_kind_is_known():
    assert set(COLUMN_SPEC.values()) <= set(PG_TYPES)


def test_ddl_types_match_spec():
    source_cols = {c: v for c, v in DDL_COLUMNS.items() if c in COLUMN_SPEC}
    assert list(source_cols) == list(COLUMN_SPEC)
    for col, kind in COLUMN_SPEC.items():
        assert source_cols[col][0] == PG_TYPES[kind], col


def test_required_columns_are_not_null_in_ddl():
    for col in REQUIRED_COLUMNS:
        assert DDL_COLUMNS[col][1], f"{col} should be NOT NULL"


def test_reserved_word_column_is_quoted_in_ddl():
    assert '"desc"' in DDL


def test_every_column_has_a_group():
    assert set(COLUMN_GROUP) == set(COLUMN_SPEC)


def test_post_origination_fields_flagged_as_leakage():
    for col in ["total_pymnt", "recoveries", "last_pymnt_d", "last_fico_range_high",
                "hardship_flag", "settlement_amount", "out_prncp"]:
        assert leakage_risk(col)[0] == "high", col
    assert leakage_risk("loan_status")[0] == "target"
    assert leakage_risk("annual_inc")[0] == "none"
