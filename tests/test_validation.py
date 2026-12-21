"""Unit tests for structural validation and type conversion (no database)."""

import pytest

from risklens.ingestion.validation import SchemaMismatchError, validate_chunk
from tests.conftest import frame, make_row


def test_valid_row_is_converted():
    result = validate_chunk(frame([make_row()]), first_source_row=1)
    assert result.rejects == []
    row = result.valid.iloc[0]
    assert row["id"] == "1001"
    assert row["issue_d"] == "2015-12-01"  # Mon-YYYY -> first of month
    assert row["earliest_cr_line"] == "2003-08-01"
    assert row["delinq_2yrs"] == "0"  # "0.0" -> integer
    assert row["fico_range_low"] == "675"
    assert row["int_rate"] == "13.56"  # numeric kept as exact source text
    assert row["loan_amnt"] == "10000.0"
    assert row["source_row_number"] == 1


def test_summary_footer_row_is_rejected():
    footer = dict.fromkeys(make_row())
    footer["id"] = "Total amount funded in policy code 1: 1465324575"
    result = validate_chunk(frame([make_row(), footer]), first_source_row=10)
    assert len(result.valid) == 1
    assert len(result.rejects) == 1
    rej = result.rejects[0]
    assert rej["source_row_number"] == 11
    assert "id: not a positive integer" in rej["reasons"]
    assert "loan_status: required value missing" in rej["reasons"]
    assert "Total amount funded" in rej["raw_record"]


@pytest.mark.parametrize("field,value,reason", [
    ("issue_d", "2015-12", "issue_d: not a Mon-YYYY date"),
    ("delinq_2yrs", "1.5", "delinq_2yrs: not a valid integer"),
    ("open_acc", "3000000000", "open_acc: not a valid integer"),
    ("int_rate", "13.5%", "int_rate: not numeric"),
    ("loan_amnt", "0", "loan_amnt: must be positive"),
    ("grade", None, "grade: required value missing"),
])
def test_invalid_values_are_rejected_with_reason(field, value, reason):
    result = validate_chunk(frame([make_row(**{field: value})]), first_source_row=1)
    assert result.valid.empty
    assert reason in result.rejects[0]["reasons"]


def test_missing_optional_values_stay_null():
    result = validate_chunk(frame([make_row(mths_since_last_delinq=None)]), 1)
    assert result.valid["mths_since_last_delinq"].isna().all()


def test_header_mismatch_raises():
    df = frame([make_row()]).drop(columns=["grade"])
    with pytest.raises(SchemaMismatchError):
        validate_chunk(df, 1)
