"""Integration tests: run the real pipeline against an isolated PostgreSQL schema.

Skipped automatically when PostgreSQL is not reachable.
"""

import pytest
from sqlalchemy import text

from risklens.ingestion.pipeline import run_ingestion
from risklens.ingestion.profiling import profile_csv
from risklens.ingestion.reconcile import reconcile
from risklens.ingestion.source import sha256sum
from tests.conftest import make_row, write_source

pytestmark = pytest.mark.integration


def _rows():
    footer = dict.fromkeys(make_row())
    footer["id"] = "Total amount funded in policy code 1: 123"
    return [
        make_row(id="1", loan_status="Fully Paid"),
        make_row(id="2", loan_status="Charged Off", issue_d="Jun-2007"),
        make_row(id="3", loan_status="Current", issue_d="Dec-2018"),
        footer,
        make_row(id="4", issue_d="not-a-date"),
        make_row(id="5", loan_status="Charged Off"),
    ]


def _counts(engine, schema):
    with engine.connect() as c:
        loans = c.execute(text(f"SELECT count(*) FROM {schema}.loans")).scalar_one()
        rejects = c.execute(text(f"SELECT count(*) FROM {schema}.rejected_records")).scalar_one()
    return loans, rejects


def test_ingest_validate_and_rerun(engine, test_schema, tmp_path):
    src = write_source(tmp_path / "sample.csv.gz", _rows())

    first = run_ingestion(src, engine, test_schema, chunksize=2, verify_checksum=False)
    assert first.status == "succeeded"
    assert (first.rows_read, first.rows_inserted, first.rows_rejected) == (6, 4, 2)
    assert _counts(engine, test_schema) == (4, 2)

    second = run_ingestion(src, engine, test_schema, chunksize=4, verify_checksum=False)
    assert second.rows_inserted == 0
    assert second.rows_skipped_existing == 4
    assert _counts(engine, test_schema) == (4, 2)  # no duplicates of loans or rejects

    with engine.connect() as c:
        row = c.execute(text(
            f'SELECT issue_d::text, delinq_2yrs, int_rate::text, "desc", source_row_number '
            f"FROM {test_schema}.loans WHERE id = 2")).one()
        runs = c.execute(text(
            f"SELECT status FROM {test_schema}.ingestion_runs ORDER BY run_id")).scalars().all()
    assert row == ("2007-06-01", 0, "13.56", "multi-line\ndescription, with comma", 2)
    assert runs == ["succeeded", "succeeded"]

    profile = profile_csv(src, chunksize=3)
    profile["sha256"] = sha256sum(src)
    # The profiler flags only non-numeric ids; the bad date row is a second, known reject.
    profile["non_numeric_id_rows"].append({"source_row": 5})
    profile["loan_status_counts"]["Fully Paid"] -= 1  # row 5 (bad date) is not loaded
    results = {c.name: c for c in reconcile(engine, test_schema, profile)}
    assert all(c.passed for c in results.values()), [c for c in results.values() if not c.passed]
    assert results["rerun_adds_no_duplicates"].passed


def test_duplicate_source_ids_are_rejected_not_dropped(engine, test_schema, tmp_path):
    src = write_source(tmp_path / "dups.csv.gz",
                       [make_row(id="7"), make_row(id="8"), make_row(id="7")])
    summary = run_ingestion(src, engine, test_schema, chunksize=2, verify_checksum=False)
    assert (summary.rows_inserted, summary.rows_rejected) == (2, 1)
    with engine.connect() as c:
        reasons = c.execute(text(
            f"SELECT reasons FROM {test_schema}.rejected_records")).scalar_one()
    assert reasons == ["id: duplicate of an earlier source record"]


def test_failed_run_is_recorded(engine, test_schema, tmp_path):
    bad = tmp_path / "bad.csv.gz"
    import gzip
    with gzip.open(bad, "wt") as f:
        f.write("id,unexpected\n1,2\n")
    with pytest.raises(ValueError):
        run_ingestion(bad, engine, test_schema, verify_checksum=False)
    with engine.connect() as c:
        status, err = c.execute(text(
            f"SELECT status, error_message FROM {test_schema}.ingestion_runs")).one()
    assert status == "failed"
    assert "SchemaMismatchError" in err
