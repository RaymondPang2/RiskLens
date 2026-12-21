"""Extract -> validate -> load pipeline for the raw LendingClub file.

Design
------
* **Extract** - the gzip CSV is streamed with pandas in chunks, every value as
  text, so memory stays bounded and nothing is silently coerced.
* **Validate** - each chunk is structurally checked and converted
  (:mod:`risklens.ingestion.validation`). Bad rows are written to
  ``rejected_records`` with their reasons and original values.
* **Load** - valid rows are bulk-loaded with PostgreSQL ``COPY`` into a temp
  staging table, then moved with ``INSERT ... ON CONFLICT (id) DO NOTHING``.
  Rerunning therefore never creates duplicates, and a failed run can simply
  be rerun to resume.
* **Audit** - every run is recorded in ``ingestion_runs`` with counts,
  status, duration and any error.
"""

from __future__ import annotations

import io
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, text

from risklens import config
from risklens.db import quote_ident
from risklens.ingestion.schema import COLUMN_SPEC, LOANS_TABLE
from risklens.ingestion.source import sha256sum, verify_source_file
from risklens.ingestion.validation import validate_chunk

logger = logging.getLogger(__name__)

LOAD_COLUMNS = [*COLUMN_SPEC, "source_row_number"]


@dataclass
class RunSummary:
    run_id: int
    status: str
    rows_read: int = 0
    rows_inserted: int = 0
    rows_skipped_existing: int = 0
    rows_rejected: int = 0
    duration_seconds: float = 0.0
    error_message: str | None = None


def read_source_chunks(path: Path, chunksize: int):
    """Yield ``(chunk, first_source_row)`` pairs.

    Rows are numbered 1, 2, ... over data records (the header is row 0). This
    is a record number, not a physical line number: some ``desc`` values
    contain embedded line breaks.
    """
    reader = pd.read_csv(
        path, dtype=str, keep_default_na=False, na_values=[""],
        chunksize=chunksize, low_memory=False,
    )
    row = 1
    for chunk in reader:
        yield chunk, row
        row += len(chunk)


def _column_list(columns) -> str:
    # Quote every identifier: the source has a column named "desc" (reserved word).
    return ", ".join(f'"{c}"' for c in columns)


def _start_run(engine: Engine, schema: str, path: Path, sha: str, chunksize: int) -> int:
    with engine.begin() as conn:
        return conn.execute(
            text(f"""
                INSERT INTO {schema}.ingestion_runs
                    (source_file, source_sha256, chunksize, status)
                VALUES (:f, :sha, :cs, 'running') RETURNING run_id
            """),
            {"f": path.name, "sha": sha, "cs": chunksize},
        ).scalar_one()


def _finish_run(engine: Engine, schema: str, s: RunSummary) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(f"""
                UPDATE {schema}.ingestion_runs SET
                    finished_at = now(), status = :status, rows_read = :rows_read,
                    rows_inserted = :rows_inserted,
                    rows_skipped_existing = :rows_skipped_existing,
                    rows_rejected = :rows_rejected,
                    duration_seconds = :duration_seconds, error_message = :error_message
                WHERE run_id = :run_id
            """),
            asdict(s),
        )


def _copy_frame(cursor, df: pd.DataFrame, table: str) -> None:
    buf = io.StringIO()
    df.to_csv(buf, header=False, index=False, na_rep="")
    buf.seek(0)
    cols = _column_list(df.columns)
    cursor.copy_expert(f"COPY {table} ({cols}) FROM STDIN WITH (FORMAT csv)", buf)


def _load_chunk(raw_conn, schema: str, valid: pd.DataFrame, run_id: int) -> tuple[int, int]:
    """Stage and upsert one chunk; returns (inserted, skipped_existing)."""
    target = f"{schema}.{LOANS_TABLE}"
    cols = _column_list(LOAD_COLUMNS)
    with raw_conn.cursor() as cur:
        cur.execute("TRUNCATE tmp_loans")
        _copy_frame(cur, valid[LOAD_COLUMNS], "tmp_loans")
        cur.execute(
            f"""
            INSERT INTO {target} ({cols}, ingestion_run_id)
            SELECT {cols}, %s FROM tmp_loans
            ON CONFLICT (id) DO NOTHING
            """,
            (run_id,),
        )
        inserted = cur.rowcount
    return inserted, len(valid) - inserted


def _save_rejects(raw_conn, schema: str, rejects: list[dict], sha: str, run_id: int) -> None:
    if not rejects:
        return
    with raw_conn.cursor() as cur:
        cur.executemany(
            f"""
            INSERT INTO {schema}.rejected_records
                (source_sha256, source_row_number, reasons, raw_record,
                 first_run_id, last_run_id)
            VALUES (%s, %s, %s, %s::jsonb, %s, %s)
            ON CONFLICT (source_sha256, source_row_number)
            DO UPDATE SET last_run_id = EXCLUDED.last_run_id,
                          reasons = EXCLUDED.reasons
            """,
            [(sha, r["source_row_number"], r["reasons"], r["raw_record"], run_id, run_id)
             for r in rejects],
        )


def run_ingestion(
    path: Path | None = None,
    engine: Engine | None = None,
    schema: str | None = None,
    chunksize: int = 50_000,
    verify_checksum: bool = True,
) -> RunSummary:
    """Ingest the source file into ``<schema>.loans``. Safe to rerun."""
    path = path or config.RAW_DATA_DIR / "accepted_2007_to_2018Q4.csv.gz"
    engine = engine or config.get_engine()
    schema = quote_ident(engine, schema or config.RAW_SCHEMA)

    sha = verify_source_file(path) if verify_checksum else sha256sum(path)
    run_id = _start_run(engine, schema, path, sha, chunksize)
    summary = RunSummary(run_id=run_id, status="running")
    logger.info("run %d: ingesting %s into %s.%s (chunksize %s)",
                run_id, path.name, schema, LOANS_TABLE, f"{chunksize:,}")
    start = time.perf_counter()
    seen_ids: set[str] = set()

    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            # Pooled connections can outlive a run, so clear any leftover staging table.
            cur.execute("DROP TABLE IF EXISTS pg_temp.tmp_loans")
            # Same column types as the target, but no constraints or indexes.
            cur.execute(
                f"CREATE TEMP TABLE tmp_loans AS "
                f"SELECT {_column_list(LOAD_COLUMNS)} FROM {schema}.{LOANS_TABLE} WITH NO DATA"
            )
        raw_conn.commit()

        for n, (chunk, first_row) in enumerate(read_source_chunks(path, chunksize), 1):
            result = validate_chunk(chunk, first_row)
            valid = result.valid
            rejects = result.rejects

            # Duplicate ids inside the source (within or across chunks) are rejected,
            # not silently dropped, so they are documented.
            dup_mask = valid["id"].duplicated(keep="first") | valid["id"].isin(seen_ids)
            for _, row in valid.loc[dup_mask].iterrows():
                rejects.append({
                    "source_row_number": int(row["source_row_number"]),
                    "reasons": ["id: duplicate of an earlier source record"],
                    "raw_record": chunk.iloc[int(row["source_row_number"]) - first_row]
                    .dropna().to_json(),
                })
            valid = valid.loc[~dup_mask]
            seen_ids.update(valid["id"].tolist())

            inserted, skipped = _load_chunk(raw_conn, schema, valid, run_id)
            _save_rejects(raw_conn, schema, rejects, sha, run_id)
            raw_conn.commit()  # each chunk is its own transaction

            summary.rows_read += len(chunk)
            summary.rows_inserted += inserted
            summary.rows_skipped_existing += skipped
            summary.rows_rejected += len(rejects)
            elapsed = time.perf_counter() - start
            logger.info(
                "run %d chunk %d: read %s | inserted %s | skipped(existing) %s | "
                "rejected %s | %.0f rows/s",
                run_id, n, f"{summary.rows_read:,}", f"{summary.rows_inserted:,}",
                f"{summary.rows_skipped_existing:,}", f"{summary.rows_rejected:,}",
                summary.rows_read / elapsed if elapsed else 0,
            )
        summary.status = "succeeded"
    except Exception as exc:
        raw_conn.rollback()
        summary.status = "failed"
        summary.error_message = f"{type(exc).__name__}: {exc}"[:2000]
        logger.exception("run %d failed after %s rows; rerun to resume (loaded rows are kept)",
                         run_id, f"{summary.rows_read:,}")
        raise
    finally:
        try:
            with raw_conn.cursor() as cur:
                cur.execute("DROP TABLE IF EXISTS pg_temp.tmp_loans")
            raw_conn.commit()
        except Exception:  # connection may be broken; the session's temp table dies with it
            logger.debug("could not drop staging table", exc_info=True)
        raw_conn.close()
        summary.duration_seconds = round(time.perf_counter() - start, 1)
        _finish_run(engine, schema, summary)
        logger.info("run %d %s in %.1fs: %s", run_id, summary.status,
                    summary.duration_seconds, asdict(summary))
    return summary
