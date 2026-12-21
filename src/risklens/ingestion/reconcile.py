"""Post-load validation: reconcile the database against the source profile.

The source profile (``reports/profiling/raw_profile.json``) is computed
independently of the pipeline, directly from the file. Each check compares
what is in PostgreSQL with that profile.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

from sqlalchemy import Engine, text

from risklens.db import quote_ident
from risklens.ingestion.schema import COLUMN_SPEC, LOANS_TABLE, REQUIRED_COLUMNS


@dataclass
class Check:
    name: str
    passed: bool
    expected: object
    actual: object
    detail: str = ""


def reconcile(engine: Engine, schema: str, profile: dict) -> list[Check]:
    s = quote_ident(engine, schema)
    loans = f"{s}.{LOANS_TABLE}"
    sha = profile["sha256"]
    checks: list[Check] = []

    with engine.connect() as conn:
        n_loans = conn.execute(text(f"SELECT count(*) FROM {loans}")).scalar_one()
        rejects = conn.execute(
            text(f"SELECT source_row_number, reasons, raw_record FROM {s}.rejected_records "
                 "WHERE source_sha256 = :sha ORDER BY source_row_number"),
            {"sha": sha},
        ).all()
        n_distinct = conn.execute(text(f"SELECT count(DISTINCT id) FROM {loans}")).scalar_one()
        pk = conn.execute(text(
            "SELECT count(*) FROM pg_constraint WHERE conrelid = to_regclass(:t) "
            "AND contype = 'p'"), {"t": f"{schema}.{LOANS_TABLE}"}).scalar_one()
        null_required = conn.execute(text(
            "SELECT " + ", ".join(f'count(*) FILTER (WHERE "{c}" IS NULL)' for c in REQUIRED_COLUMNS)
            + f" FROM {loans}")).one()
        dmin, dmax = conn.execute(text(
            f"SELECT to_char(min(issue_d), 'YYYY-MM'), to_char(max(issue_d), 'YYYY-MM') "
            f"FROM {loans}")).one()
        status = dict(conn.execute(text(
            f"SELECT loan_status, count(*) FROM {loans} GROUP BY 1")).all())
        nonnull = conn.execute(text(
            "SELECT " + ", ".join(f'count("{c}")' for c in COLUMN_SPEC) + f" FROM {loans}"
        )).one()
        runs = conn.execute(text(
            f"SELECT run_id, status, rows_read, rows_inserted, rows_skipped_existing, "
            f"rows_rejected FROM {s}.ingestion_runs WHERE source_sha256 = :sha "
            f"AND status = 'succeeded' ORDER BY run_id"), {"sha": sha}).mappings().all()

    total = profile["total_rows"]
    checks.append(Check(
        "row_count_reconciles", n_loans + len(rejects) == total,
        f"{total} source rows", f"{n_loans} loaded + {len(rejects)} rejected",
    ))

    expected_rejects = {r["source_row"] for r in profile["non_numeric_id_rows"]}
    actual_rejects = {r.source_row_number for r in rejects}
    checks.append(Check(
        "rejects_documented_and_expected", actual_rejects == expected_rejects,
        f"{len(expected_rejects)} non-loan rows found by profiling",
        f"{len(actual_rejects)} rows in rejected_records",
        "every rejected row has reasons and its original values stored"
        if all(r.reasons and r.raw_record for r in rejects) else "some rejects lack detail",
    ))

    checks.append(Check(
        "primary_key_unique", pk == 1 and n_distinct == n_loans,
        "PK constraint present; distinct ids = rows", f"pk={pk}, distinct={n_distinct}, rows={n_loans}",
    ))

    nulls = dict(zip(REQUIRED_COLUMNS, null_required, strict=True))
    checks.append(Check(
        "required_fields_present", all(v == 0 for v in nulls.values()),
        "0 NULLs in each required column", {k: v for k, v in nulls.items() if v} or "0 everywhere",
    ))

    checks.append(Check(
        "issue_date_range_matches", (dmin, dmax) == (profile["issue_d_min"], profile["issue_d_max"]),
        f"{profile['issue_d_min']} to {profile['issue_d_max']}", f"{dmin} to {dmax}",
    ))

    src_status = profile["loan_status_counts"]
    diff = {k: (src_status.get(k, 0), status.get(k, 0))
            for k in set(src_status) | set(status) if src_status.get(k, 0) != status.get(k, 0)}
    checks.append(Check(
        "loan_status_distribution_matches", not diff,
        f"{len(src_status)} statuses, {sum(src_status.values())} loans",
        f"{len(status)} statuses, {sum(status.values())} loans",
        f"mismatches (source, db): {diff}" if diff else "",
    ))

    # Every column: non-null count in DB + non-null count among rejects == source.
    reject_nonnull = Counter(k for r in rejects for k in r.raw_record)
    col_diff = {}
    for c, db_n in zip(COLUMN_SPEC, nonnull, strict=True):
        src_n = profile["columns"][c]["non_null"]
        if db_n + reject_nonnull.get(c, 0) != src_n:
            col_diff[c] = {"source": src_n, "db": db_n, "rejected": reject_nonnull.get(c, 0)}
    checks.append(Check(
        "all_column_non_null_counts_match", not col_diff,
        f"{len(COLUMN_SPEC)} columns match source", f"{len(COLUMN_SPEC) - len(col_diff)} match",
        f"mismatches: {col_diff}" if col_diff else "no values lost or added in type conversion",
    ))

    if runs:
        inserted_total = sum(r["rows_inserted"] for r in runs)
        latest = runs[-1]
        rerun_ok = len(runs) >= 2 and latest["rows_inserted"] == 0 \
            and latest["rows_skipped_existing"] == n_loans
        checks.append(Check(
            "rerun_adds_no_duplicates", rerun_ok and inserted_total == n_loans,
            "latest rerun inserts 0 and skips all existing rows",
            f"{len(runs)} successful runs; latest inserted={latest['rows_inserted']}, "
            f"skipped={latest['rows_skipped_existing']}; total inserted={inserted_total}",
            "" if len(runs) >= 2 else "only one run so far; rerun ingestion to test idempotency",
        ))
    return checks


def checks_to_dicts(checks: list[Check]) -> list[dict]:
    return [asdict(c) for c in checks]
