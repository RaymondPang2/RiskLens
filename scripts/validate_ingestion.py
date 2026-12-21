"""Reconcile raw.loans against the source profile and write a validation report.

Usage:
    python scripts/validate_ingestion.py [--schema raw]

Writes reports/ingestion_validation.md and reports/profiling/ingestion_validation.json.
Exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from sqlalchemy import text

from risklens import config
from risklens.ingestion.reconcile import checks_to_dicts, reconcile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", default=config.RAW_SCHEMA)
    args = parser.parse_args()

    profile_path = config.PROJECT_ROOT / "reports" / "profiling" / "raw_profile.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    engine = config.get_engine()
    checks = reconcile(engine, args.schema, profile)

    with engine.connect() as conn:
        runs = conn.execute(text(
            f"SELECT run_id, status, started_at, duration_seconds, rows_read, rows_inserted, "
            f"rows_skipped_existing, rows_rejected FROM {args.schema}.ingestion_runs "
            f"ORDER BY run_id")).mappings().all()
        rejects = conn.execute(text(
            f"SELECT source_row_number, reasons, raw_record->>'id' AS id_value "
            f"FROM {args.schema}.rejected_records ORDER BY 1")).mappings().all()
        size = conn.execute(text(
            "SELECT pg_size_pretty(pg_total_relation_size(:t))"),
            {"t": f"{args.schema}.loans"}).scalar_one()

    md = [
        "# Ingestion Validation Report",
        "",
        (f"Generated {datetime.now():%Y-%m-%d %H:%M} by `scripts/validate_ingestion.py`. "
        f"Source: `{profile['file']}` (SHA-256 `{profile['sha256'][:16]}...`). "
        f"Table `{args.schema}.loans` size on disk: {size}."),
        "",
        "## Checks",
        "",
        "| Check | Result | Expected | Actual | Detail |",
        "|---|---|---|---|---|",
    ]
    for c in checks:
        md.append(f"| {c.name} | {'PASS' if c.passed else 'FAIL'} | {c.expected} | "
                  f"{c.actual} | {c.detail} |")
    md += ["", "## Ingestion runs", "",
           "| Run | Status | Started | Seconds | Read | Inserted | Skipped (existing) | Rejected |",
           "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        md.append(f"| {r['run_id']} | {r['status']} | {r['started_at']:%Y-%m-%d %H:%M} | "
                  f"{r['duration_seconds']} | {r['rows_read']:,} | {r['rows_inserted']:,} | "
                  f"{r['rows_skipped_existing']:,} | {r['rows_rejected']:,} |")
    md += ["", f"## Rejected records ({len(rejects)})", "",
           "All rejected rows are stored in `raw.rejected_records` with their original values.",
           "", "| Source row | Value in `id` column | Reasons |", "|---|---|---|"]
    for r in rejects:
        md.append(f"| {r['source_row_number']:,} | {r['id_value']} | "
                  f"{'; '.join(r['reasons'][:3])}{' ...' if len(r['reasons']) > 3 else ''} |")

    (config.PROJECT_ROOT / "reports" / "ingestion_validation.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8")
    (config.PROJECT_ROOT / "reports" / "profiling" / "ingestion_validation.json").write_text(
        json.dumps(checks_to_dicts(checks), indent=2, default=str), encoding="utf-8")

    for c in checks:
        print(f"[{'PASS' if c.passed else 'FAIL'}] {c.name}: {c.actual} {c.detail}")
    return 0 if all(c.passed for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
