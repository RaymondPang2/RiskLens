"""Load the raw LendingClub file into PostgreSQL (raw.loans). Safe to rerun.

Usage:
    python scripts/ingest.py [--chunksize 50000] [--schema raw] [--skip-checksum]

Logs go to the console and to logs/ingestion_<timestamp>.log.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime

from risklens import config
from risklens.ingestion.pipeline import run_ingestion


def setup_logging() -> None:
    config.LOG_DIR.mkdir(exist_ok=True)
    logfile = config.LOG_DIR / f"ingestion_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(logfile, encoding="utf-8")],
    )
    logging.getLogger(__name__).info("logging to %s", logfile)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunksize", type=int, default=50_000)
    parser.add_argument("--schema", default=config.RAW_SCHEMA)
    parser.add_argument("--skip-checksum", action="store_true",
                        help="skip SHA-256 verification of the source file")
    args = parser.parse_args()
    setup_logging()
    try:
        summary = run_ingestion(schema=args.schema, chunksize=args.chunksize,
                                verify_checksum=not args.skip_checksum)
    except Exception:  # noqa: BLE001 - CLI boundary; the pipeline already logged it
        return 1  # already logged with traceback by the pipeline
    return 0 if summary.status == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
