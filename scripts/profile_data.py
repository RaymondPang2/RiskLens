"""Profile the raw LendingClub file and write reports/profiling/raw_profile.json.

Usage:
    python scripts/profile_data.py [--chunksize 100000]
"""

from __future__ import annotations

import argparse
import json
import logging

from risklens import config
from risklens.ingestion.profiling import profile_csv
from risklens.ingestion.source import ACCEPTED_FILE, verify_source_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    path = config.RAW_DATA_DIR / ACCEPTED_FILE.filename
    sha = verify_source_file(path)
    profile = profile_csv(path, chunksize=args.chunksize)
    profile["sha256"] = sha

    out = config.PROJECT_ROOT / "reports" / "profiling" / "raw_profile.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(profile, indent=2, default=str), encoding="utf-8")
    logging.getLogger("profile_data").info("wrote %s (%d rows, %d columns, %.1fs)", out, profile["total_rows"],
                 profile["total_columns"], profile["profile_seconds"])


if __name__ == "__main__":
    main()
