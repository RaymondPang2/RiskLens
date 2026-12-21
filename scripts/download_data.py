"""Download the LendingClub accepted-loans file and the official data dictionary.

Downloads Kaggle dataset wordsforthewise/lending-club (version 3, ~1.36 GB zip),
extracts only accepted_2007_to_2018Q4.csv.gz into data/raw/, verifies its
size and SHA-256, and deletes the archive. Also fetches LCDataDictionary.xlsx
into data/external/. Skips work that is already done and verified.

Usage:
    python scripts/download_data.py [--keep-archive]
"""

from __future__ import annotations

import argparse
import logging

from risklens import config
from risklens.ingestion.source import download_accepted_loans, download_data_dictionary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep-archive", action="store_true",
                        help="keep the downloaded zip in data/raw/_download/")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    path = download_accepted_loans(config.RAW_DATA_DIR, keep_archive=args.keep_archive)
    dictionary = download_data_dictionary(config.EXTERNAL_DATA_DIR)
    logging.getLogger("download_data").info("ready: %s and %s", path, dictionary)


if __name__ == "__main__":
    main()
