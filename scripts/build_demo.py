"""Phase 10: build demo/ (synthetic loans, demo models and app tables). About a minute.

Usage:
    python scripts/build_demo.py

Needs neither PostgreSQL nor the LendingClub data. Every loan is invented.
"""

from __future__ import annotations

import logging
import sys

from risklens.demo.build import build_demo


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for key, value in build_demo().items():
        print(f"{key:15} {value:,.4f}" if isinstance(value, float) else f"{key:15} {value:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
