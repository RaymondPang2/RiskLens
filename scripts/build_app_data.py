"""Phase 9: write the aggregate tables of the Streamlit app to app/data/.

Usage:
    python scripts/build_app_data.py

Needs the local database, the Phase 3 datasets and the frozen models. The app
itself needs none of them except the model files. No model is trained and no
decision changes. Every table is an aggregate that follows the rules in
``risklens.webapp.build`` (groups of at least 10 loans).
"""

from __future__ import annotations

import logging

from risklens.webapp.build import build_all


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    for name, rows in build_all().items():
        print(f"{name:<24}{rows:>8,} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
