"""Build the SQL analytics layer and run every analytical query.

    python scripts/run_analytics.py              # rebuild analytics schema (~3 min) + run queries
    python scripts/run_analytics.py --skip-build # run the queries against the existing layer

Each query result is saved to reports/analytics/<query>.csv; a manifest with
row counts and timings goes to reports/analytics/manifest.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime

from risklens import config
from risklens.analytics.sql import ANALYTICS_SCHEMA, build_analytics_layer, list_queries, run_query

OUT_DIR = config.PROJECT_ROOT / "reports" / "analytics"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-build", action="store_true",
                        help="do not rebuild the analytics schema first")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("run_analytics")

    engine = config.get_engine()
    manifest = {"generated": datetime.now().isoformat(timespec="seconds"),
                "analytics_schema": ANALYTICS_SCHEMA, "source_schema": config.RAW_SCHEMA,
                "build": [], "queries": []}
    if not args.skip_build:
        manifest["build"] = [{"script": n, "seconds": round(s, 1)}
                             for n, s in build_analytics_layer(engine)]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in list_queries():
        start = time.perf_counter()
        df = run_query(engine, name)
        elapsed = time.perf_counter() - start
        df.to_csv(OUT_DIR / f"{name}.csv", index=False, float_format="%.10g")
        manifest["queries"].append({"query": name, "rows": len(df), "columns": len(df.columns),
                                    "seconds": round(elapsed, 2)})
        log.info("%-32s %4d rows  %.1fs", name, len(df), elapsed)
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("wrote %d query results to %s", len(manifest["queries"]), OUT_DIR)


if __name__ == "__main__":
    main()
