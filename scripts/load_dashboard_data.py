"""Phase 8: copy the verified Phase 7 results into PostgreSQL for Power BI (~20 s).

    python scripts/load_dashboard_data.py

Needs the analytics schema (scripts/run_analytics.py) and the Phase 7 outputs
(models/phase7/test_predictions.parquet, reports/evaluation/). Safe to rerun.
"""

from __future__ import annotations

from risklens import config
from risklens.analytics.sql import ANALYTICS_SCHEMA, run_sql
from risklens.dashboard.model_results import load_phase7, write_tables


def main() -> None:
    engine = config.get_engine()
    for name, n in write_tables(engine, load_phase7(), ANALYTICS_SCHEMA).items():
        print(f"{name}: {n:,} rows")
    joined = int(run_sql(engine, "SELECT count(*) AS n FROM vw_pbi_fact_test_score")["n"].iloc[0])
    scored = int(run_sql(engine, "SELECT count(*) AS n FROM model_test_score")["n"].iloc[0])
    if joined != scored:
        raise SystemExit(f"only {joined:,} of {scored:,} scored loans join to loan_base")
    print(f"vw_pbi_fact_test_score: {joined:,} rows, every scored loan matched")


if __name__ == "__main__":
    main()
