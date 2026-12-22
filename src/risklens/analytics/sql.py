"""Build the SQL analytics layer and run the reusable analytical queries.

SQL files under ``sql/analytics/`` use unqualified object names and are executed
with ``search_path`` set to ``<analytics schema>, <source schema>``:

* ``ddl/*.sql`` create objects in the analytics schema (applied in filename order);
* ``queries/*.sql`` are single read-only ``SELECT`` statements.

The same files therefore build the real ``analytics`` layer on top of ``raw``
and, in the tests, a throwaway schema on top of synthetic loans.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, text

from risklens import config
from risklens.db import quote_ident

logger = logging.getLogger(__name__)

ANALYTICS_SQL_DIR = config.PROJECT_ROOT / "sql" / "analytics"
DDL_DIR = ANALYTICS_SQL_DIR / "ddl"
QUERY_DIR = ANALYTICS_SQL_DIR / "queries"
ANALYTICS_SCHEMA = "analytics"


def _search_path(engine: Engine, analytics_schema: str, source_schema: str) -> str:
    schemas = [analytics_schema] if analytics_schema == source_schema else [
        analytics_schema, source_schema]
    return ", ".join(quote_ident(engine, s) for s in schemas)


def _execute(conn, sql: str):
    """Run SQL through the DBAPI cursor without parameters.

    With no parameters psycopg2 sends the text verbatim, so ``%`` (LIKE patterns,
    to_char formats) needs no escaping.
    """
    cursor = conn.connection.dbapi_connection.cursor()
    cursor.execute(sql)
    return cursor


def build_analytics_layer(engine: Engine, analytics_schema: str = ANALYTICS_SCHEMA,
                          source_schema: str | None = None,
                          ddl_dir: Path = DDL_DIR) -> list[tuple[str, float]]:
    """Apply ``ddl/*.sql`` in order; returns (file, seconds) for each script.

    Every script drops and recreates its objects, so rebuilding is safe and
    also refreshes the materialized view.
    """
    source_schema = source_schema or config.RAW_SCHEMA
    applied = []
    with engine.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {quote_ident(engine, analytics_schema)}"))
        conn.execute(text(
            f"SET LOCAL search_path TO {_search_path(engine, analytics_schema, source_schema)}"))
        for path in sorted(ddl_dir.glob("*.sql")):
            start = time.perf_counter()
            _execute(conn, path.read_text(encoding="utf-8")).close()
            elapsed = time.perf_counter() - start
            applied.append((path.name, elapsed))
            logger.info("applied %s in %.1fs (schema %s)", path.name, elapsed, analytics_schema)
    return applied


def list_queries(query_dir: Path = QUERY_DIR) -> list[str]:
    """Names (file stems) of the analytical queries, in filename order."""
    return [p.stem for p in sorted(query_dir.glob("*.sql"))]


def query_sql(name: str, query_dir: Path = QUERY_DIR) -> str:
    path = query_dir / f"{name}.sql"
    if not path.exists():
        raise FileNotFoundError(f"no analytics query named {name!r} in {query_dir}")
    return path.read_text(encoding="utf-8")


def run_sql(engine: Engine, sql: str, analytics_schema: str = ANALYTICS_SCHEMA,
            source_schema: str | None = None) -> pd.DataFrame:
    """Run one SELECT with the analytics search_path; NUMERIC values become floats."""
    source_schema = source_schema or config.RAW_SCHEMA
    with engine.begin() as conn:
        conn.execute(text(
            f"SET LOCAL search_path TO {_search_path(engine, analytics_schema, source_schema)}"))
        cursor = _execute(conn, sql)
        columns = [d[0] for d in cursor.description]
        df = pd.DataFrame(cursor.fetchall(), columns=columns)
        cursor.close()
    for col in df.columns:
        if df[col].dtype == object:
            converted = pd.to_numeric(df[col], errors="coerce")
            # convert Decimal columns; leave text columns alone
            if converted.notna().sum() == df[col].notna().sum() and df[col].notna().any():
                sample = df[col].dropna().iloc[0]
                if not isinstance(sample, str):
                    df[col] = converted.astype("float64")
    return df


def run_query(engine: Engine, name: str, analytics_schema: str = ANALYTICS_SCHEMA,
              source_schema: str | None = None, query_dir: Path = QUERY_DIR) -> pd.DataFrame:
    """Run ``queries/<name>.sql`` and return the result as a DataFrame."""
    return run_sql(engine, query_sql(name, query_dir), analytics_schema, source_schema)
