"""Database helpers: applying schema scripts and simple queries."""

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import Engine, text

from risklens import config

logger = logging.getLogger(__name__)

SCHEMA_SQL_DIR = config.PROJECT_ROOT / "sql" / "schema"

#: Scripts in sql/schema/ that create schemas themselves (run without search_path).
DATABASE_LEVEL_PREFIX = "00_"


def quote_ident(engine: Engine, name: str) -> str:
    return engine.dialect.identifier_preparer.quote(name)


def apply_schema_scripts(
    engine: Engine,
    schema: str | None = None,
    directory: Path = SCHEMA_SQL_DIR,
    include_database_level: bool = True,
) -> list[str]:
    """Apply ``sql/schema/*.sql`` in filename order.

    Table DDL is written without a schema prefix and executed with
    ``search_path`` set to ``schema`` (default: ``RAW_SCHEMA``), so the same
    scripts can build the real ``raw`` schema or an isolated test schema.
    All statements use ``IF NOT EXISTS``, so reapplying is safe.
    """
    schema = schema or config.RAW_SCHEMA
    applied = []
    with engine.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {quote_ident(engine, schema)}"))
        for path in sorted(directory.glob("*.sql")):
            is_db_level = path.name.startswith(DATABASE_LEVEL_PREFIX)
            if is_db_level and not include_database_level:
                continue
            sql = path.read_text(encoding="utf-8")
            if not is_db_level:
                conn.execute(text(f"SET LOCAL search_path TO {quote_ident(engine, schema)}"))
            conn.exec_driver_sql(sql)
            applied.append(path.name)
            logger.info("applied %s%s", path.name, "" if is_db_level else f" (schema {schema})")
    return applied


def drop_schema(engine: Engine, schema: str) -> None:
    """Drop a schema and everything in it (used by tests)."""
    if schema in {"raw", "clean", "analytics", "public"}:
        raise ValueError(f"refusing to drop protected schema {schema!r}")
    with engine.begin() as conn:
        conn.execute(text(f"DROP SCHEMA IF EXISTS {quote_ident(engine, schema)} CASCADE"))
