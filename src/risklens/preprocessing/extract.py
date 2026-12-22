"""Memory-efficient extraction of origination-time columns from PostgreSQL.

Only columns from :func:`risklens.features.registry.extract_columns` are read:
post-origination (leakage) columns never leave the database. Rows are
streamed with a server-side cursor in chunks; NUMERIC values are cast to
double precision in SQL (avoiding slow Python ``Decimal`` objects) and then
downcast to float32.
"""

from __future__ import annotations

from collections.abc import Iterator

import pandas as pd
from sqlalchemy import Engine, text

from risklens.db import quote_ident
from risklens.features.registry import extract_columns
from risklens.ingestion.schema import COLUMN_SPEC, LOANS_TABLE


def select_sql(engine: Engine, schema: str, columns: list[str]) -> str:
    parts = []
    for col in columns:
        q = quote_ident(engine, col)
        kind = COLUMN_SPEC[col]
        if kind == "numeric":
            parts.append(f"{q}::double precision AS {q}")
        else:
            parts.append(q)
    return (f"SELECT {', '.join(parts)} FROM {quote_ident(engine, schema)}.{LOANS_TABLE} "
            "ORDER BY id")


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        kind = COLUMN_SPEC.get(col)
        if kind == "month_date":
            df[col] = pd.to_datetime(df[col])
        elif kind in ("numeric", "integer"):
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
        elif kind == "bigint":
            df[col] = pd.to_numeric(df[col]).astype("int64")
    return df


def stream_loans(engine: Engine, schema: str, columns: list[str] | None = None,
                 chunksize: int = 100_000) -> Iterator[pd.DataFrame]:
    """Yield chunks of ``schema.loans`` with compact dtypes."""
    columns = columns or extract_columns()
    sql = select_sql(engine, schema, columns)
    with engine.connect().execution_options(stream_results=True) as conn:
        for chunk in pd.read_sql(text(sql), conn, chunksize=chunksize):
            yield _downcast(chunk)


def snapshot_date(engine: Engine, schema: str) -> pd.Timestamp:
    """Data snapshot month: the latest month in which any payment was recorded.

    Reads one aggregate of a post-origination column; that column itself is
    never extracted.
    """
    with engine.connect() as conn:
        value = conn.execute(text(
            f"SELECT max(last_pymnt_d) FROM {quote_ident(engine, schema)}.{LOANS_TABLE}"
        )).scalar_one()
    if value is None:
        raise ValueError("cannot determine snapshot date: last_pymnt_d is empty")
    return pd.Timestamp(value)
