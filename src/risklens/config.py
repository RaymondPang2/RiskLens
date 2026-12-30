"""Central configuration for RiskLens.

Reads settings from environment variables (optionally loaded from a local
``.env`` file) so that credentials and paths are never hard-coded.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv

if TYPE_CHECKING:  # imported lazily below: the Streamlit app runs without SQLAlchemy
    from sqlalchemy import URL, Engine

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

RAW_DATA_DIR = PROJECT_ROOT / os.getenv("RAW_DATA_DIR", "data/raw")
PROCESSED_DATA_DIR = PROJECT_ROOT / os.getenv("PROCESSED_DATA_DIR", "data/processed")
MODEL_DIR = PROJECT_ROOT / os.getenv("MODEL_DIR", "models")
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))


EXTERNAL_DATA_DIR = PROJECT_ROOT / "data" / "external"
LOG_DIR = PROJECT_ROOT / "logs"


def _app_root() -> Path:
    """Where the Streamlit app finds its tables and models.

    The repository root holds the results on real data. The public repository does not hold them, so
    there the app falls back to ``demo/``: the same layout, built from synthetic loans only.
    """
    if chosen := os.getenv("RISKLENS_APP_ROOT"):
        return PROJECT_ROOT / chosen
    marker, demo = Path("app/data/manifest.json"), PROJECT_ROOT / "demo"
    use_demo = not (PROJECT_ROOT / marker).exists() and (demo / marker).exists()
    return demo if use_demo else PROJECT_ROOT


APP_ROOT = _app_root()
RAW_SCHEMA = os.getenv("RAW_SCHEMA", "raw")


def _url(user: str, password: str, database: str) -> URL:
    from sqlalchemy import URL

    return URL.create(
        "postgresql+psycopg2",
        username=user or None,
        password=password or None,
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=database,
    )


def get_database_url() -> URL:
    """SQLAlchemy URL for the application user and RiskLens database.

    Built with ``URL.create`` so special characters in passwords are escaped.
    ``str()`` of the result masks the password, so it is safe to log.
    """
    return _url(
        os.getenv("POSTGRES_USER", ""),
        os.getenv("POSTGRES_PASSWORD", ""),
        os.getenv("POSTGRES_DB", "risklens"),
    )


def get_admin_database_url() -> URL:
    """SQLAlchemy URL for the superuser, connected to the ``postgres`` database.

    Only used by ``scripts/setup_database.py`` to create the role and database.
    """
    return _url(
        os.getenv("POSTGRES_ADMIN_USER", "postgres"),
        os.getenv("POSTGRES_ADMIN_PASSWORD", ""),
        "postgres",
    )


def get_engine(url: URL | None = None) -> Engine:
    """Create a SQLAlchemy engine (defaults to the application connection)."""
    from sqlalchemy import create_engine

    return create_engine(url or get_database_url(), pool_pre_ping=True)
