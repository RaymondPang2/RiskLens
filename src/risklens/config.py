"""Central configuration for RiskLens.

Reads settings from environment variables (optionally loaded from a local
``.env`` file) so that credentials and paths are never hard-coded.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

RAW_DATA_DIR = PROJECT_ROOT / os.getenv("RAW_DATA_DIR", "data/raw")
PROCESSED_DATA_DIR = PROJECT_ROOT / os.getenv("PROCESSED_DATA_DIR", "data/processed")
MODEL_DIR = PROJECT_ROOT / os.getenv("MODEL_DIR", "models")
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))


def get_database_url() -> str:
    """Build a SQLAlchemy PostgreSQL URL from environment variables."""
    user = os.getenv("POSTGRES_USER", "")
    password = os.getenv("POSTGRES_PASSWORD", "")
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    db = os.getenv("POSTGRES_DB", "risklens")
    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"
