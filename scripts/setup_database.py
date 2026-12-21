"""Create the RiskLens database role and database (idempotent).

Connects as the PostgreSQL superuser given by POSTGRES_ADMIN_USER /
POSTGRES_ADMIN_PASSWORD in .env, then creates:

* a login role POSTGRES_USER (no superuser, no createdb, no createrole)
* a database POSTGRES_DB owned by that role

Then, as the application role, it applies every SQL file in sql/schema/ in
order. Safe to rerun: existing objects are left in place.

Usage:
    python scripts/setup_database.py
"""

from __future__ import annotations

import logging
import os

from sqlalchemy import text

from risklens import config
from risklens.db import apply_schema_scripts

logger = logging.getLogger("setup_database")


def ensure_role_and_database() -> None:
    app_user = os.environ["POSTGRES_USER"]
    app_password = os.environ["POSTGRES_PASSWORD"]
    db_name = os.environ.get("POSTGRES_DB", "risklens")

    admin = config.get_engine(config.get_admin_database_url())
    # CREATE DATABASE cannot run inside a transaction block.
    with admin.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        exists = conn.execute(text("SELECT 1 FROM pg_roles WHERE rolname = :r"),
                              {"r": app_user}).scalar()
        ident = conn.dialect.identifier_preparer.quote(app_user)
        # Passwords cannot be bound parameters in CREATE/ALTER ROLE; quote as a literal.
        pw_literal = "'" + app_password.replace("'", "''") + "'"
        if exists:
            logger.info("role %s exists; refreshing its password from .env", app_user)
            conn.execute(text(f"ALTER ROLE {ident} WITH LOGIN PASSWORD {pw_literal}"))
        else:
            logger.info("creating role %s", app_user)
            conn.execute(text(
                f"CREATE ROLE {ident} WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE "
                f"PASSWORD {pw_literal}"
            ))

        db_exists = conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :d"),
                                 {"d": db_name}).scalar()
        db_ident = conn.dialect.identifier_preparer.quote(db_name)
        if db_exists:
            logger.info("database %s exists", db_name)
        else:
            logger.info("creating database %s owned by %s", db_name, app_user)
            conn.execute(text(f"CREATE DATABASE {db_ident} OWNER {ident} ENCODING 'UTF8'"))
        conn.execute(text(f"REVOKE ALL ON DATABASE {db_ident} FROM PUBLIC"))
        conn.execute(text(f"GRANT CONNECT, TEMPORARY ON DATABASE {db_ident} TO {ident}"))
    admin.dispose()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ensure_role_and_database()

    engine = config.get_engine()
    with engine.connect() as conn:
        version = conn.execute(text("SHOW server_version")).scalar()
        who = conn.execute(text("SELECT current_user, current_database()")).one()
    logger.info("connected as %s to %s (PostgreSQL %s)", who[0], who[1], version)

    apply_schema_scripts(engine)
    logger.info("schema scripts applied")


if __name__ == "__main__":
    main()
