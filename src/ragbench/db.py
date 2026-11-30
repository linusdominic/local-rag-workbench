"""Connections and migrations.

Migrations are the numbered .sql files in migrations/. Each one runs once, in a
transaction, and is recorded in schema_migrations.

    python -m ragbench.db migrate
"""

from __future__ import annotations

import sys
from pathlib import Path

import psycopg

from ragbench.config import ROOT, load_settings

MIGRATIONS_DIR = ROOT / "migrations"


def connect(database_url: str) -> psycopg.Connection[tuple[object, ...]]:
    return psycopg.connect(database_url, autocommit=False)


def migrate(connection: psycopg.Connection[tuple[object, ...]], directory: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply every migration that has not run yet. Returns the names applied this time."""
    with connection.cursor() as cursor:
        cursor.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
        )
        cursor.execute("SELECT name FROM schema_migrations")
        done = {str(row[0]) for row in cursor.fetchall()}
    connection.commit()
    applied = []
    for path in sorted(directory.glob("*.sql")):
        if path.name in done:
            continue
        with connection.cursor() as cursor:
            cursor.execute(path.read_text(encoding="utf-8").encode("utf-8"))
            cursor.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,))
        connection.commit()
        applied.append(path.name)
    return applied


def vector_literal(vector: list[float]) -> str:
    """pgvector's text form. Passed as a bound parameter and cast with ::vector."""
    return "[" + ",".join(f"{x:.9g}" for x in vector) + "]"


def main() -> None:
    if sys.argv[1:] != ["migrate"]:
        raise SystemExit("usage: python -m ragbench.db migrate")
    with connect(load_settings().database_url) as connection:
        applied = migrate(connection)
    print("migrations applied: " + (", ".join(applied) if applied else "none (up to date)"))


if __name__ == "__main__":
    main()
