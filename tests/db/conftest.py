"""Database tests run in a database of their own, created for the session and dropped after it.

The server is the PostgreSQL container from docker-compose.yml (or the CI service
container). The data that `make ingest` stored lives in another database on the same
server and is never touched.
"""

from __future__ import annotations

import secrets
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql

from ragbench.config import load_settings
from ragbench.db import connect, migrate
from ragbench.parse import ParsedDocument, build_document
from tests.unit.conftest import sample_lines

Connection = psycopg.Connection[tuple[object, ...]]


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    base = load_settings().database_url
    name = f"rag_test_{secrets.token_hex(4)}"
    try:
        admin = psycopg.connect(base, autocommit=True, connect_timeout=5)
    except psycopg.OperationalError as error:
        pytest.fail(f"PostgreSQL is not reachable at {base.rsplit('@', 1)[-1]}. Run `make db-up` first. ({error})")
    with admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        yield base.rsplit("/", 1)[0] + f"/{name}"
    finally:
        with psycopg.connect(base, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


@pytest.fixture(scope="session")
def migrated(database_url: str) -> list[str]:
    with connect(database_url) as connection:
        return migrate(connection)


@pytest.fixture
def connection(database_url: str, migrated: list[str]) -> Iterator[Connection]:
    """A connection to the migrated test database, with the data tables emptied first."""
    with connect(database_url) as conn:
        conn.execute("TRUNCATE documents, chunks, ingest_runs RESTART IDENTITY CASCADE")
        conn.commit()
        yield conn
        conn.rollback()


@pytest.fixture
def sample() -> ParsedDocument:
    pages, outline = sample_lines()
    return build_document("example", "Example Guide", pages, outline)
