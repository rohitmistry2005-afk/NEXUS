"""SQLite engine, session lifecycle, WAL/FK pragma enforcement, and health checks."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import Settings
from backend.app.core.exceptions import DatabaseError
from backend.app.core.logging import get_logger

logger = get_logger("database")


def create_sqlite_engine(settings: Settings, *, database_url: str | None = None) -> Engine:
    """Create a configured SQLAlchemy synchronous Engine for SQLite."""
    url = database_url or settings.sqlalchemy_database_url
    if url.startswith("sqlite:///") and not url.endswith(":memory:"):
        settings.resolved_database_path.parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(
        url,
        connect_args={
            "check_same_thread": False,
            "timeout": settings.sqlite_busy_timeout_ms / 1000.0,
        },
        pool_pre_ping=True,
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
        if isinstance(dbapi_connection, sqlite3.Connection):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute(f"PRAGMA busy_timeout={int(settings.sqlite_busy_timeout_ms)}")
            if not url.endswith(":memory:"):
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.close()

    return engine


class DatabaseManager:
    """Manages SQLAlchemy engine, short-lived sessions, and transaction boundaries."""

    def __init__(self, settings: Settings, *, database_url: str | None = None) -> None:
        self._settings = settings
        self.engine = create_sqlite_engine(settings, database_url=database_url)
        self.session_factory = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """Provide a transactional session scope with automatic commit/rollback."""
        session = self.session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def check_health(self) -> dict[str, Any]:
        """Verify database connectivity, foreign key enforcement, and core schema presence."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
                fk_enabled = conn.execute(text("PRAGMA foreign_keys")).scalar_one()
                journal_mode = conn.execute(text("PRAGMA journal_mode")).scalar_one()
                tables = {
                    row[0]
                    for row in conn.execute(
                        text("SELECT name FROM sqlite_master WHERE type='table'")
                    ).fetchall()
                }
            expected_tables = {"knowledge_bases", "sources", "ingestion_jobs"}
            schema_ready = expected_tables.issubset(tables)
            return {
                "healthy": True,
                "schema_ready": schema_ready,
                "foreign_keys_enabled": bool(fk_enabled),
                "journal_mode": str(journal_mode),
                "missing_tables": sorted(expected_tables - tables),
            }
        except Exception as exc:
            logger.error(
                "Database health check failed",
                extra={"extra_fields": {"error": str(exc)}},
            )
            raise DatabaseError("Database connectivity check failed.") from exc

    def dispose(self) -> None:
        self.engine.dispose()
