"""Async SQLAlchemy engine and session factory.

Database URL is read from config.  When the ``database.url`` is not set
(or set to an empty string) the module falls back to an in-memory SQLite
database — useful in development and tests without PostgreSQL.

Usage::

    from storage.db import get_session

    async with get_session() as session:
        session.add(obj)
        await session.commit()
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

logger = logging.getLogger(__name__)

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""


def _resolve_url() -> str:
    """Return the database URL, falling back to SQLite in-memory."""
    # 1. Explicit env var (useful in tests / CI)
    url = os.environ.get("DEDUP_DATABASE_URL", "")
    if url:
        return url

    # 2. Config file
    try:
        from api.config import get_api_config  # lazy import to avoid circular deps

        # ApiConfig doesn't carry the DB URL directly; read from raw YAML
        import yaml
        from pathlib import Path

        cfg_path_env = os.environ.get("DEDUP_CONFIG")
        if cfg_path_env:
            with open(cfg_path_env) as fh:
                data = yaml.safe_load(fh) or {}
            url = data.get("database", {}).get("url", "")
        else:
            default = Path(__file__).parent.parent.parent / "config" / "config.yaml"
            if default.exists():
                with default.open() as fh:
                    data = yaml.safe_load(fh) or {}
                url = data.get("database", {}).get("url", "")
    except Exception:
        pass

    if url:
        return url

    # 3. Fallback: SQLite in-memory (aiosqlite)
    logger.warning("No database URL configured — using SQLite in-memory (aiosqlite)")
    return "sqlite+aiosqlite://"


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        url = _resolve_url()
        connect_args = {}
        if url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
        _engine = create_async_engine(
            url,
            echo=False,
            connect_args=connect_args,
        )
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=get_engine(),
            expire_on_commit=False,
            class_=AsyncSession,
        )
    return _session_factory


@asynccontextmanager
async def get_session() -> AsyncIterator[AsyncSession]:
    """Yield an async database session, rolling back on exception."""
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def create_tables() -> None:
    """Create all tables defined in ORM models (idempotent)."""
    # Import models so their metadata is populated
    from storage import models as _  # noqa: F401

    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables ensured.")


async def reset_engine() -> None:
    """Dispose current engine — used in tests to swap databases."""
    global _engine, _session_factory
    if _engine:
        await _engine.dispose()
    _engine = None
    _session_factory = None
