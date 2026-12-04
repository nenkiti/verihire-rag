"""Async SQLAlchemy database engine, session factory, and pgvector initialization."""

from collections.abc import AsyncGenerator
import logging

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import NullPool

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Declarative base for all VeriHire ORM models."""


settings = get_settings()
db_url, db_connect_args = settings.async_database_config

engine: AsyncEngine = create_async_engine(
    db_url,
    connect_args=db_connect_args,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=5,
    pool_recycle=300,
    echo=False,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding an async database session."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_db() -> None:
    """Enable pgvector extension, create tables, and ensure indexes exist.

    Uses the unpooled/direct Neon URL when configured so DDL statements bypass PgBouncer.
    """
    from app.models import db_models  # noqa: F401 - register ORM tables

    ddl_url, ddl_connect_args = settings.unpooled_database_config
    ddl_engine = create_async_engine(
        ddl_url,
        connect_args=ddl_connect_args,
        poolclass=NullPool,
        echo=False,
    )
    try:
        async with ddl_engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
            await conn.run_sync(Base.metadata.create_all)
            # GIN full-text index for fast PostgreSQL lexical search
            await conn.execute(
                text(
                    """
                    CREATE INDEX IF NOT EXISTS idx_document_chunks_content_fts
                    ON document_chunks
                    USING GIN (to_tsvector('english', content));
                    """
                )
            )
            # HNSW cosine similarity index for pgvector dense retrieval
            await conn.execute(
                text(
                    """
                    CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
                    ON document_chunks
                    USING hnsw (embedding vector_cosine_ops);
                    """
                )
            )
        logger.info("Database initialized with pgvector and hybrid search indexes.")
    finally:
        await ddl_engine.dispose()


async def check_db_health() -> tuple[bool, bool]:
    """Return (db_connected, pgvector_enabled)."""
    try:
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                text(
                    "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector');"
                )
            )
            has_vector = bool(result.scalar())
            return True, has_vector
    except Exception as exc:
        logger.warning("Database health check failed: %s", exc)
        return False, False
