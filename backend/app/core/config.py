"""Application configuration using Pydantic Settings v2."""

from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Central configuration for VeriHire RAG backend."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "VeriHire RAG API"
    app_version: str = "1.0.0"
    environment: str = Field(default="development", alias="ENVIRONMENT")

    # Database
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/verihire",
        alias="DATABASE_URL",
    )
    database_url_unpooled: str | None = Field(
        default=None, alias="DATABASE_URL_UNPOOLED"
    )

    # AI Providers (Google Gemini Free Tier default, optional OpenAI fallback)
    llm_provider: str = Field(default="auto", alias="LLM_PROVIDER")
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    gemini_embedding_model: str = Field(
        default="text-embedding-004", alias="GEMINI_EMBEDDING_MODEL"
    )
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small", alias="OPENAI_EMBEDDING_MODEL"
    )

    # Vector dimensions (768 matches Gemini text-embedding-004 & gemini-embedding-001 truncated)
    embedding_dimensions: int = Field(default=768, alias="EMBEDDING_DIMENSIONS")

    # CORS & Seeding
    cors_origins: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000",
        alias="CORS_ORIGINS",
    )
    auto_seed_demo: bool = Field(default=True, alias="AUTO_SEED_DEMO")

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or ["*"]

    @property
    def active_provider(self) -> str:
        requested = self.llm_provider.lower().strip()
        if requested == "mock":
            return "mock"
        if requested == "gemini" and self.gemini_api_key:
            return "gemini"
        if requested == "openai" and self.openai_api_key:
            return "openai"
        if self.gemini_api_key:
            return "gemini"
        if self.openai_api_key:
            return "openai"
        return "mock"

    def normalize_asyncpg_url(self, raw_url: str) -> tuple[str, dict[str, Any]]:
        """Normalize Postgres URLs for SQLAlchemy + asyncpg + Neon PgBouncer."""
        url = raw_url.strip().strip('"').strip("'")
        if url.startswith("postgres://"):
            url = "postgresql+asyncpg://" + url[len("postgres://") :]
        elif url.startswith("postgresql://") and "+asyncpg" not in url:
            url = "postgresql+asyncpg://" + url[len("postgresql://") :]

        parsed = urlparse(url)
        query_pairs = dict(parse_qsl(parsed.query, keep_blank_values=True))

        # Remove params asyncpg does not accept
        sslmode = query_pairs.pop("sslmode", None)
        ssl_param = query_pairs.pop("ssl", None)
        query_pairs.pop("channel_binding", None)

        connect_args: dict[str, Any] = {}
        host = (parsed.hostname or "").lower()
        needs_ssl = (
            sslmode in {"require", "verify-ca", "verify-full", "prefer"}
            or ssl_param in {"require", "true", "1"}
            or "neon.tech" in host
        )
        if needs_ssl:
            connect_args["ssl"] = "require"

        # Neon PgBouncer transaction pooling requires disabling asyncpg prepared statement cache
        if "-pooler" in host:
            connect_args["statement_cache_size"] = 0

        clean_query = urlencode(query_pairs)
        clean_url = urlunparse(parsed._replace(query=clean_query))
        return clean_url, connect_args

    @property
    def async_database_config(self) -> tuple[str, dict[str, Any]]:
        return self.normalize_asyncpg_url(self.database_url)

    @property
    def unpooled_database_config(self) -> tuple[str, dict[str, Any]]:
        raw = self.database_url_unpooled or self.database_url
        return self.normalize_asyncpg_url(raw)


@lru_cache
def get_settings() -> Settings:
    return Settings()
