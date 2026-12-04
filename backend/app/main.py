"""FastAPI application entrypoint for VeriHire RAG."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.analysis import router as analysis_router
from app.api.documents import router as documents_router
from app.api.evals import router as evals_router
from app.api.health import router as health_router
from app.core.config import get_settings
from app.core.database import AsyncSessionLocal, init_db
from app.services.demo_seeder import seed_demo_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize pgvector schema and idempotently seed demo data on startup."""
    try:
        await init_db()
        if settings.auto_seed_demo:
            async with AsyncSessionLocal() as db:
                await seed_demo_data(db)
    except Exception as exc:
        # Keep app bootable so /api/health can report degraded state clearly
        logger.error("Startup DB initialization/seeding encountered an error: %s", exc)
    yield


app = FastAPI(
    title="VeriHire RAG API",
    version=settings.app_version,
    description=(
        "Production-grade, $0-hosted Retrieval-Augmented Generation API for Resume & "
        "Job Description Gap Analysis with Hybrid Search (pgvector + BM25 RRF), "
        "strict grounded [Chunk ID] citations, and an automated Evaluation Harness."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(documents_router)
app.include_router(analysis_router)
app.include_router(evals_router)


@app.get("/", tags=["Root"])
async def root() -> dict[str, str]:
    return {
        "service": "VeriHire RAG API",
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/api/health",
    }
