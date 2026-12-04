"""Health check and Render cold-start wake-up endpoint."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter
from sqlalchemy import func, select

from app.core.config import get_settings
from app.core.database import AsyncSessionLocal, check_db_health
from app.core.llm import get_ai_factory
from app.models.db_models import Document, RagEvalRun
from app.models.schemas import HealthResponse

router = APIRouter(prefix="/api", tags=["Health"])


@router.get("/health", response_model=HealthResponse)
async def get_health() -> HealthResponse:
    """Fast wake-up & diagnostics endpoint pinged by the frontend Wake-Up Banner."""
    settings = get_settings()
    factory = get_ai_factory()
    db_ok, has_vector = await check_db_health()

    demo_resumes = 0
    demo_jds = 0
    eval_runs = 0

    if db_ok:
        async with AsyncSessionLocal() as session:
            demo_resumes = int(
                await session.scalar(
                    select(func.count())
                    .select_from(Document)
                    .where(Document.doc_type == "resume")
                )
                or 0
            )
            demo_jds = int(
                await session.scalar(
                    select(func.count())
                    .select_from(Document)
                    .where(Document.doc_type == "job_description")
                )
                or 0
            )
            eval_runs = int(
                await session.scalar(select(func.count()).select_from(RagEvalRun)) or 0
            )

    return HealthResponse(
        status="ok" if (db_ok and has_vector) else "degraded",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        db_connected=db_ok,
        pgvector_enabled=has_vector,
        ai_provider=factory.provider_name,
        chat_model=factory.active_chat_model,
        embedding_model=factory.active_embedding_model,
        demo_resumes=demo_resumes,
        demo_jds=demo_jds,
        eval_runs=eval_runs,
        timestamp=datetime.now(timezone.utc),
    )
