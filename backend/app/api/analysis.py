"""RAG Gap-Analysis & Grounded Citation Q&A endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.models.db_models import AnalysisSession, Document
from app.models.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    AnalysisSessionListItem,
    CitedSkillItem,
    RetrievedChunkDTO,
)
from app.services.rag.analyzer import compute_citation_accuracy, run_rag_analysis

router = APIRouter(prefix="/api/analysis", tags=["RAG Analyzer"])


@router.post("/run", response_model=AnalysisResponse)
async def execute_analysis(
    payload: AnalysisRequest,
    db: AsyncSession = Depends(get_db),
) -> AnalysisResponse:
    """Run grounded RAG gap analysis or custom recruiter/candidate Q&A with [Chunk ID] citations."""
    try:
        return await run_rag_analysis(
            db,
            resume_id=payload.resume_id,
            jd_id=payload.jd_id,
            query=payload.query,
            mode=payload.mode,
            chunking_strategy=payload.chunking_strategy,
            retrieval_mode=payload.retrieval_mode,
            top_k=payload.top_k,
            persist=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"RAG analysis failed: {exc}"
        ) from exc


@router.get("/sessions", response_model=list[AnalysisSessionListItem])
async def list_analysis_sessions(
    limit: int = Query(default=20, ge=1, le=50),
    db: AsyncSession = Depends(get_db),
) -> list[AnalysisSessionListItem]:
    """List recent saved analysis sessions."""
    rows = (
        await db.scalars(
            select(AnalysisSession)
            .order_by(AnalysisSession.created_at.desc())
            .limit(limit)
        )
    ).all()
    return [
        AnalysisSessionListItem(
            id=r.id,
            resume_id=r.resume_id,
            jd_id=r.jd_id,
            query=r.query,
            mode=r.mode,
            match_score=r.match_score,
            citation_accuracy=r.citation_accuracy,
            retrieval_latency_ms=r.retrieval_latency_ms,
            generation_latency_ms=r.generation_latency_ms,
            total_tokens=r.total_tokens,
            provider=r.provider,
            model=r.model,
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.get("/sessions/{session_id}", response_model=AnalysisResponse)
async def get_analysis_session(
    session_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> AnalysisResponse:
    """Retrieve a saved analysis session with its full grounded citations."""
    row = await db.scalar(
        select(AnalysisSession).where(AnalysisSession.id == session_id)
    )
    if not row:
        raise HTTPException(status_code=404, detail="Analysis session not found.")

    resume_doc = await db.scalar(select(Document).where(Document.id == row.resume_id))
    jd_doc = await db.scalar(select(Document).where(Document.id == row.jd_id))
    citations = [RetrievedChunkDTO.model_validate(c) for c in (row.citations_json or [])]
    _, cited_codes, invalid_codes = compute_citation_accuracy(
        row.answer_markdown, {c.chunk_code for c in citations}
    )

    return AnalysisResponse(
        session_id=row.id,
        resume_id=row.resume_id,
        jd_id=row.jd_id,
        resume_title=resume_doc.title if resume_doc else "Resume",
        jd_title=jd_doc.title if jd_doc else "Job Description",
        query=row.query,
        mode=row.mode,
        chunking_strategy=row.chunking_strategy,
        retrieval_mode="hybrid_rrf",
        answer_markdown=row.answer_markdown,
        match_score=row.match_score,
        matched_skills=[
            CitedSkillItem.model_validate(s) for s in (row.matched_skills_json or [])
        ],
        missing_skills=[
            CitedSkillItem.model_validate(s) for s in (row.missing_skills_json or [])
        ],
        citations=citations,
        cited_chunk_codes=cited_codes,
        invalid_citation_codes=invalid_codes,
        citation_accuracy=row.citation_accuracy,
        retrieval_latency_ms=row.retrieval_latency_ms,
        generation_latency_ms=row.generation_latency_ms,
        total_tokens=row.total_tokens,
        provider=row.provider,
        model=row.model,
        created_at=row.created_at,
    )
