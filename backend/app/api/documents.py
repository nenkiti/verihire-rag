"""Document ingestion, Chunk & Vector Inspector, and Hybrid Search test endpoints."""

from __future__ import annotations

import math
from typing import Literal
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.models.db_models import Document, DocumentChunk
from app.models.schemas import (
    ChunkInspectorItem,
    DocumentDetailResponse,
    DocumentSummary,
    DocumentTextUploadRequest,
    HybridSearchRequest,
    HybridSearchResponse,
)
from app.services.demo_seeder import seed_demo_data
from app.services.ingestion.parser import (
    UnsupportedFileTypeError,
    extract_text_from_bytes,
)
from app.services.ingestion.pipeline import ingest_document
from app.services.rag.retriever import hybrid_search

router = APIRouter(prefix="/api/documents", tags=["Documents & Vector Inspector"])

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB safety limit for free-tier hosting


@router.get("", response_model=list[DocumentSummary])
async def list_documents(
    doc_type: Literal["resume", "job_description"] | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
) -> list[DocumentSummary]:
    """List ingested resumes and/or job descriptions."""
    stmt = select(Document).order_by(Document.is_demo.desc(), Document.created_at.desc())
    if doc_type:
        stmt = stmt.where(Document.doc_type == doc_type)
    docs = (await db.scalars(stmt)).all()
    return [DocumentSummary.model_validate(d) for d in docs]


@router.post("/upload", response_model=DocumentSummary, status_code=201)
async def upload_document_file(
    file: UploadFile = File(...),
    doc_type: Literal["resume", "job_description"] = Form(...),
    title: str = Form(default=""),
    candidate_or_role: str = Form(default=""),
    chunking_strategy: Literal["hybrid_section_aware", "fixed_500"] = Form(
        default="hybrid_section_aware"
    ),
    db: AsyncSession = Depends(get_db),
) -> DocumentSummary:
    """Upload a PDF, TXT, or Markdown resume or job description."""
    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413, detail="File exceeds 5 MB maximum upload size."
        )
    filename = file.filename or "upload.txt"
    try:
        extracted_text, file_format = extract_text_from_bytes(filename, raw_bytes)
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=422, detail=f"Could not extract text from file: {exc}"
        ) from exc

    if len(extracted_text.strip()) < 20:
        raise HTTPException(
            status_code=422,
            detail="Extracted document text is too short (fewer than 20 characters). Please upload a text-selectable PDF, TXT, or Markdown file.",
        )

    doc_title = title.strip() or filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").title()
    doc = await ingest_document(
        db,
        title=doc_title,
        filename=filename,
        doc_type=doc_type,
        raw_text=extracted_text,
        candidate_or_role=candidate_or_role or doc_title,
        chunking_strategy=chunking_strategy,
        file_format=file_format,
        index_both_strategies=True,
    )
    return DocumentSummary.model_validate(doc)


@router.post("/text", response_model=DocumentSummary, status_code=201)
async def upload_document_text(
    payload: DocumentTextUploadRequest,
    db: AsyncSession = Depends(get_db),
) -> DocumentSummary:
    """Ingest a resume or job description directly from pasted Markdown/plain text."""
    try:
        doc = await ingest_document(
            db,
            title=payload.title,
            filename=f"{payload.title.lower().replace(' ', '_')[:40]}.md",
            doc_type=payload.doc_type,
            raw_text=payload.content,
            candidate_or_role=payload.candidate_or_role or payload.title,
            chunking_strategy=payload.chunking_strategy,
            file_format="markdown",
            index_both_strategies=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return DocumentSummary.model_validate(doc)


@router.get("/{document_id}", response_model=DocumentDetailResponse)
async def get_document_detail(
    document_id: uuid.UUID,
    strategy: Literal["hybrid_section_aware", "fixed_500"] = Query(
        default="hybrid_section_aware"
    ),
    db: AsyncSession = Depends(get_db),
) -> DocumentDetailResponse:
    """Return full document text and inspected chunks with vector previews & lexical terms."""
    doc = await db.scalar(select(Document).where(Document.id == document_id))
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    chunks = (
        await db.scalars(
            select(DocumentChunk)
            .where(
                DocumentChunk.document_id == document_id,
                DocumentChunk.chunking_strategy == strategy,
            )
            .order_by(DocumentChunk.chunk_index.asc())
        )
    ).all()

    inspector_items: list[ChunkInspectorItem] = []
    for ch in chunks:
        vec = list(ch.embedding) if ch.embedding is not None else []
        norm = round(math.sqrt(sum(float(v) * float(v) for v in vec)), 4) if vec else 0.0
        inspector_items.append(
            ChunkInspectorItem(
                id=ch.id,
                document_id=ch.document_id,
                chunk_code=ch.chunk_code,
                chunk_index=ch.chunk_index,
                section=ch.section,
                chunking_strategy=ch.chunking_strategy,
                content=ch.content,
                token_count=ch.token_count,
                char_start=ch.char_start,
                char_end=ch.char_end,
                lexical_keywords=list(ch.lexical_keywords or []),
                metadata_json=dict(ch.metadata_json or {}),
                embedding_preview=[round(float(v), 5) for v in vec[:10]],
                embedding_dims=len(vec),
                embedding_norm=norm,
            )
        )

    return DocumentDetailResponse(
        document=DocumentSummary.model_validate(doc),
        raw_text=doc.raw_text,
        chunks=inspector_items,
    )


@router.delete("/{document_id}", status_code=204, response_class=Response)
async def delete_document(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Delete a user-uploaded document (cascades to chunks & sessions)."""
    doc = await db.scalar(select(Document).where(Document.id == document_id))
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    await db.delete(doc)
    await db.commit()
    return Response(status_code=204)


@router.post("/search", response_model=HybridSearchResponse)
async def test_hybrid_search(
    payload: HybridSearchRequest,
    db: AsyncSession = Depends(get_db),
) -> HybridSearchResponse:
    """Interactive Hybrid Search (pgvector + BM25 RRF) tester for the Vector Inspector tab."""
    results, latency_ms = await hybrid_search(
        db,
        query=payload.query,
        document_ids=payload.document_ids,
        chunking_strategy=payload.chunking_strategy,
        retrieval_mode=payload.retrieval_mode,
        top_k=payload.top_k,
    )
    return HybridSearchResponse(
        query=payload.query,
        retrieval_mode=payload.retrieval_mode,
        chunking_strategy=payload.chunking_strategy,
        latency_ms=latency_ms,
        results=results,
    )


@router.post("/seed-demo")
async def trigger_demo_seed(db: AsyncSession = Depends(get_db)) -> dict[str, int]:
    """Idempotently ensure demo resumes, JDs, and baseline benchmarks exist."""
    return await seed_demo_data(db)
