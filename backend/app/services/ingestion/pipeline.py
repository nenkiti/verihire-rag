"""End-to-end document ingestion pipeline (Parse -> Chunk -> Embed -> Persist)."""

from __future__ import annotations

import logging
from typing import Literal

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.llm import AIProviderFactory, get_ai_factory
from app.models.db_models import Document, DocumentChunk
from app.services.ingestion.chunker import (
    TextChunk,
    chunk_fixed_500,
    chunk_hybrid_section_aware,
    extract_skills,
)
from app.services.ingestion.parser import normalize_extracted_text

logger = logging.getLogger(__name__)


async def ingest_document(
    db: AsyncSession,
    *,
    title: str,
    filename: str,
    doc_type: Literal["resume", "job_description"],
    raw_text: str,
    candidate_or_role: str = "",
    chunking_strategy: Literal["hybrid_section_aware", "fixed_500"] = "hybrid_section_aware",
    file_format: str = "txt",
    is_demo: bool = False,
    demo_key: str | None = None,
    index_both_strategies: bool = True,
    ai_factory: AIProviderFactory | None = None,
) -> Document:
    """Chunk, embed, and store a resume or JD in PostgreSQL + pgvector."""
    factory = ai_factory or get_ai_factory()
    cleaned_text = normalize_extracted_text(raw_text)
    if len(cleaned_text) < 20:
        raise ValueError("Document text is too short to index (minimum 20 characters).")

    hybrid_chunks = chunk_hybrid_section_aware(cleaned_text, doc_type=doc_type)
    fixed_chunks = (
        chunk_fixed_500(cleaned_text, doc_type=doc_type)
        if index_both_strategies or chunking_strategy == "fixed_500"
        else []
    )

    all_chunks: list[TextChunk] = []
    if index_both_strategies:
        all_chunks.extend(hybrid_chunks)
        all_chunks.extend(fixed_chunks)
    elif chunking_strategy == "fixed_500":
        all_chunks.extend(fixed_chunks)
    else:
        all_chunks.extend(hybrid_chunks)

    primary_chunks = (
        hybrid_chunks if chunking_strategy == "hybrid_section_aware" else fixed_chunks
    )
    detected_sections = sorted({c.section for c in hybrid_chunks})
    detected_skills = extract_skills(cleaned_text)

    # Batch-embed all chunk contents in a single provider call
    chunk_texts = [c.content for c in all_chunks]
    embeddings = await factory.embed_texts(chunk_texts)

    doc = Document(
        title=title.strip(),
        filename=filename.strip() or f"{title.lower().replace(' ', '_')}.txt",
        doc_type=doc_type,
        demo_key=demo_key,
        candidate_or_role=candidate_or_role.strip() or title.strip(),
        chunking_strategy=chunking_strategy,
        raw_text=cleaned_text,
        char_count=len(cleaned_text),
        chunk_count=len(primary_chunks),
        metadata_json={
            "file_format": file_format,
            "detected_sections": detected_sections,
            "extracted_skills": detected_skills,
            "hybrid_chunk_count": len(hybrid_chunks),
            "fixed_500_chunk_count": len(fixed_chunks),
            "embedding_model": factory.active_embedding_model,
        },
        is_demo=is_demo,
    )
    db.add(doc)
    await db.flush()

    for chunk_obj, vector in zip(all_chunks, embeddings, strict=True):
        db_chunk = DocumentChunk(
            document_id=doc.id,
            chunk_code=chunk_obj.chunk_code,
            chunk_index=chunk_obj.chunk_index,
            section=chunk_obj.section,
            chunking_strategy=chunk_obj.chunking_strategy,
            content=chunk_obj.content,
            token_count=chunk_obj.token_count,
            char_start=chunk_obj.char_start,
            char_end=chunk_obj.char_end,
            lexical_keywords=chunk_obj.lexical_keywords,
            metadata_json=chunk_obj.metadata,
            embedding=vector,
        )
        db.add(db_chunk)

    await db.commit()
    await db.refresh(doc)
    logger.info(
        "Ingested '%s' (%s): %d hybrid chunks, %d fixed_500 chunks",
        doc.title,
        doc.doc_type,
        len(hybrid_chunks),
        len(fixed_chunks),
    )
    return doc
