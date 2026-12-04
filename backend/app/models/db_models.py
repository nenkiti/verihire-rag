"""SQLAlchemy async ORM models for VeriHire RAG on Neon Postgres + pgvector."""

from __future__ import annotations

from datetime import datetime, timezone
import uuid

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Document(Base):
    """Stores ingested resumes and job descriptions."""

    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    doc_type: Mapped[str] = mapped_column(
        String(32), nullable=False, index=True
    )  # "resume" | "job_description"
    demo_key: Mapped[str | None] = mapped_column(
        String(64), nullable=True, unique=True, index=True
    )
    candidate_or_role: Mapped[str] = mapped_column(
        String(160), nullable=False, default=""
    )
    chunking_strategy: Mapped[str] = mapped_column(
        String(64), nullable=False, default="hybrid_section_aware"
    )
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    char_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    metadata_json: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    chunks: Mapped[list["DocumentChunk"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class DocumentChunk(Base):
    """Stores chunked text, section metadata, lexical keywords, and pgvector embeddings."""

    __tablename__ = "document_chunks"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_code: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    section: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    chunking_strategy: Mapped[str] = mapped_column(
        String(64), nullable=False, default="hybrid_section_aware", index=True
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    lexical_keywords: Mapped[list] = mapped_column(
        JSONB, nullable=False, default=list
    )
    metadata_json: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    embedding: Mapped[list[float]] = mapped_column(Vector(768), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    document: Mapped["Document"] = relationship(back_populates="chunks")


class AnalysisSession(Base):
    """Stores resume-vs-JD gap analyses and custom RAG Q&A sessions with citations."""

    __tablename__ = "analysis_sessions"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    resume_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    jd_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    query: Mapped[str] = mapped_column(Text, nullable=False)
    mode: Mapped[str] = mapped_column(
        String(32), nullable=False, default="gap_analysis"
    )
    chunking_strategy: Mapped[str] = mapped_column(
        String(64), nullable=False, default="hybrid_section_aware"
    )
    answer_markdown: Mapped[str] = mapped_column(Text, nullable=False)
    match_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    matched_skills_json: Mapped[list] = mapped_column(
        JSONB, nullable=False, default=list
    )
    missing_skills_json: Mapped[list] = mapped_column(
        JSONB, nullable=False, default=list
    )
    citations_json: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    citation_accuracy: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    retrieval_latency_ms: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0
    )
    generation_latency_ms: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0
    )
    total_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    provider: Mapped[str] = mapped_column(String(32), nullable=False, default="gemini")
    model: Mapped[str] = mapped_column(
        String(64), nullable=False, default="gemini-2.5-flash"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class RagEvalRun(Base):
    """Persists automated evaluation benchmark runs for historical comparison."""

    __tablename__ = "rag_eval_runs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    run_name: Mapped[str] = mapped_column(String(160), nullable=False)
    strategy: Mapped[str] = mapped_column(
        String(64), nullable=False, index=True
    )  # "hybrid_section_aware" | "fixed_500"
    retrieval_mode: Mapped[str] = mapped_column(
        String(32), nullable=False, default="hybrid_rrf"
    )  # "hybrid_rrf" | "dense_only" | "bm25_only"
    judge_mode: Mapped[str] = mapped_column(
        String(32), nullable=False, default="llm_judge"
    )  # "llm_judge" | "deterministic"
    dataset_size: Mapped[int] = mapped_column(Integer, nullable=False, default=15)
    avg_faithfulness: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    avg_answer_relevancy: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0
    )
    avg_context_precision: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0
    )
    avg_context_recall: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0
    )
    avg_citation_accuracy: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0
    )
    hallucination_resistance: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0
    )
    avg_retrieval_latency_ms: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0
    )
    avg_generation_latency_ms: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0
    )
    total_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    estimated_cost_usd: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0
    )
    results_json: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
