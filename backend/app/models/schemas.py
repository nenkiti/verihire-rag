"""Pydantic v2 request and response schemas for VeriHire RAG API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
import uuid

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    environment: str
    db_connected: bool
    pgvector_enabled: bool
    ai_provider: str
    chat_model: str
    embedding_model: str
    demo_resumes: int
    demo_jds: int
    eval_runs: int
    timestamp: datetime


class DocumentTextUploadRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=255)
    doc_type: Literal["resume", "job_description"]
    content: str = Field(..., min_length=30)
    candidate_or_role: str = Field(default="", max_length=160)
    chunking_strategy: Literal["hybrid_section_aware", "fixed_500"] = (
        "hybrid_section_aware"
    )


class DocumentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    filename: str
    doc_type: str
    demo_key: str | None = None
    candidate_or_role: str
    chunking_strategy: str
    char_count: int
    chunk_count: int
    metadata_json: dict[str, Any] = Field(default_factory=dict)
    is_demo: bool
    created_at: datetime


class ChunkInspectorItem(BaseModel):
    id: uuid.UUID
    document_id: uuid.UUID
    chunk_code: str
    chunk_index: int
    section: str
    chunking_strategy: str
    content: str
    token_count: int
    char_start: int
    char_end: int
    lexical_keywords: list[str]
    metadata_json: dict[str, Any]
    embedding_preview: list[float]
    embedding_dims: int
    embedding_norm: float


class DocumentDetailResponse(BaseModel):
    document: DocumentSummary
    raw_text: str
    chunks: list[ChunkInspectorItem]


class HybridSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    document_ids: list[uuid.UUID] | None = None
    chunking_strategy: Literal["hybrid_section_aware", "fixed_500"] = (
        "hybrid_section_aware"
    )
    retrieval_mode: Literal["hybrid_rrf", "dense_only", "bm25_only"] = "hybrid_rrf"
    top_k: int = Field(default=6, ge=1, le=20)


class RetrievedChunkDTO(BaseModel):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    doc_type: str
    chunk_code: str
    section: str
    content: str
    token_count: int
    dense_score: float
    bm25_score: float
    rrf_score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None
    metadata_json: dict[str, Any] = Field(default_factory=dict)


class HybridSearchResponse(BaseModel):
    query: str
    retrieval_mode: str
    chunking_strategy: str
    latency_ms: float
    results: list[RetrievedChunkDTO]


class AnalysisRequest(BaseModel):
    resume_id: uuid.UUID
    jd_id: uuid.UUID
    query: str = Field(
        default="Perform a comprehensive candidate fit and skill-gap analysis against the target job description. Cite every claim using exact [Chunk ID] references.",
        min_length=5,
        max_length=1500,
    )
    mode: Literal["gap_analysis", "custom_qa"] = "gap_analysis"
    chunking_strategy: Literal["hybrid_section_aware", "fixed_500"] = (
        "hybrid_section_aware"
    )
    retrieval_mode: Literal["hybrid_rrf", "dense_only", "bm25_only"] = "hybrid_rrf"
    top_k: int = Field(default=8, ge=2, le=16)


class CitedSkillItem(BaseModel):
    skill: str
    evidence: str
    citations: list[str] = Field(default_factory=list)


class AnalysisResponse(BaseModel):
    session_id: uuid.UUID
    resume_id: uuid.UUID
    jd_id: uuid.UUID
    resume_title: str
    jd_title: str
    query: str
    mode: str
    chunking_strategy: str
    retrieval_mode: str
    answer_markdown: str
    match_score: float
    matched_skills: list[CitedSkillItem]
    missing_skills: list[CitedSkillItem]
    citations: list[RetrievedChunkDTO]
    cited_chunk_codes: list[str]
    invalid_citation_codes: list[str]
    citation_accuracy: float
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_tokens: int
    provider: str
    model: str
    created_at: datetime


class AnalysisSessionListItem(BaseModel):
    id: uuid.UUID
    resume_id: uuid.UUID
    jd_id: uuid.UUID
    query: str
    mode: str
    match_score: float
    citation_accuracy: float
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_tokens: int
    provider: str
    model: str
    created_at: datetime


class EvalRunRequest(BaseModel):
    run_name: str = Field(default="", max_length=160)
    strategy: Literal["hybrid_section_aware", "fixed_500"] = "hybrid_section_aware"
    retrieval_mode: Literal["hybrid_rrf", "dense_only", "bm25_only"] = "hybrid_rrf"
    judge_mode: Literal["llm_judge", "deterministic"] = "deterministic"
    max_cases: int = Field(default=15, ge=1, le=15)


class EvalCaseResultDTO(BaseModel):
    case_id: str
    category: str
    is_adversarial: bool
    query: str
    resume_key: str
    jd_key: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    citation_accuracy: float
    hallucination_passed: bool
    retrieval_latency_ms: float
    generation_latency_ms: float
    tokens: int
    retrieved_sections: list[str]
    cited_codes: list[str]
    answer_preview: str


class EvalRunResponse(BaseModel):
    id: uuid.UUID
    run_name: str
    strategy: str
    retrieval_mode: str
    judge_mode: str
    dataset_size: int
    avg_faithfulness: float
    avg_answer_relevancy: float
    avg_context_precision: float
    avg_context_recall: float
    avg_citation_accuracy: float
    hallucination_resistance: float
    avg_retrieval_latency_ms: float
    avg_generation_latency_ms: float
    total_tokens: int
    estimated_cost_usd: float
    results: list[EvalCaseResultDTO]
    created_at: datetime
