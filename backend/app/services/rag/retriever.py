"""Hybrid Search Engine combining pgvector cosine similarity + BM25/Postgres FTS via RRF."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Literal
import uuid

from rank_bm25 import BM25Okapi
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.llm import AIProviderFactory, get_ai_factory
from app.models.db_models import Document, DocumentChunk
from app.models.schemas import RetrievedChunkDTO
from app.services.ingestion.chunker import tokenize_for_bm25


@dataclass
class ScoredCandidate:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    doc_type: str
    chunk_code: str
    section: str
    content: str
    token_count: int
    metadata_json: dict
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    dense_rank: int | None = None
    bm25_rank: int | None = None


def reciprocal_rank_fusion(
    dense_ids: list[str],
    sparse_ids: list[str],
    *,
    k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
) -> dict[str, float]:
    """Compute Reciprocal Rank Fusion scores from two ranked ID lists.

    Formula: RRF(d) = w_dense / (k + rank_dense(d)) + w_sparse / (k + rank_sparse(d))
    """
    scores: dict[str, float] = {}
    for rank, doc_id in enumerate(dense_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + (dense_weight / (k + rank))
    for rank, doc_id in enumerate(sparse_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + (sparse_weight / (k + rank))
    return scores


def compute_section_intent_boost(query: str, section: str) -> float:
    """Metadata-aware section boost for section-aware chunks (zero for Unsegmented chunks)."""
    sec = section.lower()
    if sec in {"unsegmented", "general", ""}:
        return 0.0
    q = query.lower()
    boost_rules = {
        "education": ("education", "degree", "university", "certif", "b.s.", "m.s.", "gpa"),
        "projects": ("project", "pulseboard", "evalforge", "streamguard", "open-source", "portfolio"),
        "skills": ("skill", "stack", "tech", "language", "missing", "gap", "experience", "rust", "kubernetes", "airflow", "pytorch", "langchain"),
        "experience": ("experience", "production", "latency", "metric", "scaled", "built", "worked", "result", "impact"),
        "requirements": ("requirement", "must-have", "qualif", "gap", "missing", "role", "jd"),
        "preferred": ("preferred", "bonus", "nice to have", "opentelemetry", "airflow", "playwright"),
        "responsibilities": ("responsib", "role", "align", "platform", "hybrid search"),
    }
    keywords = boost_rules.get(sec, ())
    if any(kw in q for kw in keywords):
        return 0.0045
    return 0.0


def compute_bm25_scores(query: str, corpus_texts: list[str]) -> list[float]:
    """Compute normalized BM25Okapi lexical scores for a query against chunk texts."""
    if not corpus_texts:
        return []
    tokenized_corpus = [tokenize_for_bm25(doc) or ["_empty_"] for doc in corpus_texts]
    query_tokens = tokenize_for_bm25(query)
    if not query_tokens:
        return [0.0] * len(corpus_texts)

    bm25 = BM25Okapi(tokenized_corpus)
    raw_scores = [float(max(0.0, s)) for s in bm25.get_scores(query_tokens)]

    # Exact substring/term boost for technical acronyms (e.g. "C++", "Next.js", "pgvector")
    q_set = set(query_tokens)
    boosted: list[float] = []
    for idx, base_score in enumerate(raw_scores):
        doc_tokens = set(tokenized_corpus[idx])
        overlap = len(q_set & doc_tokens) / max(1, len(q_set))
        boosted.append(base_score + overlap * 0.75)

    max_score = max(boosted) if boosted else 0.0
    if max_score > 0:
        return [round(s / max_score, 4) for s in boosted]
    return [0.0] * len(corpus_texts)


async def hybrid_search(
    db: AsyncSession,
    *,
    query: str,
    document_ids: list[uuid.UUID] | None = None,
    chunking_strategy: Literal["hybrid_section_aware", "fixed_500"] = "hybrid_section_aware",
    retrieval_mode: Literal["hybrid_rrf", "dense_only", "bm25_only"] = "hybrid_rrf",
    top_k: int = 8,
    rrf_k: int = 60,
    ai_factory: AIProviderFactory | None = None,
) -> tuple[list[RetrievedChunkDTO], float]:
    """Execute Hybrid Dense (pgvector cosine) + Sparse (PostgreSQL FTS + BM25) RRF retrieval."""
    start = time.perf_counter()
    factory = ai_factory or get_ai_factory()

    query_embedding = await factory.embed_query(query)

    # PostgreSQL pgvector cosine similarity + PostgreSQL full-text ts_rank_cd
    cosine_similarity = (
        1.0 - DocumentChunk.embedding.cosine_distance(query_embedding)
    ).label("dense_score")
    pg_fts_score = func.ts_rank_cd(
        func.to_tsvector("english", DocumentChunk.content),
        func.plainto_tsquery("english", query),
    ).label("pg_fts_score")

    stmt = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            Document.title.label("document_title"),
            Document.doc_type,
            DocumentChunk.chunk_code,
            DocumentChunk.section,
            DocumentChunk.content,
            DocumentChunk.token_count,
            DocumentChunk.metadata_json,
            cosine_similarity,
            pg_fts_score,
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(DocumentChunk.chunking_strategy == chunking_strategy)
    )

    if document_ids:
        stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))

    # Bound candidate pool for free-tier Neon egress efficiency while keeping full coverage for small sets
    candidate_limit = max(top_k * 8, 60)
    stmt = stmt.order_by(cosine_similarity.desc()).limit(candidate_limit)

    rows = (await db.execute(stmt)).all()
    if not rows:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return [], latency_ms

    candidates: list[ScoredCandidate] = []
    texts: list[str] = []
    pg_fts_values: list[float] = []

    for row in rows:
        dense = float(row.dense_score) if row.dense_score is not None else 0.0
        if math.isnan(dense) or math.isinf(dense):
            dense = 0.0
        dense = max(0.0, min(1.0, dense))
        pg_fts = float(row.pg_fts_score) if row.pg_fts_score is not None else 0.0

        candidates.append(
            ScoredCandidate(
                chunk_id=row.id,
                document_id=row.document_id,
                document_title=row.document_title,
                doc_type=row.doc_type,
                chunk_code=row.chunk_code,
                section=row.section,
                content=row.content,
                token_count=row.token_count,
                metadata_json=row.metadata_json or {},
                dense_score=round(dense, 4),
            )
        )
        texts.append(row.content)
        pg_fts_values.append(pg_fts)

    # Combine BM25Okapi with Postgres FTS ts_rank_cd for technical + stemmed lexical precision
    bm25_scores = compute_bm25_scores(query, texts)
    max_fts = max(pg_fts_values) if pg_fts_values else 0.0
    for idx, cand in enumerate(candidates):
        norm_fts = (pg_fts_values[idx] / max_fts) if max_fts > 0 else 0.0
        cand.bm25_score = round(0.75 * bm25_scores[idx] + 0.25 * norm_fts, 4)

    # Rank lists for RRF
    dense_sorted = sorted(
        candidates, key=lambda c: (c.dense_score, c.bm25_score), reverse=True
    )
    sparse_sorted = sorted(
        candidates, key=lambda c: (c.bm25_score, c.dense_score), reverse=True
    )

    dense_rank_map = {str(c.chunk_id): r for r, c in enumerate(dense_sorted, start=1)}
    sparse_rank_map = {str(c.chunk_id): r for r, c in enumerate(sparse_sorted, start=1)}

    if retrieval_mode == "dense_only":
        rrf_scores = {
            str(c.chunk_id): round(1.0 / (rrf_k + dense_rank_map[str(c.chunk_id)]), 6)
            for c in candidates
        }
        final_sorted = dense_sorted
    elif retrieval_mode == "bm25_only":
        rrf_scores = {
            str(c.chunk_id): round(1.0 / (rrf_k + sparse_rank_map[str(c.chunk_id)]), 6)
            for c in candidates
        }
        final_sorted = sparse_sorted
    else:
        rrf_scores = reciprocal_rank_fusion(
            [str(c.chunk_id) for c in dense_sorted],
            [str(c.chunk_id) for c in sparse_sorted],
            k=rrf_k,
            dense_weight=1.0,
            sparse_weight=1.0,
        )
        for c in candidates:
            cid = str(c.chunk_id)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + compute_section_intent_boost(
                query, c.section
            )
        final_sorted = sorted(
            candidates,
            key=lambda c: (rrf_scores.get(str(c.chunk_id), 0.0), c.dense_score),
            reverse=True,
        )

    results: list[RetrievedChunkDTO] = []
    for cand in final_sorted[:top_k]:
        cid = str(cand.chunk_id)
        results.append(
            RetrievedChunkDTO(
                chunk_id=cand.chunk_id,
                document_id=cand.document_id,
                document_title=cand.document_title,
                doc_type=cand.doc_type,
                chunk_code=cand.chunk_code,
                section=cand.section,
                content=cand.content,
                token_count=cand.token_count,
                dense_score=cand.dense_score,
                bm25_score=cand.bm25_score,
                rrf_score=round(rrf_scores.get(cid, 0.0), 6),
                dense_rank=dense_rank_map.get(cid),
                bm25_rank=sparse_rank_map.get(cid),
                metadata_json=cand.metadata_json,
            )
        )

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return results, latency_ms
