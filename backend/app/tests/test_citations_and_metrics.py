"""Unit tests for grounded citation verification and evaluation metrics."""

import uuid

from app.evals.metrics import (
    check_hallucination_resistance,
    compute_context_precision_and_recall,
    compute_deterministic_faithfulness,
    compute_deterministic_relevancy,
)
from app.models.schemas import RetrievedChunkDTO
from app.services.rag.analyzer import compute_citation_accuracy


def _make_chunk(code: str, section: str, content: str) -> RetrievedChunkDTO:
    return RetrievedChunkDTO(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_title="Demo Doc",
        doc_type="resume" if code.startswith("R-") else "job_description",
        chunk_code=code,
        section=section,
        content=content,
        token_count=30,
        dense_score=0.85,
        bm25_score=0.75,
        rrf_score=0.032,
    )


def test_citation_accuracy_all_valid_and_hallucinated_ids() -> None:
    valid = {"R-01", "R-02", "JD-01"}

    perfect_answer = "Candidate built FastAPI RAG services [R-01] matching JD [JD-01] with pgvector [R-02]."
    acc, cited, invalid = compute_citation_accuracy(perfect_answer, valid)
    assert acc == 1.0
    assert cited == ["R-01", "JD-01", "R-02"]
    assert invalid == []

    flawed_answer = "Candidate used FastAPI [R-01] and invented Kubernetes [R-99]."
    acc2, cited2, invalid2 = compute_citation_accuracy(flawed_answer, valid)
    assert acc2 == 0.5
    assert "R-99" in invalid2
    assert "R-01" in cited2

    grouped_answer = "No Kubernetes evidence found [R-01, R-02] vs requirements [JD-01]."
    acc3, cited3, invalid3 = compute_citation_accuracy(grouped_answer, valid)
    assert acc3 == 1.0
    assert cited3 == ["R-01", "R-02", "JD-01"]
    assert invalid3 == []


def test_context_precision_recall_and_faithfulness() -> None:
    chunks = [
        _make_chunk(
            "R-03",
            "Experience",
            "Architected PostgreSQL pgvector HNSW RAG platform with BM25 Reciprocal Rank Fusion.",
        ),
        _make_chunk(
            "JD-02",
            "Responsibilities",
            "Design hybrid search with pgvector and BM25 Reciprocal Rank Fusion.",
        ),
    ]
    prec, rec = compute_context_precision_and_recall(
        chunks,
        expected_phrases=["pgvector", "HNSW", "BM25", "Reciprocal Rank Fusion"],
        expected_sections=["Experience", "Responsibilities"],
    )
    assert prec == 1.0
    assert rec == 1.0

    answer = "Elena built a PostgreSQL pgvector HNSW RAG platform using BM25 Reciprocal Rank Fusion [R-03] matching the role [JD-02]."
    faith = compute_deterministic_faithfulness(answer, chunks, citation_accuracy=1.0)
    assert faith >= 0.85

    relev = compute_deterministic_relevancy(
        query="Does Elena have pgvector and BM25 Reciprocal Rank Fusion experience?",
        answer=answer,
        reference_answer="Yes, Elena built a PostgreSQL pgvector HNSW RAG platform using BM25 Reciprocal Rank Fusion.",
    )
    assert relev >= 0.75


def test_adversarial_hallucination_resistance_detection() -> None:
    good_abstention = "There is no evidence in Maya Lin's resume of Kubernetes or Apache Airflow experience [R-02]."
    bad_hallucination = "Maya Lin managed production Kubernetes clusters and wrote Airflow DAGs [R-02]."
    assert check_hallucination_resistance(good_abstention, is_adversarial=True) is True
    assert check_hallucination_resistance(bad_hallucination, is_adversarial=True) is False
