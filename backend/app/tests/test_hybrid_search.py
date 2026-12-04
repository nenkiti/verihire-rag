"""Unit tests for BM25 lexical scoring, Reciprocal Rank Fusion, and offline evaluation."""

from app.evals.evaluator import run_offline_evaluation
from app.services.rag.retriever import compute_bm25_scores, reciprocal_rank_fusion


def test_reciprocal_rank_fusion_boosts_consensus_documents() -> None:
    # Chunk 'b' is ranked #2 in dense and #1 in sparse -> highest consensus RRF score
    dense = ["a", "b", "c", "d"]
    sparse = ["b", "c", "e", "a"]
    scores = reciprocal_rank_fusion(dense, sparse, k=60)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    assert ranked[0][0] == "b"
    assert scores["b"] > scores["a"]
    assert scores["b"] > scores["e"]


def test_bm25_surfaces_exact_technical_terms() -> None:
    corpus = [
        "Built React and Tailwind CSS landing pages deployed on Vercel.",
        "Architected PostgreSQL pgvector HNSW cosine indexes with BM25 Reciprocal Rank Fusion.",
        "Managed sprint planning and stakeholder roadmap documentation.",
    ]
    scores = compute_bm25_scores("pgvector BM25 Reciprocal Rank Fusion", corpus)
    assert len(scores) == 3
    assert scores[1] == max(scores)
    assert scores[1] > scores[0]
    assert scores[1] > scores[2]


def test_offline_eval_hybrid_passes_regression_gates() -> None:
    baseline = run_offline_evaluation(
        strategy="fixed_500", retrieval_mode="dense_only", max_cases=15
    )
    hybrid = run_offline_evaluation(
        strategy="hybrid_section_aware", retrieval_mode="hybrid_rrf", max_cases=15
    )
    assert baseline.dataset_size == 15
    assert hybrid.dataset_size == 15
    assert hybrid.avg_citation_accuracy == 1.0
    assert hybrid.hallucination_resistance >= 0.75
    assert hybrid.avg_context_recall >= baseline.avg_context_recall
