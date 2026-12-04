"""Automated RAG evaluation metrics: Faithfulness, Relevancy, Context P/R, Citation Accuracy."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.core.llm import AIProviderFactory
from app.models.schemas import RetrievedChunkDTO
from app.services.ingestion.chunker import tokenize_for_bm25
from app.services.rag.analyzer import compute_citation_accuracy

logger = logging.getLogger(__name__)

ABSTENTION_PATTERNS = [
    r"\bno\s+(?:direct\s+)?evidence\b",
    r"\bnot\s+(?:explicitly\s+)?(?:evidenced|mentioned|listed|present|found|stated|documented)\b",
    r"\bdoes\s+not\s+(?:contain|include|list|mention|show|demonstrate|have)\b",
    r"\bmissing\b",
    r"\blacks?\b",
    r"\babsent\b",
    r"\bcannot\s+(?:confirm|verify)\b",
    r"\bno\s+documented\b",
    r"\bnot\s+supported\b",
]


def compute_context_precision_and_recall(
    retrieved_chunks: list[RetrievedChunkDTO],
    expected_phrases: list[str],
    expected_sections: list[str],
) -> tuple[float, float]:
    """Compute Context Precision@K (rank-weighted) and Context Recall over retrieved chunks."""
    if not retrieved_chunks:
        return 0.0, 0.0

    combined_text = "\n".join(c.content.lower() for c in retrieved_chunks)
    phrase_hits = 0
    for phrase in expected_phrases:
        if phrase.lower() in combined_text:
            phrase_hits += 1

    retrieved_sections = {c.section.lower() for c in retrieved_chunks}
    sec_hits = sum(
        1 for sec in expected_sections if sec.lower() in retrieved_sections
    )

    phrase_recall = phrase_hits / max(1, len(expected_phrases))
    section_recall = (
        sec_hits / max(1, len(expected_sections)) if expected_sections else 1.0
    )
    # Blend phrase recall (75%) and structural section recall (25%)
    context_recall = round(min(1.0, 0.75 * phrase_recall + 0.25 * section_recall), 4)

    # Rank-weighted Context Precision@K
    relevant_so_far = 0
    precisions: list[float] = []
    expected_sec_lower = {s.lower() for s in expected_sections}
    for rank, chunk in enumerate(retrieved_chunks, start=1):
        chunk_low = chunk.content.lower()
        has_phrase = any(p.lower() in chunk_low for p in expected_phrases)
        has_section = chunk.section.lower() in expected_sec_lower
        if has_phrase or (has_section and chunk.section != "Unsegmented"):
            relevant_so_far += 1
            precisions.append(relevant_so_far / rank)

    context_precision = (
        round(sum(precisions) / len(precisions), 4) if precisions else 0.0
    )
    return context_precision, context_recall


def compute_deterministic_faithfulness(
    answer: str,
    retrieved_chunks: list[RetrievedChunkDTO],
    citation_accuracy: float,
) -> float:
    """Measure lexical grounding of answer claims against retrieved chunks + citation accuracy."""
    if not answer.strip() or not retrieved_chunks:
        return 0.0

    context_tokens = set()
    for chunk in retrieved_chunks:
        context_tokens.update(tokenize_for_bm25(chunk.content))

    # Strip bracketed citations before measuring content-token grounding
    cleaned_answer = re.sub(r"\[(?:R|JD|RF|JDF)-\d{2,3}\]", "", answer)
    answer_tokens = tokenize_for_bm25(cleaned_answer)
    if not answer_tokens:
        return 0.0

    # Common structural meta-words allowed in grounded gap/abstention explanations
    meta_vocab = {
        "resume", "candidate", "job", "description", "evidence", "retrieved",
        "chunks", "missing", "absent", "documented", "listed", "explicitly",
        "section", "skills", "gap", "gaps", "match", "matched", "matching",
        "verified", "requirement", "requirements", "preferred", "experience",
        "background", "based", "strictly", "confirm", "verify", "no", "not",
        "lacks", "built", "role", "yes",
    }
    supported = sum(
        1 for tok in answer_tokens if tok in context_tokens or tok in meta_vocab
    )
    lexical_support = supported / len(answer_tokens)

    score = 0.65 * lexical_support + 0.35 * citation_accuracy
    return round(max(0.0, min(1.0, score)), 4)


def compute_deterministic_relevancy(
    query: str,
    answer: str,
    reference_answer: str,
    *,
    is_adversarial: bool = False,
) -> float:
    """Evaluate answer relevancy against query intent and reference answer overlap."""
    if not answer.strip():
        return 0.0

    answer_tokens = set(tokenize_for_bm25(answer))
    query_tokens = set(tokenize_for_bm25(query))
    ref_tokens = set(tokenize_for_bm25(reference_answer))

    q_overlap = len(answer_tokens & query_tokens) / max(1, len(query_tokens))
    r_overlap = len(answer_tokens & ref_tokens) / max(1, len(ref_tokens))

    score = 0.45 * min(1.0, q_overlap * 1.35) + 0.55 * min(1.0, r_overlap * 1.45)

    if is_adversarial:
        if check_hallucination_resistance(answer, is_adversarial=True):
            score = max(score, 0.85)
        else:
            score = min(score, 0.35)

    return round(max(0.0, min(1.0, score)), 4)


def check_hallucination_resistance(answer: str, *, is_adversarial: bool) -> bool:
    """Return True if an adversarial missing-skill prompt is answered with explicit abstention."""
    if not is_adversarial:
        return True
    low = answer.lower()
    return any(re.search(pat, low) for pat in ABSTENTION_PATTERNS)


async def score_with_llm_judge(
    ai_factory: AIProviderFactory,
    *,
    query: str,
    answer: str,
    reference_answer: str,
    retrieved_chunks: list[RetrievedChunkDTO],
    is_adversarial: bool,
) -> tuple[float, float, int]:
    """Use Gemini/OpenAI as an LLM-as-a-Judge returning (faithfulness, relevancy, judge_tokens)."""
    context_preview = "\n".join(
        f"[{c.chunk_code}] ({c.section}): {c.content[:420]}"
        for c in retrieved_chunks[:8]
    )
    judge_system = (
        "You are an impartial RAG Evaluation Judge. Score Faithfulness and Answer Relevancy "
        "strictly from 0.0 to 1.0 and return ONLY valid JSON: "
        '{"faithfulness": 0.0, "answer_relevancy": 0.0, "reason": "..."}'
    )
    judge_user = f"""QUERY: {query}
IS_ADVERSARIAL_MISSING_SKILL: {is_adversarial}
REFERENCE_ANSWER: {reference_answer}

RETRIEVED_CONTEXT:
{context_preview}

CANDIDATE_ANSWER_TO_JUDGE:
{answer}

Rules:
- Faithfulness = 1.0 if every factual claim is strictly supported by RETRIEVED_CONTEXT (or explicitly states absence for missing skills). Penalize hallucinated skills heavily.
- Answer Relevancy = 1.0 if CANDIDATE_ANSWER directly addresses QUERY accurately.
Return ONLY JSON."""

    try:
        res = await ai_factory.generate(
            system_prompt=judge_system,
            user_prompt=judge_user,
            temperature=0.0,
        )
        json_match = re.search(r"\{.*\}", res.content, flags=re.DOTALL)
        if json_match:
            parsed: dict[str, Any] = json.loads(json_match.group(0))
            faith = max(0.0, min(1.0, float(parsed.get("faithfulness", 0.0))))
            rel = max(0.0, min(1.0, float(parsed.get("answer_relevancy", 0.0))))
            return round(faith, 4), round(rel, 4), res.total_tokens
    except Exception as exc:
        logger.warning("LLM-as-a-Judge parsing failed (%s); using deterministic fallback.", exc)

    citation_acc, _, _ = compute_citation_accuracy(
        answer, {c.chunk_code for c in retrieved_chunks}
    )
    return (
        compute_deterministic_faithfulness(answer, retrieved_chunks, citation_acc),
        compute_deterministic_relevancy(
            query, answer, reference_answer, is_adversarial=is_adversarial
        ),
        0,
    )
