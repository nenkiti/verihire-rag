"""Grounded RAG Gap-Analysis & Custom Q&A engine with strict [Chunk ID] citation enforcement."""

from __future__ import annotations

import logging
import re
from typing import Literal
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.llm import AIProviderFactory, get_ai_factory
from app.models.db_models import AnalysisSession, Document
from app.models.schemas import AnalysisResponse, CitedSkillItem, RetrievedChunkDTO
from app.services.ingestion.chunker import extract_skills
from app.services.rag.retriever import hybrid_search

logger = logging.getLogger(__name__)

CITATION_BRACKET_PATTERN = re.compile(
    r"\[((?:R|JD|RF|JDF)-\d{2,3}(?:\s*,\s*(?:R|JD|RF|JDF)-\d{2,3})*)\]"
)
SINGLE_CODE_PATTERN = re.compile(r"(?:R|JD|RF|JDF)-\d{2,3}")

SYSTEM_PROMPT = """You are VeriHire RAG, a Staff Technical Recruiter & AI Verification Engine.
You evaluate candidate resumes strictly against target job descriptions using ONLY the retrieved context chunks provided.

STRICT GROUNDING RULES:
1. Every factual claim, skill match, work experience detail, metric, or skill gap MUST be backed by one or more exact inline citations using individual bracketed Chunk IDs from the context, e.g. [R-02] [JD-03] (always use separate brackets per Chunk ID rather than comma-separated lists).
2. NEVER invent, assume, or extrapolate skills, years of experience, tools, or degrees that are not explicitly stated in the retrieved resume chunks.
3. If the user asks about a skill or qualification that is NOT present in the retrieved resume chunks, explicitly state that it is NOT evidenced in the candidate's resume and cite the closest relevant resume chunk(s) and JD chunk(s) to explain the gap.
4. Only cite Chunk IDs that appear verbatim in the provided CONTEXT section. Do not fabricate Chunk IDs.
5. Structure your response cleanly in Markdown:
   - **Executive Verdict**: Concise summary with citations.
   - **Verified Strengths & Skill Matches**: Bullet points citing both resume `[R-xx]` and JD `[JD-xx]` chunks.
   - **Identified Skill Gaps & Risks**: Bullet points citing JD requirements `[JD-xx]` and missing/partial resume evidence `[R-xx]`.
   - **Recommended Interview Probe Questions**: 2-3 targeted technical follow-up questions grounded in the gaps.
"""


def _iter_citation_codes(text: str) -> list[str]:
    codes: list[str] = []
    for bracket in CITATION_BRACKET_PATTERN.finditer(text):
        codes.extend(SINGLE_CODE_PATTERN.findall(bracket.group(1)))
    return codes


def extract_citations(text: str) -> list[str]:
    """Extract unique ordered citation codes like R-01, JD-02 from markdown text."""
    seen: set[str] = set()
    ordered: list[str] = []
    for code in _iter_citation_codes(text):
        if code not in seen:
            seen.add(code)
            ordered.append(code)
    return ordered


def compute_citation_accuracy(
    answer_text: str, valid_chunk_codes: set[str]
) -> tuple[float, list[str], list[str]]:
    """Deterministic citation verification.

    Returns (accuracy_0_to_1, all_cited_codes, invalid_codes).
    """
    raw_matches = _iter_citation_codes(answer_text)
    if not raw_matches:
        return 0.0, [], []

    valid_hits = [code for code in raw_matches if code in valid_chunk_codes]
    invalid_unique = sorted({code for code in raw_matches if code not in valid_chunk_codes})
    unique_cited = extract_citations(answer_text)
    accuracy = round(len(valid_hits) / len(raw_matches), 4)
    return accuracy, unique_cited, invalid_unique


def compute_grounded_skill_matrix(
    resume_doc: Document,
    jd_doc: Document,
    retrieved_chunks: list[RetrievedChunkDTO],
) -> tuple[float, list[CitedSkillItem], list[CitedSkillItem]]:
    """Compute deterministic evidence-backed skill matches, gaps, and match score."""
    resume_skills = set(
        (resume_doc.metadata_json or {}).get("extracted_skills")
        or extract_skills(resume_doc.raw_text)
    )
    jd_skills = list(
        (jd_doc.metadata_json or {}).get("extracted_skills")
        or extract_skills(jd_doc.raw_text)
    )

    resume_chunks = [c for c in retrieved_chunks if c.doc_type == "resume"]
    jd_chunks = [c for c in retrieved_chunks if c.doc_type == "job_description"]

    def find_citing_chunks(skill: str, chunks: list[RetrievedChunkDTO]) -> list[str]:
        low = skill.lower()
        codes = [
            c.chunk_code
            for c in chunks
            if low in c.content.lower()
            or skill in (c.metadata_json or {}).get("skills", [])
        ]
        if not codes and chunks:
            return [chunks[0].chunk_code]
        return codes[:2]

    matched: list[CitedSkillItem] = []
    missing: list[CitedSkillItem] = []

    for skill in jd_skills:
        jd_cites = find_citing_chunks(skill, jd_chunks)
        if skill in resume_skills:
            res_cites = find_citing_chunks(skill, resume_chunks)
            matched.append(
                CitedSkillItem(
                    skill=skill,
                    evidence=f"Confirmed in candidate resume ({', '.join(res_cites)}) and required in JD ({', '.join(jd_cites)}).",
                    citations=list(dict.fromkeys(res_cites + jd_cites)),
                )
            )
        else:
            missing.append(
                CitedSkillItem(
                    skill=skill,
                    evidence=f"Requested in job description ({', '.join(jd_cites)}), but no direct evidence found in candidate resume.",
                    citations=jd_cites,
                )
            )

    if jd_skills:
        skill_ratio = len(matched) / len(jd_skills)
    else:
        skill_ratio = 0.5

    # Blend lexical skill overlap (70%) with average dense alignment of top retrieved resume chunks (30%)
    avg_dense = (
        sum(c.dense_score for c in resume_chunks[:4]) / max(1, len(resume_chunks[:4]))
        if resume_chunks
        else 0.5
    )
    score = round(min(98.0, max(12.0, (skill_ratio * 0.72 + avg_dense * 0.28) * 100.0)), 1)
    return score, matched, missing


def format_context_block(chunks: list[RetrievedChunkDTO]) -> str:
    """Render retrieved chunks with explicit [Chunk ID] labels for grounded prompting."""
    lines: list[str] = []
    for chunk in chunks:
        role_label = "RESUME" if chunk.doc_type == "resume" else "JOB DESCRIPTION"
        lines.append(
            f"[{chunk.chunk_code}] ({role_label} | Section: {chunk.section} | "
            f"RRF: {chunk.rrf_score:.4f} | Dense: {chunk.dense_score:.2f} | BM25: {chunk.bm25_score:.2f}):\n"
            f"{chunk.content}"
        )
    return "\n\n".join(lines)


async def run_rag_analysis(
    db: AsyncSession,
    *,
    resume_id: uuid.UUID,
    jd_id: uuid.UUID,
    query: str,
    mode: Literal["gap_analysis", "custom_qa"] = "gap_analysis",
    chunking_strategy: Literal["hybrid_section_aware", "fixed_500"] = "hybrid_section_aware",
    retrieval_mode: Literal["hybrid_rrf", "dense_only", "bm25_only"] = "hybrid_rrf",
    top_k: int = 8,
    persist: bool = True,
    ai_factory: AIProviderFactory | None = None,
) -> AnalysisResponse:
    """Run full Hybrid Retrieval -> Grounded LLM Generation -> Citation Audit -> Persist."""
    factory = ai_factory or get_ai_factory()

    resume_doc = await db.scalar(select(Document).where(Document.id == resume_id))
    jd_doc = await db.scalar(select(Document).where(Document.id == jd_id))
    if not resume_doc or resume_doc.doc_type != "resume":
        raise ValueError(f"Resume document '{resume_id}' not found.")
    if not jd_doc or jd_doc.doc_type != "job_description":
        raise ValueError(f"Job Description document '{jd_id}' not found.")

    # Retrieve balanced evidence from both the Resume and the JD
    per_doc_k = max(2, top_k // 2)
    search_query = (
        f"{query} {jd_doc.candidate_or_role} {' '.join((jd_doc.metadata_json or {}).get('extracted_skills', [])[:10])}"
        if mode == "gap_analysis"
        else query
    )

    resume_chunks, res_lat = await hybrid_search(
        db,
        query=search_query,
        document_ids=[resume_id],
        chunking_strategy=chunking_strategy,
        retrieval_mode=retrieval_mode,
        top_k=per_doc_k,
        ai_factory=factory,
    )
    jd_chunks, jd_lat = await hybrid_search(
        db,
        query=search_query,
        document_ids=[jd_id],
        chunking_strategy=chunking_strategy,
        retrieval_mode=retrieval_mode,
        top_k=per_doc_k,
        ai_factory=factory,
    )
    retrieval_latency_ms = round(res_lat + jd_lat, 2)

    combined_chunks = resume_chunks + jd_chunks
    valid_codes = {c.chunk_code for c in combined_chunks}

    match_score, matched_skills, missing_skills = compute_grounded_skill_matrix(
        resume_doc, jd_doc, combined_chunks
    )

    context_block = format_context_block(combined_chunks)
    matched_summary = ", ".join(s.skill for s in matched_skills) or "None detected"
    missing_summary = ", ".join(s.skill for s in missing_skills) or "None detected"

    user_prompt = f"""ANALYSIS MODE: {mode}
CANDIDATE RESUME: {resume_doc.title}
TARGET JOB DESCRIPTION: {jd_doc.title}
USER QUERY: {query}

PRELIMINARY EXTRACTED SKILL SIGNALS (verify against chunks below before citing):
- Matched Skills: {matched_summary}
- Potentially Missing Skills: {missing_summary}

RETRIEVED EVIDENCE CHUNKS (use ONLY these [Chunk ID] tags):
{context_block}

Respond thoroughly and strictly cite every claim with valid [Chunk ID] tags from the list above."""

    gen_result = await factory.generate(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.1,
    )

    citation_accuracy, cited_codes, invalid_codes = compute_citation_accuracy(
        gen_result.content, valid_codes
    )

    session_obj = AnalysisSession(
        resume_id=resume_id,
        jd_id=jd_id,
        query=query,
        mode=mode,
        chunking_strategy=chunking_strategy,
        answer_markdown=gen_result.content,
        match_score=match_score,
        matched_skills_json=[s.model_dump() for s in matched_skills],
        missing_skills_json=[s.model_dump() for s in missing_skills],
        citations_json=[c.model_dump(mode="json") for c in combined_chunks],
        citation_accuracy=citation_accuracy,
        retrieval_latency_ms=retrieval_latency_ms,
        generation_latency_ms=gen_result.latency_ms,
        total_tokens=gen_result.total_tokens,
        provider=gen_result.provider,
        model=gen_result.model,
    )

    if persist:
        db.add(session_obj)
        await db.commit()
        await db.refresh(session_obj)
    else:
        session_obj.id = uuid.uuid4()
        from app.models.db_models import utcnow

        session_obj.created_at = utcnow()

    return AnalysisResponse(
        session_id=session_obj.id,
        resume_id=resume_id,
        jd_id=jd_id,
        resume_title=resume_doc.title,
        jd_title=jd_doc.title,
        query=query,
        mode=mode,
        chunking_strategy=chunking_strategy,
        retrieval_mode=retrieval_mode,
        answer_markdown=gen_result.content,
        match_score=match_score,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        citations=combined_chunks,
        cited_chunk_codes=cited_codes,
        invalid_citation_codes=invalid_codes,
        citation_accuracy=citation_accuracy,
        retrieval_latency_ms=retrieval_latency_ms,
        generation_latency_ms=gen_result.latency_ms,
        total_tokens=gen_result.total_tokens,
        provider=gen_result.provider,
        model=gen_result.model,
        created_at=session_obj.created_at,
    )
