"""Unit tests for document parser and Hybrid Section-Aware vs Fixed-500 chunking."""

import pytest

from app.services.demo_seeder import DEMO_DOCUMENTS
from app.services.ingestion.chunker import (
    chunk_fixed_500,
    chunk_hybrid_section_aware,
    extract_skills,
)
from app.services.ingestion.parser import (
    UnsupportedFileTypeError,
    extract_text_from_bytes,
)


def test_extract_text_markdown_and_txt() -> None:
    raw = b"# Jane Doe\r\n\r\n## Skills\r\nPython, FastAPI, pgvector\x00"
    text, fmt = extract_text_from_bytes("resume.md", raw)
    assert fmt == "markdown"
    assert "\x00" not in text
    assert "FastAPI" in text

    txt, fmt2 = extract_text_from_bytes("jd.txt", b"Python and PostgreSQL")
    assert fmt2 == "txt"
    assert txt == "Python and PostgreSQL"


def test_rejects_unsupported_extension() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        extract_text_from_bytes("resume.docx", b"binary")


def test_hybrid_section_aware_chunking_preserves_sections() -> None:
    elena = next(
        d for d in DEMO_DOCUMENTS if d["demo_key"] == "demo_resume_ai_engineer"
    )
    chunks = chunk_hybrid_section_aware(elena["raw_text"], doc_type="resume")
    assert len(chunks) >= 5
    sections = {c.section for c in chunks}
    assert {"Summary", "Skills", "Experience", "Projects", "Education"}.issubset(
        sections
    )
    assert all(c.chunk_code.startswith("R-") for c in chunks)
    assert all(c.token_count > 0 for c in chunks)
    assert any("pgvector" in c.metadata["skills"] for c in chunks)


def test_fixed_500_chunking_baseline() -> None:
    jd = next(d for d in DEMO_DOCUMENTS if d["demo_key"] == "demo_jd_ai_platform")
    chunks = chunk_fixed_500(jd["raw_text"], doc_type="job_description")
    assert len(chunks) >= 3
    assert all(c.chunk_code.startswith("JDF-") for c in chunks)
    assert all(c.section == "Unsegmented" for c in chunks)
    assert all(len(c.content) <= 500 for c in chunks)


def test_extract_skills_handles_special_tokens() -> None:
    sample = "Built Next.js + TypeScript UIs and Python FastAPI services using pgvector, BM25, and CI/CD."
    skills = set(extract_skills(sample))
    assert {"Next.js", "TypeScript", "Python", "FastAPI", "pgvector", "BM25", "CI/CD"}.issubset(
        skills
    )
