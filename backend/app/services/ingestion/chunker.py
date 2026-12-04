"""Hybrid Section-Aware + Fixed-500 chunking engines for resumes and job descriptions."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re
from typing import Literal

from app.core.llm import estimate_tokens

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "of", "on", "or", "that", "the", "to", "was",
    "were", "will", "with", "this", "their", "our", "you", "your", "we", "using",
    "used", "into", "over", "under", "across", "within", "including", "role",
    "work", "team", "years", "year", "experience", "strong", "ability",
}

CANONICAL_SKILLS = [
    "Python", "TypeScript", "JavaScript", "Java", "Go", "Rust", "C++", "SQL",
    "PostgreSQL", "pgvector", "MySQL", "MongoDB", "Redis", "Snowflake", "BigQuery",
    "FastAPI", "Django", "Flask", "Node.js", "Express", "Next.js", "React", "Vue",
    "Tailwind CSS", "HTML", "CSS", "GraphQL", "REST API", "gRPC",
    "LangChain", "LangGraph", "RAG", "LLM", "OpenAI", "Gemini", "PyTorch",
    "TensorFlow", "Hugging Face", "Transformers", "scikit-learn", "vLLM", "MLflow",
    "Docker", "Kubernetes", "Terraform", "AWS", "GCP", "Azure", "GitHub Actions",
    "CI/CD", "Linux", "Airflow", "Kafka", "Spark", "dbt", "Pandas", "NumPy",
    "Playwright", "Jest", "Pytest", "Vitest", "Cypress", "Storybook", "Figma",
    "BM25", "Hybrid Search", "Prompt Engineering", "Evaluation", "Vector Database",
    "Microservices", "System Design", "Asyncio", "SQLAlchemy", "Prisma", "Vercel",
    "Render", "Neon", "Prometheus", "Grafana", "OpenTelemetry",
]

SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "Summary",
        re.compile(
            r"^(?:#+\s*)?(?:professional\s+summary|summary|profile|objective|about\s+(?:me|the\s+role|us)|overview)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "Skills",
        re.compile(
            r"^(?:#+\s*)?(?:technical\s+skills|core\s+skills|skills|tech\s+stack|technologies|competencies|tools)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "Experience",
        re.compile(
            r"^(?:#+\s*)?(?:work\s+experience|professional\s+experience|experience|employment\s+history|career\s+history)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "Projects",
        re.compile(
            r"^(?:#+\s*)?(?:selected\s+projects|key\s+projects|projects|open\s+source|portfolio)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "Education",
        re.compile(
            r"^(?:#+\s*)?(?:education|academic\s+background|certifications|education\s*&\s*certifications)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "Responsibilities",
        re.compile(
            r"^(?:#+\s*)?(?:responsibilities|what\s+you(?:'ll|\s+will)\s+do|key\s+responsibilities|duties)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "Requirements",
        re.compile(
            r"^(?:#+\s*)?(?:requirements|must[- ]have(?:\s+qualifications)?|required\s+qualifications|qualifications|minimum\s+qualifications)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "Preferred",
        re.compile(
            r"^(?:#+\s*)?(?:preferred\s+qualifications|nice\s+to\s+have|bonus\s+points|preferred)\s*:?$",
            re.IGNORECASE,
        ),
    ),
]


@dataclass
class TextChunk:
    """Intermediate chunk produced by a chunking strategy."""

    chunk_code: str
    chunk_index: int
    section: str
    chunking_strategy: Literal["hybrid_section_aware", "fixed_500"]
    content: str
    token_count: int
    char_start: int
    char_end: int
    lexical_keywords: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def tokenize_for_bm25(text: str) -> list[str]:
    """Normalize text into BM25-friendly lexical tokens (preserving C++, Next.js, etc.)."""
    raw = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\+\#\.\-/]{0,30}", text.lower())
    tokens: list[str] = []
    for tok in raw:
        cleaned = tok.strip(".-/")
        if len(cleaned) >= 2 and cleaned not in STOPWORDS:
            tokens.append(cleaned)
    return tokens


def extract_lexical_keywords(text: str, top_n: int = 12) -> list[str]:
    """Return top frequency-ranked lexical tokens for inspection and metadata."""
    tokens = tokenize_for_bm25(text)
    counts = Counter(tokens)
    return [word for word, _ in counts.most_common(top_n)]


def extract_skills(text: str) -> list[str]:
    """Extract canonical technical skills mentioned in text."""
    found: list[str] = []
    lowered = text.lower()
    for skill in CANONICAL_SKILLS:
        pattern = r"(?<![a-z0-9])" + re.escape(skill.lower()) + r"(?![a-z0-9])"
        if re.search(pattern, lowered):
            found.append(skill)
    return found


def detect_section_heading(line: str) -> str | None:
    """Return canonical section label if the line looks like a structural header."""
    stripped = line.strip()
    if not stripped or len(stripped) > 70:
        return None
    for label, pattern in SECTION_PATTERNS:
        if pattern.match(stripped):
            return label
    # Catch markdown headings like "## Work Experience (2022-2026)"
    if stripped.startswith("#"):
        heading_text = stripped.lstrip("#").strip().lower()
        for keyword, label in [
            ("experience", "Experience"),
            ("skill", "Skills"),
            ("project", "Projects"),
            ("education", "Education"),
            ("certif", "Education"),
            ("responsib", "Responsibilities"),
            ("require", "Requirements"),
            ("qualif", "Requirements"),
            ("prefer", "Preferred"),
            ("nice to have", "Preferred"),
            ("summary", "Summary"),
            ("about", "Summary"),
        ]:
            if keyword in heading_text:
                return label
    return None


def _split_recursive(text: str, max_chars: int = 680, overlap: int = 90) -> list[str]:
    """Recursively split a section by paragraphs -> lines -> sentences -> hard window."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    # Try paragraph split first
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if len(paragraphs) > 1:
        return _pack_units(paragraphs, max_chars=max_chars, overlap=overlap, sep="\n\n")

    # Try line/bullet split next
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) > 1:
        return _pack_units(lines, max_chars=max_chars, overlap=overlap, sep="\n")

    # Sentence split
    sentences = [
        s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()
    ]
    if len(sentences) > 1:
        return _pack_units(sentences, max_chars=max_chars, overlap=overlap, sep=" ")

    # Hard character window fallback
    chunks: list[str] = []
    step = max(100, max_chars - overlap)
    for start in range(0, len(text), step):
        piece = text[start : start + max_chars].strip()
        if piece:
            chunks.append(piece)
        if start + max_chars >= len(text):
            break
    return chunks


def _pack_units(
    units: list[str], max_chars: int, overlap: int, sep: str
) -> list[str]:
    """Greedily pack text units into bounded chunks with trailing context overlap."""
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for unit in units:
        if len(unit) > max_chars:
            if current:
                chunks.append(sep.join(current).strip())
                current = []
                current_len = 0
            chunks.extend(_split_recursive(unit, max_chars=max_chars, overlap=overlap))
            continue

        added_len = len(unit) + (len(sep) if current else 0)
        if current and current_len + added_len > max_chars:
            chunk_str = sep.join(current).strip()
            chunks.append(chunk_str)
            # Carry over last unit if it fits within overlap budget
            if overlap > 0 and len(current[-1]) <= overlap * 2:
                current = [current[-1], unit]
                current_len = len(current[0]) + len(sep) + len(unit)
            else:
                current = [unit]
                current_len = len(unit)
        else:
            current.append(unit)
            current_len += added_len

    if current:
        chunks.append(sep.join(current).strip())
    return chunks


def chunk_hybrid_section_aware(
    text: str,
    doc_type: str,
    max_chars: int = 800,
    overlap: int = 100,
) -> list[TextChunk]:
    """Section-aware + recursive chunker that preserves Resume/JD semantic boundaries."""
    prefix = "R" if doc_type == "resume" else "JD"
    lines = text.split("\n")

    sections: list[tuple[str, str]] = []
    current_section = "Summary"
    buffer: list[str] = []

    for line in lines:
        detected = detect_section_heading(line)
        if detected:
            existing_body = "\n".join(buffer).strip()
            # Merge short document header/contact preamble into the opening Summary section
            if (
                existing_body
                and not sections
                and detected == "Summary"
                and len(existing_body) < 240
            ):
                buffer.append(line.strip())
                current_section = detected
                continue
            if existing_body:
                sections.append((current_section, existing_body))
            current_section = detected
            buffer = [line.strip()]
        else:
            buffer.append(line)

    if buffer and "\n".join(buffer).strip():
        sections.append((current_section, "\n".join(buffer).strip()))

    if not sections:
        sections = [("General", text.strip())]

    result: list[TextChunk] = []
    search_cursor = 0
    chunk_idx = 1

    for sec_name, sec_body in sections:
        pieces = _split_recursive(sec_body, max_chars=max_chars, overlap=overlap)
        for piece in pieces:
            # Ensure section context is explicitly visible in chunk for dense+BM25 retrieval
            formatted = (
                piece
                if sec_name.lower() in piece.splitlines()[0].lower()
                else f"[{sec_name}] {piece}"
            )
            pos = text.find(piece[:40], search_cursor)
            if pos == -1:
                pos = max(0, text.find(piece[:40]))
            char_start = pos
            char_end = min(len(text), char_start + len(piece))
            search_cursor = max(search_cursor, char_start)

            skills = extract_skills(piece)
            keywords = extract_lexical_keywords(piece)
            result.append(
                TextChunk(
                    chunk_code=f"{prefix}-{chunk_idx:02d}",
                    chunk_index=chunk_idx - 1,
                    section=sec_name,
                    chunking_strategy="hybrid_section_aware",
                    content=formatted,
                    token_count=estimate_tokens(formatted),
                    char_start=char_start,
                    char_end=char_end,
                    lexical_keywords=keywords,
                    metadata={
                        "section": sec_name,
                        "skills": skills,
                        "doc_type": doc_type,
                        "strategy": "hybrid_section_aware",
                    },
                )
            )
            chunk_idx += 1

    return result


def chunk_fixed_500(
    text: str,
    doc_type: str,
    window_size: int = 500,
    overlap: int = 50,
) -> list[TextChunk]:
    """Naive fixed 500-character baseline chunker (for benchmark comparison)."""
    prefix = "RF" if doc_type == "resume" else "JDF"
    clean = text.strip()
    if not clean:
        return []

    step = max(100, window_size - overlap)
    result: list[TextChunk] = []
    chunk_idx = 1
    for start in range(0, len(clean), step):
        end = min(len(clean), start + window_size)
        piece = clean[start:end].strip()
        if not piece:
            continue
        skills = extract_skills(piece)
        keywords = extract_lexical_keywords(piece)
        result.append(
            TextChunk(
                chunk_code=f"{prefix}-{chunk_idx:02d}",
                chunk_index=chunk_idx - 1,
                section="Unsegmented",
                chunking_strategy="fixed_500",
                content=piece,
                token_count=estimate_tokens(piece),
                char_start=start,
                char_end=end,
                lexical_keywords=keywords,
                metadata={
                    "section": "Unsegmented",
                    "skills": skills,
                    "doc_type": doc_type,
                    "strategy": "fixed_500",
                },
            )
        )
        chunk_idx += 1
        if end >= len(clean):
            break

    return result


def chunk_document(
    text: str,
    doc_type: str,
    strategy: Literal["hybrid_section_aware", "fixed_500"] = "hybrid_section_aware",
) -> list[TextChunk]:
    """Dispatch to requested chunking strategy."""
    if strategy == "fixed_500":
        return chunk_fixed_500(text, doc_type=doc_type)
    return chunk_hybrid_section_aware(text, doc_type=doc_type)
