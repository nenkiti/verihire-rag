"""PDF, TXT, and Markdown text extraction utilities."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}


class UnsupportedFileTypeError(ValueError):
    """Raised when an uploaded document has an unsupported extension."""


def normalize_extracted_text(text: str) -> str:
    """Clean extracted text while preserving paragraph and section structure."""
    if not text:
        return ""
    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse excessive spaces within lines while keeping indentation/newlines
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    # Collapse 3+ blank lines to 2
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_text_from_bytes(filename: str, content_bytes: bytes) -> tuple[str, str]:
    """Return (extracted_text, detected_format) from uploaded raw bytes."""
    ext = Path(filename or "document.txt").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file format '{ext}'. Supported formats: PDF, TXT, Markdown (.md)."
        )

    if ext == ".pdf":
        reader = PdfReader(BytesIO(content_bytes))
        pages: list[str] = []
        for idx, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(page_text)
            elif idx == 0:
                pages.append("")
        raw = "\n\n".join(pages)
        return normalize_extracted_text(raw), "pdf"

    # TXT or Markdown
    try:
        decoded = content_bytes.decode("utf-8")
    except UnicodeDecodeError:
        decoded = content_bytes.decode("latin-1", errors="ignore")

    fmt = "markdown" if ext in {".md", ".markdown"} else "txt"
    return normalize_extracted_text(decoded), fmt
