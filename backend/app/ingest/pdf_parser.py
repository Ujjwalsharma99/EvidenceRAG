"""PDF parsing: extract clean text page by page."""
import re
from pathlib import Path

from pypdf import PdfReader


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_pdf(path: str | Path) -> list[tuple[int, str]]:
    """Return a list of (page_number, text) with 1-based page numbers.

    Pages with no extractable text (e.g. scanned images) are skipped.
    """
    reader = PdfReader(str(path))
    pages: list[tuple[int, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:  # malformed page: skip rather than fail the whole file
            raw = ""
        text = _clean(raw)
        if text:
            pages.append((i, text))
    return pages
