"""Text chunking: sentence-aware, fixed-size chunks with overlap.

Each chunk stays within one page so every citation can point to an exact page.
"""
import hashlib
import re

from app.models import Chunk

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def split_sentences(text: str) -> list[str]:
    parts = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if para:
            parts.extend(s.strip() for s in _SENT_SPLIT.split(para) if s.strip())
    return parts


def _hard_split(sentence: str, size: int) -> list[str]:
    """Split a single over-long sentence on word boundaries."""
    words, out, cur = sentence.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > size:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        out.append(cur)
    return out


def chunk_page(text: str, size: int, overlap: int) -> list[str]:
    sentences: list[str] = []
    for s in split_sentences(text):
        sentences.extend(_hard_split(s, size) if len(s) > size else [s])

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for s in sentences:
        if cur and cur_len + len(s) + 1 > size:
            chunks.append(" ".join(cur))
            # carry trailing sentences forward as overlap
            carry, carry_len = [], 0
            for prev in reversed(cur):
                if carry_len + len(prev) + 1 > overlap:
                    break
                carry.insert(0, prev)
                carry_len += len(prev) + 1
            cur, cur_len = carry, carry_len
        cur.append(s)
        cur_len += len(s) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def make_doc_id(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()[:16]


def chunk_document(
    pages: list[tuple[int, str]], doc_id: str, doc_name: str, size: int, overlap: int,
    owner_id: str = "local",
) -> list[Chunk]:
    out: list[Chunk] = []
    idx = 0
    for page_no, text in pages:
        for piece in chunk_page(text, size, overlap):
            out.append(
                Chunk(
                    chunk_id=f"{owner_id}:{doc_id}:{idx}",
                    doc_id=doc_id,
                    owner_id=owner_id,
                    doc_name=doc_name,
                    page=page_no,
                    chunk_index=idx,
                    text=piece,
                )
            )
            idx += 1
    return out
