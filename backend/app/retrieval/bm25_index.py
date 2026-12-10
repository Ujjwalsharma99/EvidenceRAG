"""BM25 keyword index over all chunks (rebuilt in memory when the corpus changes)."""
import re

from rank_bm25 import BM25Okapi

from app.models import Chunk

_STOP = set(
    "a an the and or of to in on for with by is are was were be been being this that "
    "these those it its as at from which who whom what when where why how do does did "
    "not no can could should would may might will shall than then there their they them "
    "we our you your i he she his her".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and len(t) > 1]


class BM25Index:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._terms: dict[str, list[str]] = {}
        self._bm25: BM25Okapi | None = None

    def build(self, chunks: list[Chunk], lexical_terms: dict[str, list[str]] | None = None) -> None:
        self._chunks = list(chunks)
        supplied = lexical_terms or {}
        self._terms = {c.chunk_id: list(supplied.get(c.chunk_id) or tokenize(c.text)) for c in self._chunks}
        corpus = [self._terms[c.chunk_id] for c in self._chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(
        self, query: str, top_k: int, owner_id: str = "local", doc_ids: list[str] | None = None
    ) -> list[tuple[Chunk, float]]:
        # Build query scores from this owner's corpus only. Filtering a global
        # BM25 score list after ranking would still leak cross-tenant IDF stats.
        allowed = [
            c for c in self._chunks
            if c.owner_id == owner_id and (not doc_ids or c.doc_id in doc_ids)
        ]
        if not allowed:
            return []
        q = tokenize(query)
        if not q:
            return []
        tenant_bm25 = BM25Okapi([self._terms[c.chunk_id] for c in allowed])
        scores = tenant_bm25.get_scores(q)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in ranked:
            c = allowed[i]
            # With a one-user/small corpus BM25's IDF can be negative even for
            # a matching term. Keep lexical matches, but exclude zero-overlap
            # candidates instead of treating every negative score as a miss.
            if not set(q).intersection(self._terms[c.chunk_id]):
                continue
            out.append((c, float(scores[i])))
            if len(out) >= top_k:
                break
        return out
