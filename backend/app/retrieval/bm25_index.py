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
        self._bm25: BM25Okapi | None = None

    def build(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        corpus = [tokenize(c.text) for c in self._chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(
        self, query: str, top_k: int, doc_ids: list[str] | None = None
    ) -> list[tuple[Chunk, float]]:
        if not self._bm25:
            return []
        q = tokenize(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in ranked:
            if scores[i] <= 0:
                break
            c = self._chunks[i]
            if doc_ids and c.doc_id not in doc_ids:
                continue
            out.append((c, float(scores[i])))
            if len(out) >= top_k:
                break
        return out
