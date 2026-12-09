"""Cross-encoder reranker, with a lexical-overlap fallback if the model can't load."""
import logging
import math
from typing import Protocol

from app.config import Settings
from app.retrieval.bm25_index import tokenize

log = logging.getLogger(__name__)


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder  # heavy import, kept lazy

        self.model = CrossEncoder(model_name, max_length=512)
        self.name = model_name

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        raw = self.model.predict([(query, p) for p in passages])
        return [1 / (1 + math.exp(-float(s))) for s in raw]  # logits -> 0..1


class LexicalReranker:
    """Fallback: query-term coverage plus a small bonus for phrase proximity."""

    name = "lexical-overlap"

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(tokenize(query))
        out = []
        for p in passages:
            toks = tokenize(p)
            if not q or not toks:
                out.append(0.0)
                continue
            coverage = len(q & set(toks)) / len(q)
            bigrams_q = set(zip(tokenize(query), tokenize(query)[1:]))
            bigrams_p = set(zip(toks, toks[1:]))
            phrase = len(bigrams_q & bigrams_p) / max(len(bigrams_q), 1)
            out.append(0.8 * coverage + 0.2 * phrase)
        return out


def build_reranker(settings: Settings) -> Reranker | None:
    if not settings.use_reranker:
        return None
    if settings.offline:
        return LexicalReranker()
    try:
        return CrossEncoderReranker(settings.reranker_model)
    except Exception as e:  # missing package or model download failed
        log.warning("Cross-encoder unavailable (%s); using lexical reranker.", e)
        return LexicalReranker()
