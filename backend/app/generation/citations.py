"""Citation validation and a lightweight faithfulness score.

For each answer sentence we check:
  * every [n] marker points to a retrieved source (else -> invalid marker);
  * the sentence's content words are actually present in the cited source (support score).
Faithfulness = share of factual sentences that are cited AND supported.
"""
import re

from app.generation.llm import NO_ANSWER
from app.ingest.chunker import split_sentences
from app.models import Citation, RetrievedChunk
from app.retrieval.bm25_index import tokenize

MARKER = re.compile(r"\[(\d+)\]")
SUPPORT_THRESHOLD = 0.5


def support_score(claim: str, source: str) -> float:
    """Share of the claim's content words that appear in the source text."""
    claim_toks = set(tokenize(MARKER.sub("", claim)))
    if not claim_toks:
        return 1.0
    src = set(tokenize(source))
    return len(claim_toks & src) / len(claim_toks)


def _snippet(text: str, claim: str, width: int = 220) -> str:
    """Return the source sentence that best matches the claim."""
    best, best_s = text[:width], -1.0
    for s in split_sentences(text):
        sc = support_score(claim, s)
        if sc > best_s:
            best, best_s = s, sc
    return best if len(best) <= width else best[: width - 1] + "…"


def validate_citations(answer: str, sources: list[RetrievedChunk], owner_id: str = "local") -> dict:
    if any(source.owner_id != owner_id for source in sources):
        raise ValueError("Citation sources contain a document outside the verified owner scope")
    if answer.strip() == NO_ANSWER:
        return {"citations": [], "invalid_markers": [], "uncited_sentences": 0, "faithfulness": 1.0}

    citations: dict[int, Citation] = {}
    invalid: set[int] = set()
    factual, faithful, uncited = 0, 0, 0

    for sent in split_sentences(answer):
        if len(tokenize(MARKER.sub("", sent))) < 3:  # skip fragments / headings
            continue
        factual += 1
        markers = [int(m) for m in MARKER.findall(sent)]
        valid = [m for m in markers if 1 <= m <= len(sources)]
        invalid.update(m for m in markers if m not in valid)
        if not valid:
            uncited += 1
            continue
        # a sentence is supported if the union of its cited sources covers it
        joined = " ".join(sources[m - 1].text for m in valid)
        if support_score(sent, joined) >= SUPPORT_THRESHOLD:
            faithful += 1
        for m in valid:
            src = sources[m - 1]
            sc = round(support_score(sent, src.text), 3)
            prev = citations.get(m)
            if prev is None or sc > prev.support_score:
                citations[m] = Citation(
                    marker=m,
                    chunk_id=src.chunk_id,
                    doc_name=src.doc_name,
                    page=src.page,
                    snippet=_snippet(src.text, sent),
                    support_score=sc,
                    supported=sc >= SUPPORT_THRESHOLD,
                )

    return {
        "citations": [citations[k] for k in sorted(citations)],
        "invalid_markers": sorted(invalid),
        "uncited_sentences": uncited,
        "faithfulness": round(faithful / factual, 3) if factual else 1.0,
    }
