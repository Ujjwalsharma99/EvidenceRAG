"""Conservative lexical evidence checks used by offline QA and citations.

These checks reduce obvious false positives; they are heuristics, not a proof
of factual entailment.
"""
from app.retrieval.bm25_index import tokenize

_GENERIC_EVIDENCE_TERMS = {
    "amount", "average", "celsius", "degree", "fahrenheit", "number",
    "percent", "percentage", "ratio", "temperature", "unit", "value",
}


def _normalize(token: str) -> str:
    """Apply a small, deterministic suffix normalizer (not a full stemmer)."""
    if token.isdigit():
        return ""
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ied"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ed"):
        stem = token[:-2]
        return stem + "e" if stem.endswith("c") else stem
    if len(token) > 6 and token.endswith("ing"):
        stem = token[:-3]
        if len(stem) > 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem + "e" if stem.endswith("cl") else stem
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def evidence_terms(text: str) -> set[str]:
    """Meaningful lexical terms; units, bare numbers, and generic quantities don't count."""
    return {
        normalized for token in tokenize(text)
        if (normalized := _normalize(token)) and normalized not in _GENERIC_EVIDENCE_TERMS
    }


def evidence_overlap(claim: str, source: str) -> float:
    """Claim-term coverage with a two-distinct-term minimum."""
    claim_terms = evidence_terms(claim)
    if not claim_terms:
        return 0.0
    shared = claim_terms & evidence_terms(source)
    if len(shared) < min(2, len(claim_terms)):
        return 0.0
    return len(shared) / len(claim_terms)


def answers_question(question: str, claim: str) -> bool:
    """Require at least two specific lexical matches between question and claim."""
    question_terms = evidence_terms(question)
    claim_terms = evidence_terms(claim)
    if len(question_terms) < 2 or not claim_terms:
        return False
    shared = question_terms & claim_terms
    return len(shared) >= 2 and (len(shared) / len(question_terms)) >= 0.4
