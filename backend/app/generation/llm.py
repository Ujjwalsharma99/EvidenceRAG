"""Answer generation with numbered source citations."""
import re
from typing import Protocol

from app.config import Settings
from app.models import RetrievedChunk

NO_ANSWER = "I could not find enough evidence in the uploaded documents to answer this."

SYSTEM_PROMPT = f"""You are EvidenceRAG, a research assistant that answers ONLY from the provided sources.
Rules:
1. Use only facts stated in the numbered sources. Do not use outside knowledge.
2. After every sentence that states a fact, cite its source(s) as [n], e.g. "... growth [2][4]."
3. Cite only source numbers that appear in the context.
4. If the sources do not contain the answer, reply exactly: "{NO_ANSWER}"
5. Be concise: 2-6 sentences, plain language."""


def build_context(chunks: list[RetrievedChunk], owner_id: str) -> str:
    if any(c.owner_id != owner_id for c in chunks):
        raise ValueError("Answer context contains a document outside the verified owner scope")
    return "\n\n".join(
        f"[{i}] (source: {c.doc_name}, page {c.page})\n{c.text}" for i, c in enumerate(chunks, 1)
    )


class AnswerGenerator(Protocol):
    def generate(self, question: str, chunks: list[RetrievedChunk], owner_id: str) -> str: ...


class GeminiGenerator:
    def __init__(self, settings: Settings):
        from google import genai
        from google.genai import types

        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set. Add it to backend/.env")
        self._types = types
        self.client = genai.Client(api_key=settings.gemini_api_key)
        self.model = settings.gemini_chat_model

    def generate(self, question: str, chunks: list[RetrievedChunk], owner_id: str) -> str:
        if not chunks:
            return NO_ANSWER
        prompt = f"Sources:\n{build_context(chunks, owner_id)}\n\nQuestion: {question}\nAnswer with citations:"
        res = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=self._types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT, temperature=0.1, max_output_tokens=800
            ),
        )
        return (res.text or NO_ANSWER).strip()


class ExtractiveGenerator:
    """Offline fallback: picks the best-matching sentences from the top chunks and cites them."""

    def generate(self, question: str, chunks: list[RetrievedChunk], owner_id: str) -> str:
        if any(c.owner_id != owner_id for c in chunks):
            raise ValueError("Answer context contains a document outside the verified owner scope")
        from app.ingest.chunker import split_sentences
        from app.generation.evidence import answers_question, evidence_terms

        q = evidence_terms(question)
        scored = []
        for i, c in enumerate(chunks[:3], 1):
            for s in split_sentences(c.text):
                overlap = len(q & evidence_terms(s))
                if overlap >= 2 and answers_question(question, s):
                    scored.append((overlap, i, s))
        if not scored:
            return NO_ANSWER
        scored.sort(key=lambda x: -x[0])
        picked = scored[:2]
        return " ".join(f"{re.sub(r'[.!?]+$', '', s)} [{i}]." for _, i, s in picked)


def build_generator(settings: Settings) -> AnswerGenerator:
    return ExtractiveGenerator() if settings.offline else GeminiGenerator(settings)
