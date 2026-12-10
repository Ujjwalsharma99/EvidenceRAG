"""Embedding providers: Gemini (default) and a hashing embedder for offline use."""
import hashlib
import math
import re
import time
from typing import Protocol

from app.config import Settings


class Embedder(Protocol):
    dim: int
    model_version: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class GeminiEmbedder:
    """gemini-embedding-001 with task-specific embeddings for docs vs queries."""

    BATCH = 100

    def __init__(self, settings: Settings):
        from google import genai
        from google.genai import types

        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set. Add it to backend/.env")
        self._types = types
        self.client = genai.Client(api_key=settings.gemini_api_key)
        self.model = settings.gemini_embed_model
        self.dim = settings.embed_dim
        self.model_version = self.model

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            batch = texts[i : i + self.BATCH]
            for attempt in range(4):
                try:
                    res = self.client.models.embed_content(
                        model=self.model,
                        contents=batch,
                        config=self._types.EmbedContentConfig(
                            task_type=task, output_dimensionality=self.dim
                        ),
                    )
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)  # back off on rate limits
            # reduced-dimension vectors are not unit length, so normalise them
            out.extend(_normalize(list(e.values)) for e in res.embeddings)
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder. No network; for tests and demos."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.model_version = "hashing-bow-v1"

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        return _normalize(v)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def build_embedder(settings: Settings) -> Embedder:
    if settings.offline:
        return HashingEmbedder()
    return GeminiEmbedder(settings)
