"""Shared data models."""
from typing import Optional

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    owner_id: str = "local"
    doc_name: str
    page: int
    chunk_index: int
    text: str


class RetrievedChunk(Chunk):
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None
    fused_score: float = 0.0
    rerank_score: Optional[float] = None


class DocumentInfo(BaseModel):
    doc_id: str
    doc_name: str
    pages: Optional[int] = None
    chunks: Optional[int] = None
    status: str = "ready"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    doc_ids: Optional[list[str]] = None


class Citation(BaseModel):
    marker: int
    chunk_id: str
    doc_name: str
    page: int
    snippet: str
    support_score: float
    supported: bool


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    sources: list[RetrievedChunk]
    invalid_markers: list[int]
    uncited_sentences: int
    faithfulness: float
    latency_ms: int
