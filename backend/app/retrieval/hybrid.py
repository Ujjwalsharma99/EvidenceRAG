"""Hybrid retrieval: BM25 + dense (Qdrant) fused with Reciprocal Rank Fusion, then reranked."""
from app.config import Settings
from app.models import Chunk, RetrievedChunk
from app.retrieval.bm25_index import BM25Index
from app.retrieval.embeddings import Embedder
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import VectorStore


def reciprocal_rank_fusion(
    ranked_lists: list[list[Chunk]], k: int = 60, owner_id: str = "local"
) -> list[tuple[Chunk, float]]:
    """score(d) = sum over lists of 1 / (k + rank(d)), rank starting at 1."""
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for lst in ranked_lists:
        for rank, c in enumerate((c for c in lst if c.owner_id == owner_id), start=1):
            scores[c.chunk_id] = scores.get(c.chunk_id, 0.0) + 1.0 / (k + rank)
            by_id[c.chunk_id] = c
    return sorted(((by_id[i], s) for i, s in scores.items()), key=lambda x: x[1], reverse=True)


class HybridRetriever:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        vectors: VectorStore,
        bm25: BM25Index,
        reranker: Reranker | None,
    ):
        self.s = settings
        self.embedder = embedder
        self.vectors = vectors
        self.bm25 = bm25
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
        mode: str | None = None,  # "bm25" | "dense" | "hybrid" | "hybrid_rerank"
        owner_id: str = "local",
    ) -> list[RetrievedChunk]:
        top_k = top_k or self.s.final_top_k
        if mode is None:
            mode = "hybrid_rerank" if self.reranker is not None else "hybrid"

        bm25_hits = [c for c, _ in self.bm25.search(query, self.s.bm25_top_k, owner_id, doc_ids)] if mode != "dense" else []
        dense_hits: list[Chunk] = []
        if mode != "bm25":
            qv = self.embedder.embed_query(query)
            dense_hits = [c for c, _ in self.vectors.search(qv, self.s.dense_top_k, owner_id, doc_ids)]

        bm25_hits = [c for c in bm25_hits if c.owner_id == owner_id]
        dense_hits = [c for c in dense_hits if c.owner_id == owner_id]

        bm25_rank = {c.chunk_id: r for r, c in enumerate(bm25_hits, 1)}
        dense_rank = {c.chunk_id: r for r, c in enumerate(dense_hits, 1)}

        if mode == "bm25":
            fused = [(c, 1.0 / (self.s.rrf_k + r)) for r, c in enumerate(bm25_hits, 1)]
        elif mode == "dense":
            fused = [(c, 1.0 / (self.s.rrf_k + r)) for r, c in enumerate(dense_hits, 1)]
        else:
            fused = reciprocal_rank_fusion([bm25_hits, dense_hits], self.s.rrf_k, owner_id)

        results = [
            RetrievedChunk(
                **c.model_dump(),
                bm25_rank=bm25_rank.get(c.chunk_id),
                dense_rank=dense_rank.get(c.chunk_id),
                fused_score=round(s, 6),
            )
            for c, s in fused
        ]

        if mode == "hybrid_rerank" and self.reranker and results:
            cands = [c for c in results if c.owner_id == owner_id][: self.s.rerank_top_n]
            scores = self.reranker.score(query, [c.text for c in cands])
            for c, sc in zip(cands, scores):
                c.rerank_score = round(float(sc), 4)
            results = sorted(cands, key=lambda c: c.rerank_score or 0.0, reverse=True)

        return [c for c in results if c.owner_id == owner_id][:top_k]
