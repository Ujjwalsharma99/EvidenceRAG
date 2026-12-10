"""Qdrant vector store (embedded local mode: no server or Docker needed)."""
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.models import Chunk


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class VectorStore:
    def __init__(self, path: Path | None, collection: str, dim: int):
        # path=None -> in-memory (used in tests)
        self.client = QdrantClient(path=str(path)) if path else QdrantClient(location=":memory:")
        self.server_mode = False
        self.collection = collection
        self.dim = dim
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            info = self.client.get_collection(self.collection)
            size = info.config.params.vectors.size  # type: ignore[union-attr]
            if size != self.dim:
                raise RuntimeError(
                    f"Qdrant collection has dim {size}, but embedder uses {self.dim}. "
                    "Delete backend/data and re-ingest."
                )
            return
        self.client.create_collection(
            self.collection,
            vectors_config=qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE),
        )
        if self.server_mode:  # payload indexes only matter on a Qdrant server
            self.client.create_payload_index(self.collection, "doc_id", qm.PayloadSchemaType.KEYWORD)
            self.client.create_payload_index(self.collection, "owner_id", qm.PayloadSchemaType.KEYWORD)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        points = [
            qm.PointStruct(id=_point_id(c.chunk_id), vector=v, payload=c.model_dump())
            for c, v in zip(chunks, vectors)
        ]
        for i in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[i : i + 256])

    def search(
        self, vector: list[float], top_k: int, owner_id: str = "local", doc_ids: list[str] | None = None
    ) -> list[tuple[Chunk, float]]:
        must = [qm.FieldCondition(key="owner_id", match=qm.MatchValue(value=owner_id))]
        if doc_ids:
            must.append(qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=doc_ids)))
        res = self.client.query_points(
            self.collection, query=vector, limit=top_k, query_filter=qm.Filter(must=must), with_payload=True
        )
        return [
            (chunk, float(p.score))
            for p in res.points
            if p.payload and (chunk := Chunk(**p.payload)).owner_id == owner_id
        ]

    def delete_doc(self, doc_id: str, owner_id: str = "local") -> None:
        self.client.delete(
            self.collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(must=[
                    qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id)),
                    qm.FieldCondition(key="owner_id", match=qm.MatchValue(value=owner_id)),
                ])
            ),
        )

    def close(self) -> None:
        self.client.close()
