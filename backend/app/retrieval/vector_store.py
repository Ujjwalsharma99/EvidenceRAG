"""Tenant-filtered Qdrant adapter for local and remote persistent indexing."""
from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.models import Chunk
from app.retrieval.bm25_index import tokenize


class VectorStoreError(RuntimeError):
    """Qdrant is unavailable or returned an incomplete owner-scoped index."""


@dataclass(frozen=True)
class StoredChunk:
    chunk: Chunk
    lexical_terms: list[str]


def _point_id(chunk_id: str) -> str:
    """Stable across retries, so re-indexing replaces rather than duplicates."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"evidencerag:chunk:{chunk_id}"))


def _manifest_id(owner_id: str, doc_id: str, model_version: str) -> str:
    value = f"evidencerag:manifest:{owner_id}:{doc_id}:{model_version}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, value))


def _collection_name(base: str, model_version: str, dim: int) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", model_version).strip("_-_")[:20] or "model"
    version_hash = hashlib.sha256(model_version.encode("utf-8")).hexdigest()[:8]
    suffix = f"{slug}_{version_hash}_{dim}d"
    prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", base).strip("_-_") or "evidence"
    return f"{prefix[: 62 - len(suffix)]}_{suffix}"


class VectorStore:
    """Shared Qdrant collection with mandatory owner/model filters.

    The service layer must pass the owner ID from the verified Supabase
    dependency. Every search, scroll, and delete adds that owner filter again.
    Qdrant payloads retain extracted text and lexical tokens so questions never
    need to fetch or parse the source PDF.
    """

    def __init__(
        self,
        path: Path | None,
        collection: str,
        dim: int,
        *,
        url: str = "",
        api_key: str = "",
        timeout: float = 10.0,
        model_version: str = "hashing-bow-v1",
    ):
        self.dim = dim
        self.model_version = model_version
        self.collection = _collection_name(collection, model_version, dim)
        self.server_mode = bool(url)
        if url:
            self.client = QdrantClient(url=url, api_key=api_key or None, timeout=timeout)
        elif path:
            path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path))
        else:
            self.client = QdrantClient(location=":memory:")
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        try:
            if self.client.collection_exists(self.collection):
                info = self.client.get_collection(self.collection)
                size = info.config.params.vectors.size  # type: ignore[union-attr]
                if size != self.dim:
                    raise VectorStoreError(
                        f"Qdrant collection dimension {size} does not match configured dimension {self.dim}"
                    )
            else:
                self.client.create_collection(
                    self.collection,
                    vectors_config=qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE),
                )
            if self.server_mode:
                for field in ("owner_id", "doc_id", "kind", "embedding_model_version"):
                    self.client.create_payload_index(
                        self.collection, field, qm.PayloadSchemaType.KEYWORD, wait=True
                    )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError("Qdrant collection is unavailable") from exc

    def _filter(
        self,
        owner_id: str,
        doc_ids: list[str] | None = None,
        *,
        kind: str | None = "chunk",
    ) -> qm.Filter:
        must = [
            qm.FieldCondition(key="owner_id", match=qm.MatchValue(value=owner_id)),
            qm.FieldCondition(
                key="embedding_model_version", match=qm.MatchValue(value=self.model_version)
            ),
        ]
        if kind:
            must.append(qm.FieldCondition(key="kind", match=qm.MatchValue(value=kind)))
        if doc_ids is not None:
            if not doc_ids:
                # Explicit empty selection must never turn into a tenant-wide search.
                must.append(qm.HasIdCondition(has_id=[]))
            else:
                must.append(qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=doc_ids)))
        return qm.Filter(must=must)

    def upsert_document(
        self, chunks: list[Chunk], vectors: list[list[float]], *, owner_id: str
    ) -> None:
        if not chunks or len(chunks) != len(vectors):
            raise VectorStoreError("Qdrant received an incomplete document batch")
        doc_ids = {chunk.doc_id for chunk in chunks}
        if len(doc_ids) != 1 or any(chunk.owner_id != owner_id for chunk in chunks):
            raise VectorStoreError("Qdrant indexing owner scope did not match the verified user")
        doc_id = next(iter(doc_ids))
        if any(len(vector) != self.dim for vector in vectors):
            raise VectorStoreError("Embedding dimension does not match the selected Qdrant collection")
        # Clear an earlier partial/retry attempt before writing the deterministic point IDs.
        self.delete_doc(doc_id, owner_id=owner_id)
        points = []
        for chunk, vector in zip(chunks, vectors):
            payload = chunk.model_dump()
            payload.update({
                "kind": "chunk",
                "embedding_model_version": self.model_version,
                "embedding_dim": self.dim,
                "lexical_terms": tokenize(chunk.text),
            })
            points.append(qm.PointStruct(id=_point_id(chunk.chunk_id), vector=vector, payload=payload))
        try:
            for i in range(0, len(points), 256):
                self.client.upsert(self.collection, points=points[i : i + 256], wait=True)
            manifest = qm.PointStruct(
                id=_manifest_id(owner_id, doc_id, self.model_version),
                # Reuse a valid vector; the kind filter keeps manifests out of search.
                vector=vectors[0],
                payload={
                    "kind": "manifest",
                    "owner_id": owner_id,
                    "doc_id": doc_id,
                    "chunk_count": len(chunks),
                    "embedding_model_version": self.model_version,
                    "embedding_dim": self.dim,
                },
            )
            self.client.upsert(self.collection, points=[manifest], wait=True)
            if not self.document_index_complete(owner_id, doc_id, expected_count=len(chunks)):
                raise VectorStoreError("Qdrant did not confirm a complete document index")
        except VectorStoreError:
            try:
                self.delete_doc(doc_id, owner_id=owner_id)
            except VectorStoreError:
                pass
            raise
        except Exception as exc:
            try:
                self.delete_doc(doc_id, owner_id=owner_id)
            except VectorStoreError:
                pass
            raise VectorStoreError("Qdrant document indexing failed") from exc

    def search(
        self,
        vector: list[float],
        top_k: int,
        owner_id: str,
        doc_ids: list[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        if len(vector) != self.dim:
            raise VectorStoreError("Query embedding dimension does not match the Qdrant collection")
        try:
            res = self.client.query_points(
                self.collection,
                query=vector,
                limit=top_k,
                query_filter=self._filter(owner_id, doc_ids),
                with_payload=True,
            )
            out = []
            for point in res.points:
                if not point.payload:
                    continue
                payload = point.payload
                if (payload.get("owner_id") != owner_id
                        or payload.get("embedding_model_version") != self.model_version
                        or payload.get("kind") != "chunk"):
                    continue
                out.append((Chunk(**{key: payload[key] for key in Chunk.model_fields if key in payload}), float(point.score)))
            return out
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError("Qdrant vector search failed") from exc

    def _scroll(
        self, query_filter: qm.Filter, *, limit: int = 256, with_vectors: bool = False
    ) -> list[Any]:
        points: list[Any] = []
        offset = None
        while True:
            batch, offset = self.client.scroll(
                self.collection,
                scroll_filter=query_filter,
                limit=limit,
                offset=offset,
                with_payload=True,
                with_vectors=with_vectors,
            )
            points.extend(batch)
            if offset is None:
                return points

    def load_chunks(self, owner_id: str, doc_ids: list[str]) -> list[StoredChunk]:
        if not doc_ids:
            return []
        try:
            points = self._scroll(self._filter(owner_id, doc_ids))
            out = []
            for point in points:
                payload = point.payload or {}
                if (payload.get("owner_id") != owner_id
                        or payload.get("embedding_model_version") != self.model_version
                        or payload.get("kind") != "chunk"
                        or payload.get("doc_id") not in doc_ids):
                    continue
                chunk = Chunk(**{key: payload[key] for key in Chunk.model_fields if key in payload})
                terms = payload.get("lexical_terms")
                out.append(StoredChunk(chunk, terms if isinstance(terms, list) else tokenize(chunk.text)))
            return out
        except Exception as exc:
            if isinstance(exc, VectorStoreError):
                raise
            raise VectorStoreError("Qdrant chunk payload retrieval failed") from exc

    def document_index_complete(
        self, owner_id: str, doc_id: str, *, expected_count: int | None = None
    ) -> bool:
        try:
            manifest_filter = self._filter(owner_id, [doc_id], kind="manifest")
            manifests = self._scroll(manifest_filter, limit=2)
            if len(manifests) != 1:
                return False
            payload = manifests[0].payload or {}
            count = payload.get("chunk_count")
            if (payload.get("owner_id") != owner_id or payload.get("doc_id") != doc_id
                    or payload.get("embedding_model_version") != self.model_version
                    or payload.get("embedding_dim") != self.dim or not isinstance(count, int) or count < 1
                    or (expected_count is not None and count != expected_count)):
                return False
            chunks = self._scroll(self._filter(owner_id, [doc_id]), limit=min(count + 1, 256))
            return len(chunks) == count and all(
                (point.payload or {}).get("kind") == "chunk"
                and (point.payload or {}).get("owner_id") == owner_id
                and (point.payload or {}).get("doc_id") == doc_id
                and (point.payload or {}).get("embedding_model_version") == self.model_version
                for point in chunks
            )
        except Exception as exc:
            if isinstance(exc, VectorStoreError):
                raise
            raise VectorStoreError("Qdrant index verification failed") from exc

    def delete_doc(self, doc_id: str, owner_id: str = "local") -> None:
        query_filter = self._filter(owner_id, [doc_id], kind=None)
        try:
            self.client.delete(
                self.collection,
                points_selector=qm.FilterSelector(filter=query_filter),
                wait=True,
            )
            remaining = self._scroll(query_filter, limit=1)
            if remaining:
                raise VectorStoreError("Qdrant still contains points for the document")
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError("Qdrant document deletion failed") from exc

    def close(self) -> None:
        self.client.close()
