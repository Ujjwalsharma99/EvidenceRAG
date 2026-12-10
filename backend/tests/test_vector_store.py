"""Persistent Qdrant payload, restart, and tenant-filter regression tests."""
from pathlib import Path

import pytest

from app.models import Chunk
from app.retrieval.vector_store import VectorStore, VectorStoreError, _point_id

USER_A = "123e4567-e89b-12d3-a456-426614174000"
USER_B = "223e4567-e89b-12d3-a456-426614174001"
DOC_A = "323e4567-e89b-12d3-a456-426614174002"
DOC_B = "423e4567-e89b-12d3-a456-426614174003"
DIM = 32


def _chunk(owner: str, doc: str, index: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{owner}:{doc}:{index}", doc_id=doc, owner_id=owner,
        doc_name=f"{doc}.pdf", page=index + 1, chunk_index=index, text=text,
    )


def _vector_store(path: Path, version: str = "hashing-bow-test-v1") -> VectorStore:
    return VectorStore(path, "test_chunks", DIM, model_version=version)


def test_deterministic_upsert_is_idempotent_and_replaces_chunk_payload(tmp_path):
    store = _vector_store(tmp_path / "qdrant")
    try:
        first = _chunk(USER_A, DOC_A, 0, "Cool roofs reduced rooftop temperatures.")
        store.upsert_document([first], [[1.0] + [0.0] * (DIM - 1)], owner_id=USER_A)
        updated = first.model_copy(update={"text": "Cool roofs reduced rooftop temperatures by eleven degrees."})
        store.upsert_document([updated], [[0.0, 1.0] + [0.0] * (DIM - 2)], owner_id=USER_A)

        loaded = store.load_chunks(USER_A, [DOC_A])
        assert len(loaded) == 1
        assert loaded[0].chunk.text == updated.text
        assert "rooftop" in loaded[0].lexical_terms
        assert store.document_index_complete(USER_A, DOC_A, expected_count=1)
        points = store._scroll(store._filter(USER_A, [DOC_A], kind="chunk"))
        assert [point.id for point in points] == [_point_id(first.chunk_id)]
    finally:
        store.close()


def test_search_scroll_update_and_delete_are_owner_scoped(tmp_path):
    store = _vector_store(tmp_path / "qdrant")
    try:
        chunk_a = _chunk(USER_A, DOC_A, 0, "Solar batteries store renewable energy.")
        chunk_b = _chunk(USER_B, DOC_B, 0, "Blue whales migrate across the ocean.")
        vector = [1.0] + [0.0] * (DIM - 1)
        store.upsert_document([chunk_a], [vector], owner_id=USER_A)
        store.upsert_document([chunk_b], [vector], owner_id=USER_B)

        assert {c.owner_id for c, _ in store.search(vector, 10, owner_id=USER_A)} == {USER_A}
        assert store.load_chunks(USER_A, [DOC_B]) == []
        # A forged foreign document ID cannot make User A delete User B's points.
        store.delete_doc(DOC_B, owner_id=USER_A)
        assert store.document_index_complete(USER_B, DOC_B)
        assert not store.document_index_complete(USER_A, DOC_B)

        edited = chunk_b.model_copy(update={"text": "Blue whales migrate seasonally."})
        store.upsert_document([edited], [vector], owner_id=USER_B)
        assert len(store.load_chunks(USER_B, [DOC_B])) == 1
        assert store.load_chunks(USER_B, [DOC_B])[0].chunk.text == edited.text
        store.delete_doc(DOC_B, owner_id=USER_B)
        assert not store.document_index_complete(USER_B, DOC_B)
        assert store.document_index_complete(USER_A, DOC_A)
    finally:
        store.close()


def test_restart_rehydrates_chunk_text_lexical_tokens_and_manifest(tmp_path):
    path = tmp_path / "qdrant"
    store = _vector_store(path)
    chunk = _chunk(USER_A, DOC_A, 0, "Hydrometallurgy recovered 93 percent of lithium.")
    store.upsert_document([chunk], [[1.0] + [0.0] * (DIM - 1)], owner_id=USER_A)
    store.close()

    reopened = _vector_store(path)
    try:
        loaded = reopened.load_chunks(USER_A, [DOC_A])
        assert reopened.document_index_complete(USER_A, DOC_A)
        assert len(loaded) == 1
        assert loaded[0].chunk.text == chunk.text
        assert loaded[0].chunk.page == 1
        assert loaded[0].lexical_terms
    finally:
        reopened.close()


def test_missing_chunk_is_detected_against_manifest(tmp_path):
    store = _vector_store(tmp_path / "qdrant")
    try:
        chunks = [_chunk(USER_A, DOC_A, i, f"Synthetic page {i + 1} text.") for i in range(2)]
        store.upsert_document(chunks, [[1.0] + [0.0] * (DIM - 1)] * 2, owner_id=USER_A)
        assert store.document_index_complete(USER_A, DOC_A)
        store.client.delete(
            store.collection,
            points_selector=[_point_id(chunks[0].chunk_id)],
            wait=True,
        )
        assert not store.document_index_complete(USER_A, DOC_A)
    finally:
        store.close()


def test_model_versions_use_separate_collections_and_payloads(tmp_path):
    one = _vector_store(tmp_path / "qdrant", "hashing-bow-test-v1")
    first_collection = one.collection
    try:
        chunk = _chunk(USER_A, DOC_A, 0, "Vector model version stays isolated.")
        one.upsert_document([chunk], [[1.0] + [0.0] * (DIM - 1)], owner_id=USER_A)
    finally:
        one.close()
    two = _vector_store(tmp_path / "qdrant", "gemini-test-v1")
    try:
        assert first_collection != two.collection
        assert two.load_chunks(USER_A, [DOC_A]) == []
        assert not two.document_index_complete(USER_A, DOC_A)
    finally:
        two.close()


def test_unavailable_qdrant_is_reported_as_index_error(tmp_path, monkeypatch):
    import app.retrieval.vector_store as module

    class BrokenClient:
        def __init__(self, **_kwargs):
            pass

        def collection_exists(self, _name):
            raise OSError("offline test failure")

    monkeypatch.setattr(module, "QdrantClient", BrokenClient)
    with pytest.raises(VectorStoreError, match="collection is unavailable"):
        VectorStore(None, "test_chunks", DIM, url="https://qdrant.example", api_key="test-key")


def test_remote_qdrant_uses_backend_url_and_key_without_frontend_configuration(monkeypatch):
    import app.retrieval.vector_store as module

    constructed = {}

    class RecordingClient:
        def __init__(self, **kwargs):
            constructed.update(kwargs)

        def collection_exists(self, _name):
            return False

        def create_collection(self, *_args, **_kwargs):
            pass

        def create_payload_index(self, *_args, **_kwargs):
            pass

        def close(self):
            pass

    monkeypatch.setattr(module, "QdrantClient", RecordingClient)
    store = VectorStore(
        None, "production_chunks", DIM,
        url="https://qdrant.example", api_key="test-only-placeholder", timeout=12.0,
        model_version="gemini-test-v2",
    )
    try:
        assert constructed == {
            "url": "https://qdrant.example",
            "api_key": "test-only-placeholder",
            "timeout": 12.0,
        }
    finally:
        store.close()
