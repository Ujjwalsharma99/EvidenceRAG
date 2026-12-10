"""Offline tests: no API key or network needed."""
from pathlib import Path

import pytest

from app.config import Settings
from app.generation.citations import support_score, validate_citations
from app.ingest.chunker import chunk_page, split_sentences
from app.models import Chunk, RetrievedChunk
from app.pipeline import RAGPipeline
from app.retrieval.hybrid import reciprocal_rank_fusion
from eval.metrics import recall_at_k, reciprocal_rank

SAMPLES = Path(__file__).resolve().parent.parent / "eval" / "data" / "sample_docs"


def _chunk(i: str, text: str = "x", page: int = 1) -> Chunk:
    return Chunk(chunk_id=i, doc_id="d", doc_name="d.pdf", page=page, chunk_index=0, text=text)


def test_split_sentences():
    assert split_sentences("One fact here. Two facts there! Three?") == ["One fact here.", "Two facts there!", "Three?"]


def test_chunk_size_and_overlap():
    text = " ".join(f"Sentence number {i} has some words." for i in range(60))
    chunks = chunk_page(text, size=200, overlap=60)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    # overlap: last sentence of a chunk starts the next one
    assert chunks[0].split(". ")[-1].rstrip(".") in chunks[1]


def test_rrf_prefers_items_ranked_high_in_both():
    a, b, c = _chunk("a"), _chunk("b"), _chunk("c")
    fused = reciprocal_rank_fusion([[a, b, c], [b, c, a]], k=60)
    assert fused[0][0].chunk_id == "b"


def test_metrics():
    rel = {("d.pdf", 2)}
    ranked = [("d.pdf", 1), ("d.pdf", 2)]
    assert recall_at_k(ranked, rel, 1) == 0.0
    assert recall_at_k(ranked, rel, 2) == 1.0
    assert reciprocal_rank(ranked, rel) == 0.5


def test_citation_validation_flags_invalid_and_unsupported():
    src = [RetrievedChunk(**_chunk("a", "Cool roofs reduced rooftop temperatures by 11 degrees.").model_dump())]
    good = validate_citations("Cool roofs reduced rooftop temperatures by 11 degrees [1].", src)
    assert good["faithfulness"] == 1.0 and good["citations"][0].supported
    bad = validate_citations("Bananas grow quickly on volcanic islands [1]. Something else entirely here [4].", src)
    assert bad["invalid_markers"] == [4]
    assert bad["faithfulness"] == 0.0
    assert support_score("bananas volcanic islands", src[0].text) == 0.0


@pytest.fixture
def pipe(tmp_path):
    p = RAGPipeline(Settings(offline=True, data_dir=tmp_path))
    for pdf in sorted(SAMPLES.glob("*.pdf")):
        p.ingest_pdf(pdf.read_bytes(), pdf.name)
    yield p
    p.close()


def test_end_to_end_answer_is_cited(pipe):
    assert len(pipe.documents()) == 3
    res = pipe.ask("What share of lithium did hydrometallurgy recover?")
    assert res.sources[0].doc_name == "battery_recycling_review.pdf"
    assert "93" in res.answer and res.citations
    assert res.invalid_markers == []


def test_doc_filter_and_delete(pipe):
    doc = next(d for d in pipe.documents() if d.doc_name == "sleep_memory_trial.pdf")
    res = pipe.retriever.retrieve("lithium recovery", doc_ids=[doc.doc_id])
    assert all(c.doc_id == doc.doc_id for c in res)
    assert pipe.delete_document(doc.doc_id)
    assert len(pipe.documents()) == 2


def test_all_retrieval_and_answer_stages_require_the_requested_owner(tmp_path):
    from app.generation.llm import build_context

    owner_a = "123e4567-e89b-12d3-a456-426614174000"
    owner_b = "223e4567-e89b-12d3-a456-426614174001"

    class RecordingReranker:
        name = "test-recorder"

        def __init__(self):
            self.passages = []

        def score(self, query, passages):
            self.passages.extend(passages)
            return [1.0] * len(passages)

    reranker = RecordingReranker()
    p = RAGPipeline(Settings(offline=True, data_dir=tmp_path), reranker=reranker, persist=False)
    try:
        p.ingest_pages([(1, "Solar batteries store renewable energy for night-time power.")], "doc-a", "solar.pdf", owner_a)
        p.ingest_pages([(1, "Blue whales migrate across the southern ocean every winter.")], "doc-b", "whales.pdf", owner_b)

        for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
            results = p.retriever.retrieve(
                "solar batteries renewable energy", mode=mode, owner_id=owner_a, top_k=10
            )
            assert results and {chunk.owner_id for chunk in results} == {owner_a}
            assert {chunk.doc_name for chunk in results} == {"solar.pdf"}

        assert all("whales" not in passage for passage in reranker.passages)
        answer = p.ask("What do solar batteries store?", owner_id=owner_a)
        assert answer.sources and {source.owner_id for source in answer.sources} == {owner_a}
        assert answer.citations and {citation.doc_name for citation in answer.citations} == {"solar.pdf"}

        foreign = p.retriever.retrieve("whales migrate", owner_id=owner_b)[0]
        import pytest
        with pytest.raises(ValueError, match="outside the verified owner scope"):
            build_context([foreign], owner_a)
        with pytest.raises(ValueError, match="outside the verified owner scope"):
            validate_citations("Whales migrate across oceans [1].", [foreign], owner_a)
    finally:
        p.close()


def test_persistence(tmp_path):
    s = Settings(offline=True, data_dir=tmp_path)
    p = RAGPipeline(s)
    pdf = next(SAMPLES.glob("*.pdf"))
    p.ingest_pdf(pdf.read_bytes(), pdf.name)
    p.close()
    p2 = RAGPipeline(s)
    assert len(p2.documents()) == 1 and p2.retriever.retrieve("study")
    p2.close()


def test_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app import auth
    from app.auth import AuthenticatedUser
    import app.main as main

    monkeypatch.setattr(main, "get_settings", lambda: Settings(offline=True, data_dir=tmp_path))
    with TestClient(main.app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200 and health.json()["status"] == "ok"
        assert "documents" not in health.json()

        pdf = SAMPLES / "urban_heat_study.pdf"
        protected_calls = [
            client.get("/api/documents"),
            client.post("/api/documents", files=[("files", (pdf.name, pdf.read_bytes(), "application/pdf"))]),
            client.post("/api/ask", json={"question": "anything here?"}),
            client.delete("/api/documents/known-id"),
            client.get("/api/documents/known-id/download"),
        ]
        assert [response.status_code for response in protected_calls] == [401, 401, 401, 401, 401]

        main.app.dependency_overrides[auth.get_current_user] = lambda: AuthenticatedUser(
            id="123e4567-e89b-12d3-a456-426614174000"
        )
        main.app.dependency_overrides[auth.get_settings] = lambda: Settings(
            offline=True, data_dir=tmp_path, enable_tenant_rag=False
        )
        try:
            authenticated_calls = [
                client.get("/api/documents"),
                client.post("/api/documents", files=[("files", (pdf.name, pdf.read_bytes(), "application/pdf"))]),
                client.post("/api/ask", json={"question": "anything here?"}),
                client.delete("/api/documents/known-id"),
                client.get("/api/documents/known-id/download"),
            ]
            assert [response.status_code for response in authenticated_calls] == [503, 503, 503, 503, 503]
        finally:
            main.app.dependency_overrides.clear()
