"""Local end-to-end tests for authenticated, owner-isolated RAG routes.

Supabase Auth/Storage/PostgREST are represented by an in-memory RLS-aware
HTTPX transport. PDFs are the checked-in synthetic evaluation fixtures.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

import httpx
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient

from app.auth import AuthenticatedUser
from app.config import Settings

SAMPLES = Path(__file__).resolve().parents[1] / "eval" / "data" / "sample_docs"
USER_A = "123e4567-e89b-12d3-a456-426614174000"
USER_B = "223e4567-e89b-12d3-a456-426614174001"
TOKENS = {"token-a": USER_A, "token-b": USER_B}


class FakeSupabase:
    def __init__(self):
        self.documents: dict[str, dict] = {}
        self.objects: dict[str, bytes] = {}
        self.fail_next_metadata_delete = False
        self.pdf_download_calls = 0

    @staticmethod
    def _row(owner_id: str, document_id: str, data: dict) -> dict:
        now = datetime.now(timezone.utc).isoformat()
        return {
            **data,
            "id": document_id,
            "owner_id": owner_id,
            "created_at": now,
            "updated_at": now,
        }

    async def handle(self, request: httpx.Request) -> httpx.Response:
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        caller = TOKENS.get(token)
        if not caller:
            return httpx.Response(401, json={"message": "unauthorized"})
        path = request.url.path
        if path == "/rest/v1/documents":
            params = request.url.params
            requested_owner = params.get("owner_id", "").removeprefix("eq.")
            requested_id = params.get("id", "").removeprefix("eq.")
            if request.method == "POST":
                row = json.loads(await request.aread())
                if row.get("owner_id") != caller:
                    return httpx.Response(403, json={"message": "RLS denied"})
                doc_id = str(UUID(row["id"]))
                if row.get("storage_path") != f"{caller}/{doc_id}.pdf":
                    return httpx.Response(400, json={"message": "invalid owner path"})
                saved = self._row(caller, doc_id, row)
                self.documents[doc_id] = saved
                return httpx.Response(201, json=[saved])

            matches = [
                row for row in self.documents.values()
                if row["owner_id"] == caller
                and (not requested_owner or requested_owner == caller)
                and (not requested_id or row["id"] == requested_id)
            ]
            if request.method == "GET":
                return httpx.Response(200, json=matches)
            if request.method == "PATCH":
                update = json.loads(await request.aread())
                for row in matches:
                    row.update(update, updated_at=datetime.now(timezone.utc).isoformat())
                return httpx.Response(200, json=matches)
            if request.method == "DELETE":
                if self.fail_next_metadata_delete:
                    self.fail_next_metadata_delete = False
                    return httpx.Response(500, json={"message": "injected failure"})
                for row in matches:
                    self.documents.pop(row["id"], None)
                return httpx.Response(200, json=matches)

        if path == "/storage/v1/object/list/research-pdfs" and request.method == "POST":
            body = json.loads(await request.aread())
            folder = body.get("prefix", "")
            search = body.get("search", "")
            if folder != caller:
                return httpx.Response(200, json=[])
            return httpx.Response(200, json=[
                {"name": key.removeprefix(f"{folder}/")}
                for key in self.objects
                if key.startswith(f"{folder}/") and search in key.rsplit("/", 1)[-1]
            ])

        prefix = "/storage/v1/object/"
        if path.startswith(prefix):
            route = path[len(prefix):]
            if route == "research-pdfs" and request.method == "DELETE":
                body = json.loads(await request.aread())
                for key in body.get("prefixes", []):
                    if key.split("/", 1)[0] == caller:
                        self.objects.pop(key, None)
                return httpx.Response(200, json={"message": "ok"})

            route = route.removeprefix("authenticated/")
            if not route.startswith("research-pdfs/"):
                return httpx.Response(404)
            key = route.removeprefix("research-pdfs/")
            owner = key.split("/", 1)[0]
            if request.method == "POST":
                if owner != caller:
                    return httpx.Response(400, json={"message": "RLS denied"})
                if key in self.objects:
                    return httpx.Response(409, json={"message": "exists"})
                self.objects[key] = await request.aread()
                return httpx.Response(200, json={"Key": key})
            if request.method == "GET":
                if owner != caller or key not in self.objects:
                    return httpx.Response(404)
                self.pdf_download_calls += 1
                return httpx.Response(200, content=self.objects[key], headers={"content-type": "application/pdf"})
        return httpx.Response(404, json={"message": "not found"})


def _client_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_two_users_upload_retrieve_download_delete_reupload_and_concurrent_requests(tmp_path, monkeypatch):
    import app.main as main
    from app import auth
    from app.storage import SupabaseDocumentStore

    fake = FakeSupabase()
    remote = httpx.AsyncClient(transport=httpx.MockTransport(fake.handle))
    settings = Settings(
        offline=True,
        data_dir=tmp_path,
        supabase_url="https://example-project.supabase.co",
        supabase_publishable_key="sb_publishable_test-placeholder",
        enable_tenant_rag=True,
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "_store", lambda: SupabaseDocumentStore(settings, client=remote))

    def resolve_user(request: Request):
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        user_id = TOKENS.get(token)
        if not user_id:
            raise HTTPException(401, "Unauthenticated")
        return AuthenticatedUser(id=user_id, access_token=token)

    main.app.dependency_overrides[auth.get_current_user] = resolve_user
    main.app.dependency_overrides[auth.get_settings] = lambda: settings
    pdf_a = (SAMPLES / "urban_heat_study.pdf").read_bytes()
    pdf_b = (SAMPLES / "battery_recycling_review.pdf").read_bytes()
    try:
        with TestClient(main.app) as client:
            uploaded_a = client.post(
                "/api/documents", headers=_client_headers("token-a"),
                data={"owner_id": USER_B},
                files=[("files", ("urban_heat_study.pdf", pdf_a, "application/pdf"))],
            )
            uploaded_b = client.post(
                "/api/documents", headers=_client_headers("token-b"),
                files=[("files", ("battery_recycling_review.pdf", pdf_b, "application/pdf"))],
            )
            assert uploaded_a.status_code == uploaded_b.status_code == 200, (uploaded_a.text, uploaded_b.text)
            doc_a, doc_b = uploaded_a.json()[0], uploaded_b.json()[0]
            assert doc_a["status"] == doc_b["status"] == "ready"
            assert fake.documents[doc_a["doc_id"]]["owner_id"] == USER_A
            assert fake.documents[doc_b["doc_id"]]["owner_id"] == USER_B
            assert fake.documents[doc_a["doc_id"]]["storage_path"] == f"{USER_A}/{doc_a['doc_id']}.pdf"

            list_a = client.get("/api/documents", headers=_client_headers("token-a"))
            list_b = client.get("/api/documents", headers=_client_headers("token-b"))
            assert [d["doc_id"] for d in list_a.json()] == [doc_a["doc_id"]]
            assert [d["doc_id"] for d in list_b.json()] == [doc_b["doc_id"]]

            # Corrupt one owner-scoped chunk; a partial index cannot remain ready.
            vectors = main.app.state.vector_store
            from app.retrieval.vector_store import _point_id
            indexed_a = vectors.load_chunks(USER_A, [doc_a["doc_id"]])
            vectors.client.delete(
                vectors.collection,
                points_selector=[_point_id(indexed_a[0].chunk.chunk_id)],
                wait=True,
            )
            missing = client.post(
                "/api/ask", headers=_client_headers("token-a"),
                json={"question": "What did cool roofs reduce?"},
            )
            assert missing.status_code == 409
            assert fake.documents[doc_a["doc_id"]]["processing_status"] == "failed"
            assert client.post(
                f"/api/documents/{doc_a['doc_id']}/reindex", headers=_client_headers("token-b")
            ).status_code == 404
            repaired = client.post(
                f"/api/documents/{doc_a['doc_id']}/reindex", headers=_client_headers("token-a")
            )
            assert repaired.status_code == 200 and repaired.json()["status"] == "ready"
            assert vectors.document_index_complete(USER_A, doc_a["doc_id"], expected_count=repaired.json()["chunks"])
            downloads_before_questions = fake.pdf_download_calls

            result_a = client.post(
                "/api/ask", headers=_client_headers("token-a"),
                json={"question": "What did cool roofs reduce?"},
            )
            result_b = client.post(
                "/api/ask", headers=_client_headers("token-b"),
                json={"question": "What share of lithium did hydrometallurgy recover?"},
            )
            assert result_a.status_code == result_b.status_code == 200
            # Asking reuses the text/vector payload created during upload.
            assert fake.pdf_download_calls == downloads_before_questions
            for response, expected_doc in ((result_a, doc_a), (result_b, doc_b)):
                body = response.json()
                assert body["sources"]
                assert {source["doc_id"] for source in body["sources"]} == {expected_doc["doc_id"]}
                assert {source["owner_id"] for source in body["sources"]} == {TOKENS["token-a"] if expected_doc is doc_a else TOKENS["token-b"]}
                assert body["citations"] and all(citation["page"] > 0 for citation in body["citations"])
                assert {citation["doc_name"] for citation in body["citations"]} == {expected_doc["doc_name"]}
                assert all(citation["supported"] for citation in body["citations"])
                assert body["invalid_markers"] == []

            download_a = client.get(f"/api/documents/{doc_a['doc_id']}/download", headers=_client_headers("token-a"))
            assert download_a.status_code == 200 and download_a.content == pdf_a
            assert client.get(f"/api/documents/{doc_a['doc_id']}/download", headers=_client_headers("token-b")).status_code == 404
            assert client.delete(f"/api/documents/{doc_a['doc_id']}", headers=_client_headers("token-b")).status_code == 404
            assert client.post(
                "/api/ask", headers=_client_headers("token-b"),
                json={"question": "What did cool roofs reduce?", "doc_ids": [doc_a["doc_id"]]},
            ).status_code == 404

            def concurrent_ask(token, question):
                return client.post("/api/ask", headers=_client_headers(token), json={"question": question})

            with ThreadPoolExecutor(max_workers=2) as executor:
                concurrent_a = executor.submit(concurrent_ask, "token-a", "What did cool roofs reduce?")
                concurrent_b = executor.submit(concurrent_ask, "token-b", "What share of lithium did hydrometallurgy recover?")
                concurrent_results = [concurrent_a.result(), concurrent_b.result()]
            for response, token in zip(concurrent_results, ("token-a", "token-b")):
                assert response.status_code == 200
                assert {chunk["owner_id"] for chunk in response.json()["sources"]} == {TOKENS[token]}

            assert client.delete(f"/api/documents/{doc_a['doc_id']}", headers=_client_headers("token-a")).status_code == 200
            assert client.get("/api/documents", headers=_client_headers("token-a")).json() == []
            assert not vectors.document_index_complete(USER_A, doc_a["doc_id"])
            reupload = client.post(
                "/api/documents", headers=_client_headers("token-a"),
                files=[("files", ("urban_heat_study.pdf", pdf_a, "application/pdf"))],
            )
            assert reupload.status_code == 200 and reupload.json()[0]["doc_id"] != doc_a["doc_id"]

            # Inject a PostgREST delete failure: the adapter must restore the
            # source PDF and report failure instead of leaving a broken record.
            fake.fail_next_metadata_delete = True
            partial = client.delete(
                f"/api/documents/{reupload.json()[0]['doc_id']}", headers=_client_headers("token-a")
            )
            assert partial.status_code == 502
            still_listed = client.get("/api/documents", headers=_client_headers("token-a")).json()
            assert len(still_listed) == 1 and still_listed[0]["status"] == "failed"
            assert not vectors.document_index_complete(USER_A, reupload.json()[0]["doc_id"])
            assert client.get(
                f"/api/documents/{reupload.json()[0]['doc_id']}/download", headers=_client_headers("token-a")
            ).content == pdf_a
            retried = client.post(
                f"/api/documents/{reupload.json()[0]['doc_id']}/reindex", headers=_client_headers("token-a")
            )
            assert retried.status_code == 200 and retried.json()["status"] == "ready"
        downloads_before_restart_query = fake.pdf_download_calls
        with TestClient(main.app) as restarted_client:
            recovered = restarted_client.post(
                "/api/ask", headers=_client_headers("token-b"),
                json={"question": "What share of lithium did hydrometallurgy recover?"},
            )
            assert recovered.status_code == 200
            assert recovered.json()["citations"]
            assert fake.pdf_download_calls == downloads_before_restart_query
    finally:
        main.app.dependency_overrides.clear()
        import asyncio
        asyncio.run(remote.aclose())


def test_processing_failure_is_recorded_and_unauthorized_calls_stay_denied(tmp_path, monkeypatch):
    import app.main as main
    from app import auth
    from app.storage import SupabaseDocumentStore

    fake = FakeSupabase()
    remote = httpx.AsyncClient(transport=httpx.MockTransport(fake.handle))
    settings = Settings(
        offline=True, data_dir=tmp_path,
        supabase_url="https://example-project.supabase.co",
        supabase_publishable_key="sb_publishable_test-placeholder",
        enable_tenant_rag=True,
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "_store", lambda: SupabaseDocumentStore(settings, client=remote))

    def resolve_user(request: Request):
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        user_id = TOKENS.get(token)
        if not user_id:
            raise HTTPException(401, "Unauthenticated")
        return AuthenticatedUser(id=user_id, access_token=token)

    main.app.dependency_overrides[auth.get_current_user] = resolve_user
    main.app.dependency_overrides[auth.get_settings] = lambda: settings
    try:
        with TestClient(main.app) as client:
            assert client.get("/api/documents").status_code == 401
            assert client.get("/api/health").status_code == 200
            response = client.post(
                "/api/documents", headers=_client_headers("token-a"),
                files=[("files", ("broken.pdf", b"%PDF-1.4\nnot a valid PDF", "application/pdf"))],
            )
            assert response.status_code == 422
            rows = client.get("/api/documents", headers=_client_headers("token-a")).json()
            assert len(rows) == 1 and rows[0]["status"] == "failed"
            assert len(fake.objects) == 1
    finally:
        main.app.dependency_overrides.clear()
        import asyncio
        asyncio.run(remote.aclose())


def test_qdrant_unavailable_fails_ask_closed_but_keeps_health_available(tmp_path, monkeypatch):
    import app.main as main
    from app import auth
    from app.retrieval.vector_store import VectorStoreError
    from app.storage import SupabaseDocumentStore

    fake = FakeSupabase()
    remote = httpx.AsyncClient(transport=httpx.MockTransport(fake.handle))
    settings = Settings(
        offline=True, data_dir=tmp_path,
        supabase_url="https://example-project.supabase.co",
        supabase_publishable_key="sb_publishable_test-placeholder",
        enable_tenant_rag=True,
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "_store", lambda: SupabaseDocumentStore(settings, client=remote))

    def resolve_user(request: Request):
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        if token not in TOKENS:
            raise HTTPException(401, "Unauthenticated")
        return AuthenticatedUser(id=TOKENS[token], access_token=token)

    main.app.dependency_overrides[auth.get_current_user] = resolve_user
    main.app.dependency_overrides[auth.get_settings] = lambda: settings
    pdf = (SAMPLES / "urban_heat_study.pdf").read_bytes()
    try:
        with TestClient(main.app) as client:
            uploaded = client.post(
                "/api/documents", headers=_client_headers("token-a"),
                files=[("files", ("urban_heat_study.pdf", pdf, "application/pdf"))],
            )
            assert uploaded.status_code == 200

            def unavailable(*_args, **_kwargs):
                raise VectorStoreError("simulated Qdrant outage")

            monkeypatch.setattr(main, "_vector_store", unavailable)
            unavailable_query = client.post(
                "/api/ask", headers=_client_headers("token-a"),
                json={"question": "What did cool roofs reduce?"},
            )
            assert unavailable_query.status_code == 503
            assert client.get("/api/health").status_code == 200
    finally:
        main.app.dependency_overrides.clear()
        import asyncio
        asyncio.run(remote.aclose())
