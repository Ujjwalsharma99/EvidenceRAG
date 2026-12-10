"""Regression coverage for deletion races and owner-scoped recovery."""
import asyncio
import json
from datetime import datetime, timezone

import httpx
import pytest

from app.auth import AuthenticatedUser
from app.config import Settings
from app.storage import DocumentNotFound, DocumentStorageError, SupabaseDocumentStore

USER_A = "123e4567-e89b-12d3-a456-426614174000"
USER_B = "223e4567-e89b-12d3-a456-426614174001"
DOC_A = "323e4567-e89b-12d3-a456-426614174002"
PDF = b"%PDF-1.4\nsynthetic regression file\n%%EOF"
PATH_A = f"{USER_A}/{DOC_A}.pdf"
BASE = "https://example-project.supabase.co"


class DeletionSupabase:
    """RLS-aware mock with the observed CDN stale-read sequence."""

    def __init__(self, *, stale_lists_after_delete=0, metadata_delete_fails=False,
                 delete_error_after_removal=False, object_present=True):
        now = datetime.now(timezone.utc).isoformat()
        self.documents = {
            DOC_A: {
                "id": DOC_A,
                "owner_id": USER_A,
                "filename": "synthetic.pdf",
                "storage_path": PATH_A,
                "processing_status": "ready",
                "created_at": now,
                "updated_at": now,
            }
        }
        self.objects = {PATH_A: PDF} if object_present else {}
        self.stale_gets = 0
        self.stale_lists_after_delete = stale_lists_after_delete
        self.metadata_delete_fails = metadata_delete_fails
        self.delete_error_after_removal = delete_error_after_removal
        self.storage_delete_calls = 0
        self.list_calls = 0
        self.status_history = []

    async def handle(self, request: httpx.Request) -> httpx.Response:
        caller = request.headers.get("authorization", "").removeprefix("Bearer ")
        caller = {"token-a": USER_A, "token-b": USER_B}.get(caller)
        if not caller:
            return httpx.Response(401)

        path = request.url.path
        params = request.url.params
        if path == "/rest/v1/documents":
            requested_id = params.get("id", "").removeprefix("eq.")
            rows = [r for r in self.documents.values() if r["owner_id"] == caller
                    and (not requested_id or r["id"] == requested_id)]
            if request.method == "GET":
                return httpx.Response(200, json=rows)
            if request.method == "PATCH":
                update = json.loads(await request.aread())
                for row in rows:
                    row.update(update)
                    self.status_history.append(row["processing_status"])
                return httpx.Response(200, json=rows)
            if request.method == "DELETE":
                if self.metadata_delete_fails:
                    self.metadata_delete_fails = False
                    return httpx.Response(500, json={"message": "injected metadata failure"})
                for row in rows:
                    self.documents.pop(row["id"], None)
                return httpx.Response(200, json=rows)

        list_route = "/storage/v1/object/list/research-pdfs"
        if path == list_route and request.method == "POST":
            self.list_calls += 1
            body = json.loads(await request.aread())
            prefix = body.get("prefix", "")
            search = body.get("search", "")
            if prefix != caller:
                return httpx.Response(200, json=[])
            if self.stale_lists_after_delete:
                self.stale_lists_after_delete -= 1
                return httpx.Response(200, json=[{"name": f"{DOC_A}.pdf"}])
            return httpx.Response(200, json=[
                {"name": key.removeprefix(f"{prefix}/")}
                for key in self.objects
                if key.startswith(f"{prefix}/") and search in key.rsplit("/", 1)[-1]
            ])

        delete_route = "/storage/v1/object/research-pdfs"
        if path == delete_route and request.method == "DELETE":
            self.storage_delete_calls += 1
            body = json.loads(await request.aread())
            for key in body.get("prefixes", []):
                if key.startswith(f"{caller}/"):
                    self.objects.pop(key, None)
                    self.stale_gets = 1
            if self.delete_error_after_removal:
                self.delete_error_after_removal = False
                return httpx.Response(503, json={"message": "response lost after delete"})
            return httpx.Response(200, json={"message": "ok"})

        authenticated_prefix = "/storage/v1/object/authenticated/research-pdfs/"
        if path.startswith(authenticated_prefix) and request.method == "GET":
            key = path.removeprefix(authenticated_prefix)
            if not key.startswith(f"{caller}/"):
                return httpx.Response(404)
            if key in self.objects:
                return httpx.Response(200, content=self.objects[key])
            if self.stale_gets:
                self.stale_gets -= 1
                return httpx.Response(200, content=PDF)
            # Supabase Storage returned 400 for the later authenticated GET.
            return httpx.Response(400, json={"message": "object not found"})

        upload_prefix = "/storage/v1/object/research-pdfs/"
        if path.startswith(upload_prefix) and request.method == "POST":
            key = path.removeprefix(upload_prefix)
            if not key.startswith(f"{caller}/"):
                return httpx.Response(403)
            self.objects[key] = await request.aread()
            return httpx.Response(200, json={"Key": key})

        return httpx.Response(404)


def _store(fake):
    transport = httpx.MockTransport(fake.handle)
    client = httpx.AsyncClient(transport=transport)
    settings = Settings(
        supabase_url=BASE,
        supabase_publishable_key="sb_publishable_test-placeholder",
        max_upload_mb=1,
    )
    return SupabaseDocumentStore(settings, client=client), client


def test_delete_ignores_authenticated_cdn_stale_read_and_confirms_metadata_absence():
    async def attempt():
        fake = DeletionSupabase()
        store, client = _store(fake)
        try:
            await store.delete_document(AuthenticatedUser(USER_A, "token-a"), DOC_A)
            assert fake.objects == {}
            assert fake.documents == {}
            # The authenticated download endpoint can still serve one cached
            # response, then confirms the source object is gone.
            url = f"{BASE}/storage/v1/object/authenticated/research-pdfs/{PATH_A}"
            headers = {"apikey": "sb_publishable_test-placeholder", "Authorization": "Bearer token-a"}
            assert (await client.get(url, headers=headers)).status_code == 200
            assert (await client.get(url, headers=headers)).status_code == 400
            with pytest.raises(DocumentNotFound):
                await store.delete_document(AuthenticatedUser(USER_A, "token-a"), DOC_A)
        finally:
            await client.aclose()
    asyncio.run(attempt())


def test_delete_retries_bounded_stale_storage_listing_visibility():
    async def attempt():
        fake = DeletionSupabase(stale_lists_after_delete=2)
        store, client = _store(fake)
        try:
            await store.delete_document(AuthenticatedUser(USER_A, "token-a"), DOC_A)
            assert fake.list_calls >= 3
            assert fake.documents == {} and fake.objects == {}
            assert fake.storage_delete_calls == 1
        finally:
            await client.aclose()
    asyncio.run(attempt())


def test_missing_pdf_is_marked_failed_then_metadata_is_removed():
    async def attempt():
        fake = DeletionSupabase(object_present=False)
        store, client = _store(fake)
        try:
            await store.delete_document(AuthenticatedUser(USER_A, "token-a"), DOC_A)
            assert fake.status_history == ["failed"]
            assert fake.documents == {}
        finally:
            await client.aclose()
    asyncio.run(attempt())


def test_confirmed_missing_download_marks_existing_document_failed():
    async def attempt():
        fake = DeletionSupabase(object_present=False)
        store, client = _store(fake)
        try:
            with pytest.raises(DocumentNotFound):
                await store.download_pdf(AuthenticatedUser(USER_A, "token-a"), DOC_A)
            assert fake.documents[DOC_A]["processing_status"] == "failed"
            assert fake.status_history == ["failed"]
        finally:
            await client.aclose()
    asyncio.run(attempt())


def test_delete_recovers_when_storage_deleted_but_response_failed():
    async def attempt():
        fake = DeletionSupabase(delete_error_after_removal=True)
        store, client = _store(fake)
        try:
            await store.delete_document(AuthenticatedUser(USER_A, "token-a"), DOC_A)
            assert fake.objects == {} and fake.documents == {}
        finally:
            await client.aclose()
    asyncio.run(attempt())


def test_metadata_failure_restores_pdf_and_keeps_ready_record_consistent():
    async def attempt():
        fake = DeletionSupabase(metadata_delete_fails=True)
        store, client = _store(fake)
        try:
            with pytest.raises(DocumentStorageError, match="[Mm]etadata deletion failed"):
                await store.delete_document(AuthenticatedUser(USER_A, "token-a"), DOC_A)
            assert fake.documents[DOC_A]["processing_status"] == "ready"
            assert fake.objects[PATH_A] == PDF
        finally:
            await client.aclose()
    asyncio.run(attempt())


def test_cross_user_delete_never_lists_or_mutates_foreign_objects():
    async def attempt():
        fake = DeletionSupabase()
        store, client = _store(fake)
        try:
            with pytest.raises(DocumentNotFound):
                await store.delete_document(AuthenticatedUser(USER_B, "token-b"), DOC_A)
            assert fake.documents[DOC_A]["owner_id"] == USER_A
            assert fake.objects[PATH_A] == PDF
            assert fake.storage_delete_calls == 0 and fake.list_calls == 0
        finally:
            await client.aclose()
    asyncio.run(attempt())
