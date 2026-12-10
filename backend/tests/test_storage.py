"""Owner-scoped Supabase storage tests using HTTPX mock transports."""
import asyncio
from io import BytesIO
from uuid import UUID
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import UploadFile
from starlette.datastructures import Headers

from app.auth import AuthenticatedUser
from app.config import Settings
from app.storage import (
    DocumentStorageError,
    DocumentNotFound,
    InvalidPDFUpload,
    StorageAuthenticationError,
    SupabaseDocumentStore,
    UploadTooLarge,
    safe_pdf_filename,
    validate_pdf_upload,
)

USER_A = "123e4567-e89b-12d3-a456-426614174000"
USER_B = "223e4567-e89b-12d3-a456-426614174001"
DOC_B = "323e4567-e89b-12d3-a456-426614174002"
PDF = b"%PDF-1.4\nfixture bytes\n%%EOF"
SETTINGS = Settings(
    supabase_url="https://example-project.supabase.co",
    supabase_publishable_key="sb_publishable_test-placeholder",
    max_upload_mb=1,
)


def user(user_id: str, token: str = "verified-test-token") -> AuthenticatedUser:
    return AuthenticatedUser(id=user_id, access_token=token)


def upload_file(
    data: bytes = PDF,
    *,
    name: str = "research paper.pdf",
    content_type: str = "application/pdf",
) -> UploadFile:
    return UploadFile(
        file=BytesIO(data),
        size=len(data),
        filename=name,
        headers=Headers({"content-type": content_type}),
    )


def test_filename_is_safe_and_path_components_are_removed():
    assert safe_pdf_filename(r"../../private\trial paper.pdf") == "trial_paper.pdf"
    with pytest.raises(InvalidPDFUpload):
        safe_pdf_filename("no-extension.txt")
    with pytest.raises(InvalidPDFUpload):
        safe_pdf_filename("../../.pdf")


def test_pdf_upload_validates_type_signature_and_limit_before_reading():
    async def verify():
        valid = upload_file()
        assert await validate_pdf_upload(valid, 1024) == "research_paper.pdf"

        with pytest.raises(InvalidPDFUpload, match="Content-Type"):
            await validate_pdf_upload(upload_file(content_type="text/plain"), 1024)
        with pytest.raises(InvalidPDFUpload, match="signature"):
            await validate_pdf_upload(upload_file(b"not a pdf"), 1024)

        too_large = upload_file(b"x" * 2048)
        too_large.read = AsyncMock(side_effect=AssertionError("oversized file was read"))
        with pytest.raises(UploadTooLarge):
            await validate_pdf_upload(too_large, 1024)
        too_large.read.assert_not_awaited()

    asyncio.run(verify())


def test_upload_uses_verified_owner_path_and_user_jwt_not_service_role():
    seen = {"requests": []}

    async def handle(request: httpx.Request) -> httpx.Response:
        content = await request.aread()
        seen["requests"].append(request)
        if request.url.path.startswith("/storage/v1/object/"):
            seen["pdf"] = content
            return httpx.Response(200, json={"Key": "stored"})
        import json

        payload = json.loads(content)
        seen["metadata"] = payload
        payload.update(created_at="2026-01-01T00:00:00Z", updated_at="2026-01-01T00:00:00Z")
        return httpx.Response(201, json=[payload])

    async def store_pdf():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            store = SupabaseDocumentStore(SETTINGS, client=client)
            return await store.upload_pdf(user(USER_A), upload_file())

    document = asyncio.run(store_pdf())
    assert UUID(document.id)
    assert document.owner_id == USER_A
    assert document.storage_path == f"{USER_A}/{document.id}.pdf"
    assert document.filename == "research_paper.pdf"
    assert seen["metadata"]["owner_id"] == USER_A
    assert seen["metadata"]["storage_path"] == document.storage_path
    assert seen["pdf"] == PDF
    assert [r.headers["authorization"] for r in seen["requests"]] == [
        "Bearer verified-test-token",
        "Bearer verified-test-token",
    ]
    assert all(r.headers["apikey"] == "sb_publishable_test-placeholder" for r in seen["requests"])
    assert all("service_role" not in r.headers.get("apikey", "") for r in seen["requests"])


def test_user_a_cannot_read_or_delete_user_b_document():
    seen = []

    async def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        # Simulate the empty result enforced by PostgREST RLS for User A.
        return httpx.Response(200, json=[])

    async def attempt_access():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            store = SupabaseDocumentStore(SETTINGS, client=client)
            with pytest.raises(DocumentNotFound):
                await store.download_pdf(user(USER_A), DOC_B)
            with pytest.raises(DocumentNotFound):
                await store.delete_document(user(USER_A), DOC_B)

    asyncio.run(attempt_access())
    assert len(seen) == 2
    for request in seen:
        assert request.url.params.get("id") == f"eq.{DOC_B}"
        assert request.url.params.get("owner_id") == f"eq.{USER_A}"
        assert "/storage/v1/object/" not in request.url.path


def test_adapter_rejects_cross_owner_metadata_even_if_backend_returns_it():
    async def handle(_request: httpx.Request) -> httpx.Response:
        # RLS should make this impossible. Keep a defensive check if a backend
        # or test double ever returns another user's row unexpectedly.
        return httpx.Response(200, json=[{
            "id": DOC_B,
            "owner_id": USER_B,
            "filename": "other-user.pdf",
            "storage_path": f"{USER_B}/{DOC_B}.pdf",
            "processing_status": "uploaded",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
        }])

    async def attempt():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            store = SupabaseDocumentStore(SETTINGS, client=client)
            with pytest.raises(DocumentStorageError, match="invalid document metadata"):
                await store.get_document(user(USER_A), DOC_B)

    asyncio.run(attempt())


def test_adapter_rejects_missing_verified_session_before_network_access():
    async def handle(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("request must not be sent without verified session")

    async def attempt():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            store = SupabaseDocumentStore(SETTINGS, client=client)
            with pytest.raises(StorageAuthenticationError, match="verified user session"):
                await store.list_documents(AuthenticatedUser(id=USER_A))

    asyncio.run(attempt())
