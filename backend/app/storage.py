"""Owner-scoped Supabase document metadata and private PDF storage.

This adapter only uses the verified user's access token and Supabase's
publishable key. Row Level Security remains the database/storage authority.
It is deliberately not wired into API document routes until Stage 3B Part 2
isolates the complete retrieval pipeline.
"""
from __future__ import annotations

import asyncio
import re
import unicodedata
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator
from uuid import UUID, uuid4

import httpx
from fastapi import UploadFile

from app.auth import AuthenticatedUser
from app.config import Settings

_CHUNK_BYTES = 64 * 1024
_BUCKET = "research-pdfs"
_DOCUMENT_COLUMNS = "id,owner_id,filename,storage_path,processing_status,created_at,updated_at"
_ALLOWED_STATUSES = {"uploaded", "processing", "ready", "failed"}
_DELETE_VERIFY_ATTEMPTS = 4
_DELETE_VERIFY_DELAY_SECONDS = 0.05


class DocumentStorageError(RuntimeError):
    """Safe error for failed database or object-storage operations."""


class StorageAuthenticationError(DocumentStorageError):
    """Raised if a verified user session is not available to the adapter."""


class DocumentNotFound(DocumentStorageError):
    """Raised for missing documents and documents outside the user's scope."""


class InvalidPDFUpload(ValueError):
    """Raised when an upload is not a safe, identified PDF."""


class UploadTooLarge(InvalidPDFUpload):
    """Raised before an oversized upload is read or sent to Supabase."""


@dataclass(frozen=True)
class DocumentRecord:
    id: str
    owner_id: str
    filename: str
    storage_path: str
    processing_status: str
    created_at: str
    updated_at: str


def safe_pdf_filename(filename: str | None) -> str:
    """Return a bounded display filename with no path components or controls."""
    if not filename:
        raise InvalidPDFUpload("A filename is required")
    basename = filename.replace("\\", "/").rsplit("/", 1)[-1]
    normalized = unicodedata.normalize("NFKC", basename)
    if not normalized.lower().endswith(".pdf"):
        raise InvalidPDFUpload("Only PDF files are supported")
    stem = normalized[:-4]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    if not stem:
        raise InvalidPDFUpload("The filename is not safe")
    return f"{stem[:251]}.pdf"


async def validate_pdf_upload(upload: UploadFile, maximum_bytes: int) -> str:
    """Validate metadata and the PDF signature without loading the whole file."""
    if maximum_bytes < 1:
        raise ValueError("maximum_bytes must be positive")
    size = upload.size
    if size is None or size < 0:
        raise InvalidPDFUpload("Could not determine upload size")
    if size > maximum_bytes:
        raise UploadTooLarge(f"PDF exceeds the {maximum_bytes}-byte upload limit")
    filename = safe_pdf_filename(upload.filename)
    content_type = (upload.content_type or "").split(";", 1)[0].strip().lower()
    if content_type != "application/pdf":
        raise InvalidPDFUpload("Content-Type must be application/pdf")
    await upload.seek(0)
    signature = await upload.read(5)
    await upload.seek(0)
    if signature != b"%PDF-":
        raise InvalidPDFUpload("File does not contain a PDF signature")
    return filename


async def _upload_chunks(upload: UploadFile, maximum_bytes: int) -> AsyncIterator[bytes]:
    """Stream a file in bounded pieces and enforce the limit again while reading."""
    total = 0
    while chunk := await upload.read(_CHUNK_BYTES):
        total += len(chunk)
        if total > maximum_bytes:
            raise UploadTooLarge(f"PDF exceeds the {maximum_bytes}-byte upload limit")
        yield chunk


class SupabaseDocumentStore:
    """Per-user metadata and PDF adapter backed by Supabase PostgREST/Storage.

    Every call takes an ``AuthenticatedUser`` produced by ``get_current_user``.
    The owner ID is always derived from that verified object. Calls use the
    user's access token (never a service-role key), and the migration's RLS
    policies independently enforce the same owner boundary.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not settings.supabase_url or not settings.supabase_publishable_key:
            raise ValueError("Supabase URL and publishable key are required")
        self.base_url = settings.supabase_url.rstrip("/")
        self.publishable_key = settings.supabase_publishable_key
        self.bucket = _BUCKET
        self.maximum_bytes = settings.max_upload_mb * 1024 * 1024
        self.client = client

    @asynccontextmanager
    async def _client(self):
        if self.client is not None:
            yield self.client
        else:
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=False) as client:
                yield client

    def _identity(self, user: AuthenticatedUser) -> tuple[str, dict[str, str]]:
        if not user.access_token:
            raise StorageAuthenticationError("A verified user session is required")
        try:
            owner_id = str(UUID(user.id))
        except (TypeError, ValueError, AttributeError):
            raise StorageAuthenticationError("Verified user identity is invalid") from None
        return owner_id, {
            "apikey": self.publishable_key,
            "Authorization": f"Bearer {user.access_token}",
        }

    def _record(self, row: Any, owner_id: str) -> DocumentRecord:
        try:
            if not isinstance(row, dict) or str(UUID(row["owner_id"])) != owner_id:
                raise ValueError
            document_id = str(UUID(row["id"]))
            storage_path = row["storage_path"]
            if storage_path != f"{owner_id}/{document_id}.pdf":
                raise ValueError
            return DocumentRecord(
                id=document_id,
                owner_id=owner_id,
                filename=safe_pdf_filename(row["filename"]),
                storage_path=storage_path,
                processing_status=row["processing_status"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
        except (KeyError, TypeError, ValueError):
            raise DocumentStorageError("Supabase returned invalid document metadata") from None

    @staticmethod
    def _rows(response: httpx.Response) -> list[dict[str, Any]]:
        try:
            body = response.json()
        except (ValueError, TypeError):
            raise DocumentStorageError("Supabase returned an invalid response") from None
        if not isinstance(body, list) or any(not isinstance(row, dict) for row in body):
            raise DocumentStorageError("Supabase returned invalid document metadata")
        return body

    def _storage_url(self, storage_path: str, *, download: bool = False) -> str:
        path = "/".join(httpx.URL("/" + storage_path).path.split("/")[1:])
        access_type = "/authenticated" if download else ""
        return f"{self.base_url}/storage/v1/object{access_type}/{self.bucket}/{path}"

    async def _delete_object(
        self,
        client: httpx.AsyncClient,
        user: AuthenticatedUser,
        storage_path: str,
    ) -> None:
        _, headers = self._identity(user)
        try:
            response = await client.request(
                "DELETE",
                f"{self.base_url}/storage/v1/object/{self.bucket}",
                headers=headers,
                json={"prefixes": [storage_path]},
            )
        except httpx.HTTPError:
            raise DocumentStorageError("Supabase object deletion failed") from None
        if not response.is_success:
            raise DocumentStorageError("Supabase object deletion failed")

    async def _upload_object(
        self, client: httpx.AsyncClient, user: AuthenticatedUser, storage_path: str, content: bytes
    ) -> None:
        _, headers = self._identity(user)
        try:
            response = await client.post(
                self._storage_url(storage_path),
                headers={**headers, "Content-Type": "application/pdf", "x-upsert": "false"},
                content=content,
            )
        except httpx.HTTPError:
            raise DocumentStorageError("Supabase PDF restoration failed") from None
        if not response.is_success:
            raise DocumentStorageError("Supabase PDF restoration failed")

    async def _object_exists(
        self, client: httpx.AsyncClient, user: AuthenticatedUser, storage_path: str
    ) -> bool:
        owner_id, headers = self._identity(user)
        owner_prefix = f"{owner_id}/"
        if not storage_path.startswith(owner_prefix):
            raise DocumentNotFound("Document not found")
        filename = storage_path.removeprefix(owner_prefix)
        if not filename or "/" in filename:
            raise DocumentStorageError("Supabase returned invalid storage metadata")
        # The authenticated download route is CDN-cached by user/JWT. Listing
        # asks Storage for object metadata under the same user token and RLS.
        try:
            response = await client.post(
                f"{self.base_url}/storage/v1/object/list/{self.bucket}",
                headers=headers,
                json={"prefix": owner_id, "limit": 1000, "offset": 0, "search": filename},
            )
        except httpx.HTTPError:
            raise DocumentStorageError("Supabase PDF verification failed") from None
        if not response.is_success:
            raise DocumentStorageError("Supabase PDF verification failed")
        try:
            rows = response.json()
        except (ValueError, TypeError):
            raise DocumentStorageError("Supabase returned an invalid Storage listing") from None
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise DocumentStorageError("Supabase returned an invalid Storage listing")
        return any(row.get("name") == filename for row in rows)

    async def _wait_for_object_state(
        self,
        client: httpx.AsyncClient,
        user: AuthenticatedUser,
        storage_path: str,
        *,
        exists: bool,
        attempts: int = _DELETE_VERIFY_ATTEMPTS,
    ) -> bool:
        observed = not exists
        for attempt in range(attempts):
            observed = await self._object_exists(client, user, storage_path)
            if observed is exists:
                return observed
            if attempt + 1 < attempts:
                await asyncio.sleep(_DELETE_VERIFY_DELAY_SECONDS * (2**attempt))
        return observed

    async def _delete_object_confirmed(
        self, client: httpx.AsyncClient, user: AuthenticatedUser, storage_path: str
    ) -> None:
        for attempt in range(_DELETE_VERIFY_ATTEMPTS):
            try:
                await self._delete_object(client, user, storage_path)
            except DocumentStorageError:
                # A lost/error response can follow a committed delete. The
                # owner-scoped Storage listing decides whether retry is safe.
                pass
            try:
                remains = await self._wait_for_object_state(
                    client, user, storage_path, exists=False, attempts=_DELETE_VERIFY_ATTEMPTS
                )
            except DocumentStorageError:
                raise DocumentStorageError(
                    "PDF deletion outcome is uncertain; document metadata was kept"
                ) from None
            if not remains:
                return
            if attempt + 1 < _DELETE_VERIFY_ATTEMPTS:
                await asyncio.sleep(_DELETE_VERIFY_DELAY_SECONDS * (2**attempt))
        raise DocumentStorageError(
            "Supabase still lists the PDF after bounded deletion retries; document metadata was kept"
        )

    async def _cleanup_uploaded_object(
        self, client: httpx.AsyncClient, user: AuthenticatedUser, storage_path: str
    ) -> None:
        await self._delete_object(client, user, storage_path)
        if await self._object_exists(client, user, storage_path):
            raise DocumentStorageError("Supabase left the temporary PDF object in storage")

    async def upload_pdf(self, user: AuthenticatedUser, upload: UploadFile) -> DocumentRecord:
        """Validate, stream, and register a PDF in the verified owner's namespace."""
        owner_id, headers = self._identity(user)
        filename = await validate_pdf_upload(upload, self.maximum_bytes)
        document_id = str(uuid4())
        storage_path = f"{owner_id}/{document_id}.pdf"
        upload_headers = {
            **headers,
            "Content-Type": "application/pdf",
            "Content-Length": str(upload.size),
            "x-upsert": "false",
        }

        async with self._client() as client:
            try:
                storage_response = await client.post(
                    self._storage_url(storage_path),
                    headers=upload_headers,
                    content=_upload_chunks(upload, self.maximum_bytes),
                )
            except UploadTooLarge:
                try:
                    await self._cleanup_uploaded_object(client, user, storage_path)
                except DocumentStorageError:
                    raise DocumentStorageError(
                        "Upload exceeded its limit and temporary object cleanup failed"
                    ) from None
                raise
            except httpx.HTTPError:
                try:
                    await self._cleanup_uploaded_object(client, user, storage_path)
                except DocumentStorageError:
                    raise DocumentStorageError(
                        "PDF upload failed and temporary object cleanup failed"
                    ) from None
                raise DocumentStorageError("Supabase PDF upload failed") from None
            if not storage_response.is_success:
                try:
                    await self._cleanup_uploaded_object(client, user, storage_path)
                except DocumentStorageError:
                    raise DocumentStorageError(
                        "Supabase PDF upload failed and temporary object cleanup failed"
                    ) from None
                raise DocumentStorageError("Supabase PDF upload failed")

            row = {
                "id": document_id,
                "owner_id": owner_id,
                "filename": filename,
                "storage_path": storage_path,
                "processing_status": "uploaded",
            }
            try:
                response = await client.post(
                    f"{self.base_url}/rest/v1/documents",
                    headers={**headers, "Prefer": "return=representation"},
                    json=row,
                )
                if not response.is_success:
                    raise DocumentStorageError("Supabase document registration failed")
                rows = self._rows(response)
                if len(rows) != 1:
                    raise DocumentStorageError("Supabase document registration failed")
                return self._record(rows[0], owner_id)
            except (DocumentStorageError, httpx.HTTPError):
                try:
                    try:
                        await self.get_document(user, document_id)
                    except DocumentNotFound:
                        await self._cleanup_uploaded_object(client, user, storage_path)
                    except DocumentStorageError:
                        raise DocumentStorageError(
                            "Document registration outcome is uncertain; manual reconciliation may be required"
                        ) from None
                    else:
                        await self.delete_document(user, document_id)
                except DocumentStorageError:
                    raise DocumentStorageError(
                        "Document registration failed and rollback could not be completed"
                    ) from None
                raise DocumentStorageError("Supabase document registration failed") from None

    async def list_documents(self, user: AuthenticatedUser) -> list[DocumentRecord]:
        owner_id, headers = self._identity(user)
        params = {
            "select": _DOCUMENT_COLUMNS,
            "owner_id": f"eq.{owner_id}",
            "order": "created_at.desc",
        }
        async with self._client() as client:
            try:
                response = await client.get(
                    f"{self.base_url}/rest/v1/documents", headers=headers, params=params
                )
            except httpx.HTTPError:
                raise DocumentStorageError("Supabase document listing failed") from None
        if not response.is_success:
            raise DocumentStorageError("Supabase document listing failed")
        return [self._record(row, owner_id) for row in self._rows(response)]

    async def get_document(self, user: AuthenticatedUser, document_id: str | UUID) -> DocumentRecord:
        owner_id, headers = self._identity(user)
        try:
            requested_id = str(UUID(str(document_id)))
        except (TypeError, ValueError, AttributeError):
            raise DocumentNotFound("Document not found") from None
        params = {
            "select": _DOCUMENT_COLUMNS,
            "id": f"eq.{requested_id}",
            "owner_id": f"eq.{owner_id}",
        }
        async with self._client() as client:
            try:
                response = await client.get(
                    f"{self.base_url}/rest/v1/documents", headers=headers, params=params
                )
            except httpx.HTTPError:
                raise DocumentStorageError("Supabase document lookup failed") from None
        if response.status_code == 404:
            raise DocumentNotFound("Document not found")
        if not response.is_success:
            raise DocumentStorageError("Supabase document lookup failed")
        rows = self._rows(response)
        if not rows:
            raise DocumentNotFound("Document not found")
        if len(rows) != 1:
            raise DocumentStorageError("Supabase returned duplicate document metadata")
        return self._record(rows[0], owner_id)

    async def update_status(
        self,
        user: AuthenticatedUser,
        document_id: str | UUID,
        processing_status: str,
    ) -> DocumentRecord:
        if processing_status not in _ALLOWED_STATUSES:
            raise ValueError("Invalid processing status")
        owner_id, headers = self._identity(user)
        document = await self.get_document(user, document_id)
        params = {
            "id": f"eq.{document.id}",
            "owner_id": f"eq.{owner_id}",
            "select": _DOCUMENT_COLUMNS,
        }
        async with self._client() as client:
            try:
                response = await client.patch(
                    f"{self.base_url}/rest/v1/documents",
                    headers={**headers, "Prefer": "return=representation"},
                    params=params,
                    json={"processing_status": processing_status},
                )
            except httpx.HTTPError:
                raise DocumentStorageError("Supabase document update failed") from None
        if not response.is_success:
            raise DocumentStorageError("Supabase document update failed")
        rows = self._rows(response)
        if len(rows) != 1:
            raise DocumentNotFound("Document not found")
        return self._record(rows[0], owner_id)

    async def download_pdf(self, user: AuthenticatedUser, document_id: str | UUID) -> bytes:
        document = await self.get_document(user, document_id)
        _, headers = self._identity(user)
        async with self._client() as client:
            try:
                response = await client.get(
                    self._storage_url(document.storage_path, download=True), headers=headers
                )
            except httpx.HTTPError:
                raise DocumentStorageError("Supabase PDF download failed") from None
            if response.status_code in {400, 404}:
                try:
                    exists = await self._object_exists(client, user, document.storage_path)
                except DocumentStorageError:
                    raise DocumentStorageError("Supabase PDF download failed") from None
                if not exists:
                    try:
                        await self.update_status(user, document.id, "failed")
                    except DocumentStorageError:
                        raise DocumentStorageError(
                            "The PDF is missing and its document status could not be marked failed"
                        ) from None
                    raise DocumentNotFound("Document PDF not found")
        if not response.is_success or len(response.content) > self.maximum_bytes:
            raise DocumentStorageError("Supabase PDF download failed")
        return response.content

    async def delete_document(self, user: AuthenticatedUser, document_id: str | UUID) -> None:
        document = await self.get_document(user, document_id)
        original_pdf: bytes | None = None
        owner_id, headers = self._identity(user)
        async with self._client() as client:
            try:
                object_present = await self._object_exists(client, user, document.storage_path)
            except DocumentStorageError:
                raise DocumentStorageError(
                    "PDF deletion outcome is uncertain; document metadata was kept"
                ) from None
            if object_present:
                try:
                    original_pdf = await self.download_pdf(user, document.id)
                except DocumentNotFound:
                    # The object disappeared between listing and download.
                    object_present = False
            if object_present:
                await self._delete_object_confirmed(client, user, document.storage_path)
            else:
                # Reconcile an existing ready/uploaded row with a missing PDF
                # before trying to remove its metadata.
                try:
                    await self.update_status(user, document.id, "failed")
                except DocumentStorageError:
                    raise DocumentStorageError(
                        "The PDF is missing and its document status could not be marked failed"
                    ) from None

            params = {"id": f"eq.{document.id}", "owner_id": f"eq.{owner_id}"}
            try:
                response = await client.delete(
                    f"{self.base_url}/rest/v1/documents",
                    headers={**headers, "Prefer": "return=representation"},
                    params=params,
                )
            except httpx.HTTPError:
                response = None
            deleted = False
            if response is not None and response.is_success:
                try:
                    deleted = bool(self._rows(response))
                except DocumentStorageError:
                    deleted = False
            if not deleted:
                # PostgREST can lose a response after committing. If the row is
                # absent, deletion completed. If it remains, restore the PDF
                # before reporting the partial failure.
                try:
                    await self.get_document(user, document.id)
                except DocumentNotFound:
                    return
                except DocumentStorageError:
                    raise DocumentStorageError(
                        "Metadata deletion outcome is uncertain; document requires reconciliation"
                    ) from None
                if original_pdf is None:
                    raise DocumentStorageError(
                        "Metadata deletion failed; document remains failed because its PDF is missing"
                    ) from None
                try:
                    if not await self._object_exists(client, user, document.storage_path):
                        await self._upload_object(client, user, document.storage_path, original_pdf)
                    restored = await self._wait_for_object_state(
                        client, user, document.storage_path, exists=True
                    )
                except DocumentStorageError:
                    restored = False
                if not restored:
                    # The row remains, and Storage has authoritatively reported
                    # no object after restoration attempts. Never leave it ready.
                    try:
                        if not await self._object_exists(client, user, document.storage_path):
                            await self.update_status(user, document.id, "failed")
                    except DocumentStorageError:
                        raise DocumentStorageError(
                            "Metadata deletion failed; PDF restoration is uncertain and status needs reconciliation"
                        ) from None
                    raise DocumentStorageError(
                        "Metadata deletion failed and PDF restoration could not be confirmed"
                    ) from None
                raise DocumentStorageError(
                    "Metadata deletion failed; the PDF was restored and the document remains ready"
                ) from None
