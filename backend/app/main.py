"""FastAPI routes backed by request-scoped, owner-isolated RAG pipelines."""
import logging
from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.auth import AuthenticatedUser, require_user_scoped_storage
from app.config import Settings, get_settings
from app.models import AskRequest, AskResponse, DocumentInfo
from app.pipeline import RAGPipeline
from app.storage import (
    DocumentNotFound,
    DocumentRecord,
    DocumentStorageError,
    InvalidPDFUpload,
    SupabaseDocumentStore,
    UploadTooLarge,
)

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.settings = get_settings()
    yield


app = FastAPI(title="EvidenceRAG", version="1.0.0", lifespan=lifespan)
settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)


def _settings() -> Settings:
    return getattr(app.state, "settings", get_settings())


def _store() -> SupabaseDocumentStore:
    try:
        return SupabaseDocumentStore(_settings())
    except ValueError:
        raise HTTPException(503, "Private document storage is not configured") from None


def _document_info(record: DocumentRecord) -> DocumentInfo:
    return DocumentInfo(
        doc_id=record.id,
        doc_name=record.filename,
        status=record.processing_status,
    )


def _new_pipeline(settings: Settings) -> RAGPipeline:
    # Never share a Qdrant collection, BM25 corpus, generator context, or cache
    # between users/requests. Supabase PDFs are the durable source of truth.
    return RAGPipeline(settings, persist=False)


async def _index_records(
    user: AuthenticatedUser,
    store: SupabaseDocumentStore,
    records: list[DocumentRecord],
    settings: Settings,
) -> RAGPipeline:
    pipeline = _new_pipeline(settings)
    try:
        for record in records:
            if record.owner_id != user.id:
                raise DocumentStorageError("Supabase returned a document outside the verified owner scope")
            if record.processing_status != "ready":
                continue
            data = await store.download_pdf(user, record.id)
            try:
                await run_in_threadpool(
                    pipeline.ingest_pdf_bytes, data, record.filename, record.id, user.id
                )
            except ValueError:
                await store.update_status(user, record.id, "failed")
                raise
        return pipeline
    except Exception:
        pipeline.close()
        raise


async def _mark_failed(store: SupabaseDocumentStore, user: AuthenticatedUser, doc_id: str) -> None:
    try:
        await store.update_status(user, doc_id, "failed")
    except DocumentStorageError:
        raise HTTPException(
            502,
            "PDF processing failed and its document status could not be updated; retry or inspect the document record",
        ) from None


def _storage_error(exc: DocumentStorageError) -> HTTPException:
    if isinstance(exc, DocumentNotFound):
        return HTTPException(404, "Document not found")
    return HTTPException(502, str(exc))


@app.get("/api/health")
def health():
    s = _settings()
    return {
        "status": "ok",
        "offline_mode": s.offline,
        "reranker": "lexical-overlap" if s.offline and s.use_reranker else (s.reranker_model if s.use_reranker else None),
        "chat_model": None if s.offline else s.gemini_chat_model,
    }


@app.post("/api/documents", response_model=list[DocumentInfo])
async def upload(
    files: list[UploadFile] = File(...),
    user: AuthenticatedUser = Depends(require_user_scoped_storage),
):
    store = _store()
    out: list[DocumentInfo] = []
    for file in files:
        try:
            record = await store.upload_pdf(user, file)
        except UploadTooLarge as exc:
            raise HTTPException(413, str(exc)) from None
        except InvalidPDFUpload as exc:
            raise HTTPException(422, str(exc)) from None
        except DocumentStorageError as exc:
            raise _storage_error(exc) from None

        try:
            await store.update_status(user, record.id, "processing")
            await file.seek(0)
            pdf_bytes = await file.read(store.maximum_bytes + 1)
            if len(pdf_bytes) > store.maximum_bytes:
                raise UploadTooLarge("PDF exceeds the configured upload limit")

            pipeline = _new_pipeline(_settings())
            try:
                info = await run_in_threadpool(
                    pipeline.ingest_pdf_bytes, pdf_bytes, record.filename, record.id, user.id
                )
            finally:
                pipeline.close()
            await store.update_status(user, record.id, "ready")
            info.status = "ready"
            out.append(info)
        except ValueError as exc:
            await _mark_failed(store, user, record.id)
            raise HTTPException(422, str(exc)) from None
        except HTTPException:
            await _mark_failed(store, user, record.id)
            raise
        except Exception:
            await _mark_failed(store, user, record.id)
            raise HTTPException(502, "PDF indexing failed; the document is marked failed") from None
    return out


@app.get("/api/documents", response_model=list[DocumentInfo])
async def list_documents(user: AuthenticatedUser = Depends(require_user_scoped_storage)):
    try:
        records = await _store().list_documents(user)
    except DocumentStorageError as exc:
        raise _storage_error(exc) from None
    return [_document_info(record) for record in records]


@app.get("/api/documents/{doc_id}/download")
async def download_document(doc_id: str, user: AuthenticatedUser = Depends(require_user_scoped_storage)):
    try:
        record = await _store().get_document(user, doc_id)
        content = await _store().download_pdf(user, record.id)
    except DocumentStorageError as exc:
        raise _storage_error(exc) from None
    return StreamingResponse(
        BytesIO(content),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{record.filename}"'},
    )


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str, user: AuthenticatedUser = Depends(require_user_scoped_storage)):
    try:
        await _store().delete_document(user, doc_id)
    except DocumentStorageError as exc:
        raise _storage_error(exc) from None
    return {"deleted": doc_id}


@app.post("/api/ask", response_model=AskResponse)
async def ask(req: AskRequest, user: AuthenticatedUser = Depends(require_user_scoped_storage)):
    store = _store()
    try:
        records = await store.list_documents(user)
        owned = {record.id: record for record in records}
        if req.doc_ids is not None:
            if len(set(req.doc_ids)) != len(req.doc_ids) or any(doc_id not in owned for doc_id in req.doc_ids):
                raise HTTPException(404, "One or more documents were not found")
            selected = [owned[doc_id] for doc_id in req.doc_ids]
            if any(record.processing_status != "ready" for record in selected):
                raise HTTPException(409, "Selected document processing is not complete")
        else:
            selected = [record for record in records if record.processing_status == "ready"]
            if records and not selected:
                raise HTTPException(409, "Document processing is not complete")
        if not selected:
            raise HTTPException(400, "Upload at least one PDF first")

        try:
            pipeline = await _index_records(user, store, selected, _settings())
        except ValueError:
            raise HTTPException(422, "A selected PDF could not be parsed and is marked failed") from None
        try:
            if not pipeline.documents():
                raise HTTPException(422, "No extractable text was found in the selected PDFs")
            return await run_in_threadpool(
                pipeline.ask, req.question, req.top_k, [r.id for r in selected], user.id
            )
        finally:
            pipeline.close()
    except HTTPException:
        raise
    except DocumentStorageError as exc:
        raise _storage_error(exc) from None
    except RuntimeError:
        raise HTTPException(502, "RAG processing failed") from None
    except Exception:
        raise HTTPException(502, "Question answering failed") from None
