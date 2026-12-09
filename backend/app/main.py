"""FastAPI app: upload PDFs, list/delete documents, ask cited questions."""
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from app.auth import AuthenticatedUser, require_user_scoped_storage
from app.config import get_settings
from app.models import AskRequest, AskResponse, DocumentInfo
from app.pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO)
MAX_UPLOAD_MB = 50


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = RAGPipeline(get_settings())
    yield
    app.state.pipeline.close()


app = FastAPI(title="EvidenceRAG", version="1.0.0", lifespan=lifespan)
settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)


def pipe() -> RAGPipeline:
    return app.state.pipeline


@app.get("/api/health")
def health():
    p = pipe()
    return {
        "status": "ok",
        "offline_mode": p.s.offline,
        "reranker": getattr(p.reranker, "name", None),
        "chat_model": None if p.s.offline else p.s.gemini_chat_model,
    }


@app.post("/api/documents", response_model=list[DocumentInfo])
async def upload(
    files: list[UploadFile] = File(...),
    _user: AuthenticatedUser = Depends(require_user_scoped_storage),
):
    out = []
    for f in files:
        if not (f.filename or "").lower().endswith(".pdf"):
            raise HTTPException(400, f"{f.filename}: only PDF files are supported")
        data = await f.read()
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"{f.filename}: larger than {MAX_UPLOAD_MB} MB")
        try:
            out.append(await run_in_threadpool(pipe().ingest_pdf, data, f.filename))
        except ValueError as e:
            raise HTTPException(422, f"{f.filename}: {e}")
    return out


@app.get("/api/documents", response_model=list[DocumentInfo])
def list_documents(_user: AuthenticatedUser = Depends(require_user_scoped_storage)):
    return pipe().documents()


@app.delete("/api/documents/{doc_id}")
def delete_document(
    doc_id: str,
    _user: AuthenticatedUser = Depends(require_user_scoped_storage),
):
    if not pipe().delete_document(doc_id):
        raise HTTPException(404, "Document not found")
    return {"deleted": doc_id}


@app.post("/api/ask", response_model=AskResponse)
async def ask(
    req: AskRequest,
    _user: AuthenticatedUser = Depends(require_user_scoped_storage),
):
    if not pipe().documents():
        raise HTTPException(400, "Upload at least one PDF first")
    try:
        return await run_in_threadpool(pipe().ask, req.question, req.top_k, req.doc_ids)
    except RuntimeError as e:
        raise HTTPException(500, str(e))
