"""RAG pipeline: wires parsing, chunking, indexing, retrieval and generation together."""
import json
import threading
import time
from pathlib import Path

from app.config import Settings
from app.generation.citations import validate_citations
from app.generation.llm import AnswerGenerator, NO_ANSWER, build_generator
from app.ingest.chunker import chunk_document, make_doc_id
from app.ingest.pdf_parser import parse_pdf
from app.models import AskResponse, Chunk, DocumentInfo
from app.retrieval.bm25_index import BM25Index
from app.retrieval.embeddings import Embedder, build_embedder
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import Reranker, build_reranker
from app.retrieval.vector_store import StoredChunk, VectorStore


class ChunkStore:
    """Chunk metadata on disk (JSON). Source of truth for BM25 and the document list."""

    def __init__(self, path: Path | None):
        self.path = path
        self.chunks: dict[str, Chunk] = {}
        self.pages: dict[str, int] = {}
        if path and path.exists():
            data = json.loads(path.read_text())
            self.chunks = {c["chunk_id"]: Chunk(**c) for c in data["chunks"]}
            self.pages = data.get("pages", {})

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"chunks": [c.model_dump() for c in self.chunks.values()], "pages": self.pages}))
        tmp.replace(self.path)

    def has_doc(self, doc_id: str) -> bool:
        return doc_id in self.pages

    def add(self, doc_id: str, pages: int, chunks: list[Chunk]) -> None:
        self.pages[doc_id] = pages
        self.chunks.update({c.chunk_id: c for c in chunks})
        self.save()

    def remove(self, doc_id: str) -> bool:
        if doc_id not in self.pages:
            return False
        self.chunks = {k: c for k, c in self.chunks.items() if c.doc_id != doc_id}
        del self.pages[doc_id]
        self.save()
        return True

    def documents(self) -> list[DocumentInfo]:
        counts: dict[str, list[Chunk]] = {}
        for c in self.chunks.values():
            counts.setdefault(c.doc_id, []).append(c)
        return [
            DocumentInfo(doc_id=d, doc_name=cs[0].doc_name, pages=self.pages.get(d, 0), chunks=len(cs))
            for d, cs in counts.items()
        ]


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        generator: AnswerGenerator | None = None,
        reranker: Reranker | None = None,
        persist: bool = True,
        vectors: VectorStore | None = None,
    ):
        self.s = settings
        self.embedder = embedder or build_embedder(settings)
        self.generator = generator or build_generator(settings)
        self.reranker = reranker if reranker is not None else build_reranker(settings)
        if persist:
            settings.data_dir.mkdir(parents=True, exist_ok=True)
            settings.uploads_path.mkdir(parents=True, exist_ok=True)
        self.store = ChunkStore(settings.store_path if persist else None)
        self._owns_vectors = vectors is None
        self.vectors = vectors or VectorStore(
            settings.qdrant_path if persist else None,
            settings.qdrant_collection,
            self.embedder.dim,
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=settings.qdrant_timeout_seconds,
            model_version=self.embedder.model_version,
        )
        self.bm25 = BM25Index()
        self.bm25.build(list(self.store.chunks.values()))
        self.retriever = HybridRetriever(settings, self.embedder, self.vectors, self.bm25, self.reranker)
        self._lock = threading.Lock()

    # ---------- ingestion ----------
    def ingest_pdf(self, file_bytes: bytes, filename: str) -> DocumentInfo:
        doc_id = make_doc_id(file_bytes)
        if self.store.has_doc(doc_id):
            return next(d for d in self.store.documents() if d.doc_id == doc_id)
        path = self.s.uploads_path / f"{doc_id}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(file_bytes)
        pages = parse_pdf(path)
        if not pages:
            raise ValueError("No extractable text found. The PDF may be scanned images (OCR not supported).")
        return self.ingest_pages(pages, doc_id, filename, owner_id="local")

    def ingest_pdf_bytes(
        self, file_bytes: bytes, filename: str, doc_id: str, owner_id: str
    ) -> DocumentInfo:
        """Index a PDF in this pipeline instance under an explicit verified owner."""
        pages = parse_pdf(file_bytes)
        if not pages:
            raise ValueError("No extractable text found. The PDF may be scanned images (OCR not supported).")
        return self.ingest_pages(pages, doc_id, filename, owner_id=owner_id)

    def ingest_pages(
        self, pages: list[tuple[int, str]], doc_id: str, doc_name: str, owner_id: str = "local"
    ) -> DocumentInfo:
        chunks = chunk_document(pages, doc_id, doc_name, self.s.chunk_size, self.s.chunk_overlap, owner_id)
        vectors = self.embedder.embed_documents([f"{doc_name}\n{c.text}" for c in chunks])
        with self._lock:
            self.vectors.upsert_document(chunks, vectors, owner_id=owner_id)
            self.store.add(doc_id, max(p for p, _ in pages), chunks)
            self.bm25.build(list(self.store.chunks.values()))
        return DocumentInfo(doc_id=doc_id, doc_name=doc_name, pages=max(p for p, _ in pages), chunks=len(chunks))

    def load_indexed_chunks(self, chunks: list[StoredChunk], owner_id: str, doc_ids: list[str]) -> None:
        """Restore BM25/citation text from Qdrant payloads without touching PDFs."""
        allowed_ids = set(doc_ids)
        if any(item.chunk.owner_id != owner_id or item.chunk.doc_id not in allowed_ids for item in chunks):
            raise ValueError("Stored index contains a document outside the verified owner selection")
        if len({item.chunk.chunk_id for item in chunks}) != len(chunks):
            raise ValueError("Stored index contains duplicate chunk IDs")
        self.store.chunks = {item.chunk.chunk_id: item.chunk for item in chunks}
        self.store.pages = {
            doc_id: max((item.chunk.page for item in chunks if item.chunk.doc_id == doc_id), default=0)
            for doc_id in doc_ids
        }
        self.bm25.build(
            list(self.store.chunks.values()),
            {item.chunk.chunk_id: item.lexical_terms for item in chunks},
        )

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            if not self.store.remove(doc_id):
                return False
            self.vectors.delete_doc(doc_id, owner_id="local")
            self.bm25.build(list(self.store.chunks.values()))
        (self.s.uploads_path / f"{doc_id}.pdf").unlink(missing_ok=True)
        return True

    def documents(self) -> list[DocumentInfo]:
        return self.store.documents()

    # ---------- question answering ----------
    def ask(
        self, question: str, top_k: int | None = None, doc_ids: list[str] | None = None,
        owner_id: str = "local",
    ) -> AskResponse:
        t0 = time.perf_counter()
        sources = self.retriever.retrieve(question, top_k=top_k, doc_ids=doc_ids, owner_id=owner_id)
        if any(source.owner_id != owner_id for source in sources):
            raise RuntimeError("Retrieval returned a document outside the verified owner scope")
        answer = self.generator.generate(question, sources, owner_id)
        check = validate_citations(answer, sources, owner_id, question=question)
        if check["faithfulness"] < 1.0 or check["uncited_sentences"] or check["invalid_markers"]:
            answer = NO_ANSWER
            check = validate_citations(answer, sources, owner_id, question=question)
        return AskResponse(
            question=question,
            answer=answer,
            sources=sources,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            **check,
        )

    def close(self) -> None:
        if self._owns_vectors:
            self.vectors.close()
