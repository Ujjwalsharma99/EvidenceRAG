# EvidenceRAG — AI-Powered Research Assistant

Upload research PDFs, ask questions, and get answers where **every claim is cited** to a document and page, with an automatic check that each citation actually supports the sentence it is attached to.

**Stack:** Python · FastAPI · React (Vite) · Qdrant · Gemini API · BM25 · cross-encoder reranking

```
PDF ─► pypdf (page text) ─► sentence-aware chunking (900 chars, 150 overlap, page-locked)
                                   │
                 ┌─────────────────┴──────────────────┐
           BM25 index (rank-bm25)          Gemini embeddings ─► Qdrant (local mode)
                 └──────── Reciprocal Rank Fusion ─────┘
                                   │
                    Cross-encoder reranker (MiniLM)
                                   │
          Gemini answer with [n] citations ─► citation validator
                                   │
        answer + citations + support scores + faithfulness score
```

## Features

- **End-to-end RAG pipeline:** PDF parsing, chunking, embeddings, retrieval, and LLM answers with source citations.
- **Hybrid retrieval:** BM25 keyword search plus dense semantic search in Qdrant, merged with Reciprocal Rank Fusion (RRF), then reranked by a cross-encoder.
- **Citation validation:** flags citation numbers that point to no source, sentences with no citation, and citations whose source does not contain the claim.
- **Evaluation suite:** Recall@K, Hit@K, and MRR for each retrieval mode (BM25 / dense / hybrid / hybrid + rerank), plus faithfulness, citation validity, and citation precision for answers.
- **React UI:** drag-and-drop upload, document filter, clickable citation chips, and an evidence table showing BM25 rank, dense rank, RRF score, and rerank score.
- **Offline mode:** runs with no API key (hashing embeddings and extractive answers), for demos and tests.

## Project structure

```
backend/
  app/
    main.py                 FastAPI routes
    pipeline.py             ingestion + Q&A orchestration, chunk store
    config.py               settings (.env)
    ingest/pdf_parser.py    page-level text extraction
    ingest/chunker.py       sentence-aware chunking with overlap
    retrieval/embeddings.py Gemini embedder (+ offline hashing embedder)
    retrieval/vector_store.py  Qdrant (embedded, on-disk)
    retrieval/bm25_index.py BM25 keyword index
    retrieval/hybrid.py     RRF fusion + reranking
    retrieval/reranker.py   cross-encoder (+ lexical fallback)
    generation/llm.py       Gemini prompt that requires [n] citations
    generation/citations.py citation validation and faithfulness
  eval/
    run_eval.py             evaluation runner -> eval/results/report.md
    metrics.py              Recall@K, MRR, citation metrics
    data/sample_docs/       3 synthetic sample PDFs
    data/sample_qa.jsonl    16 labelled questions
  tests/                    pytest (runs fully offline)
frontend/                   React + Vite UI
```

## Setup

You need Python 3.10+, Node 22+, and a Gemini API key from https://aistudio.google.com/apikey. The current Supabase JS dependency requires Node 22 or newer.

### Supabase authentication (Stage 3A)

Create a Supabase project and configure email/password sign-in under **Authentication → Providers → Email**. For local development, add the frontend URL (for example `http://localhost:5173`) to **Authentication → URL Configuration → Redirect URLs**. If email confirmation is enabled, users must confirm their address before signing in.

Copy `frontend/.env.example` to `frontend/.env` and set `VITE_SUPABASE_URL` and `VITE_SUPABASE_PUBLISHABLE_KEY` from the Supabase project's API settings. The publishable key is intended for browser use. Never use a secret or `service_role` key in a `VITE_` variable.

Copy `backend/.env.example` to `backend/.env` and set `SUPABASE_URL` and `SUPABASE_PUBLISHABLE_KEY` to the same project values. The backend calls Supabase Auth's user endpoint to validate access tokens; it does not trust a user ID supplied by the browser. Keep any Gemini key in this backend-only file.

`MAX_UPLOAD_MB` sets the per-file upload ceiling (1–50 MB; default 50 MB). The upload adapter requires a `.pdf` filename, `application/pdf` content type, and `%PDF-` signature, sanitizes the display filename, and streams in bounded chunks. Object names are generated from the verified user's UUID and a server-generated document UUID; a browser-provided owner ID or storage path is never used.

The frontend sends the signed-in access token as a bearer token. `/api/health` is public. Document upload, listing, download, deletion, and question answering require a Supabase-verified bearer token. The server derives owner IDs only from that verified identity; it does not accept owner IDs from the browser.

### Stage 3B Part 1: private storage foundation

The versioned migration at `supabase/migrations/20261210120000_private_documents.sql` creates `public.documents` with a foreign key to `auth.users`, owner-only CRUD policies, and a private `research-pdfs` bucket restricted to PDF objects under `{user_id}/{document_id}.pdf`. It has been applied to the EvidenceRAG Supabase project. The Python `SupabaseDocumentStore` uses only the verified user's access token and the publishable key; it does not use a service-role key.

### Stage 3B Part 2A: tenant-isolated RAG

Uploads are validated and streamed to private Supabase Storage. The server records the verified owner, sets processing status, extracts and chunks PDF text, then marks indexing ready or failed. The application creates a fresh in-memory Qdrant/BM25 pipeline for each request, populated only with that authenticated user's ready PDFs. Owner filters are also enforced inside BM25, Qdrant, fusion, reranking, answer context, and citation validation. User-selected document IDs are resolved against that user's RLS-protected records.

**Persistence limit:** Supabase Storage and document metadata are durable, but the API's Qdrant vectors and BM25 index are request-local and are discarded after each request. Every question downloads and re-embeds the user's PDFs. This is an isolation-first integration path, not a scalable or production-durable index. Do not rely on local Qdrant files for Render Free. Before production, use a managed/durable Qdrant deployment, add an `owner_id` payload index and mandatory owner filter to every vector operation, and move indexing to a bounded background job with retries and persisted processing state. Add per-user corpus quotas and rate limits before allowing broad public signups; `MAX_UPLOAD_MB` is only a per-file cap.

`MAX_UPLOAD_MB` sets the per-file upload ceiling (1–50 MB; default 50 MB, also the Storage bucket limit). `ENABLE_TENANT_RAG=false` keeps authenticated document routes fail-closed with HTTP 503; set it to `true` only after the schema and owner-isolation tests are verified. Do not add a Supabase secret or `service_role` key to either environment file.

### 1. Backend

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # then set backend and Gemini configuration
uvicorn app.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs

The first start downloads the reranker model (~90 MB). If that fails, the app falls back to a lexical reranker and logs a warning.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 and register or sign in. The dashboard lists only your documents, supports PDF upload/removal, and displays cited answers from your own ready documents.

### Try it without an API key

Set `OFFLINE=true` in `backend/.env` to use hashing embeddings and extractive answers without Gemini API calls. Offline mode still uses the configured Supabase Auth and private Storage for authenticated document operations.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | status, model, reranker |
| POST | `/api/documents` | authenticated PDF upload, extraction, and indexing status |
| GET | `/api/documents` | list the authenticated user's metadata and status |
| GET | `/api/documents/{doc_id}/download` | download only an owned private PDF |
| DELETE | `/api/documents/{doc_id}` | delete owned metadata and PDF with compensation on partial failure |
| POST | `/api/ask` | retrieve and answer from only the authenticated user's ready documents |

The `/api/ask` response includes `answer`, `citations` (document, page, snippet, support score), `sources` (with BM25, dense, RRF and rerank scores), `invalid_markers`, `uncited_sentences`, `faithfulness`, and `latency_ms`.

## Evaluation

```bash
cd backend
python -m eval.run_eval              # retrieval metrics on the sample corpus (uses Gemini embeddings)
python -m eval.run_eval --answers    # also generate answers and score citations
python -m eval.run_eval --offline    # no API calls
python -m eval.run_eval --docs path/to/pdfs --qa path/to/qa.jsonl --answers
```

QA file format, one question per line, with relevance labelled at document and page level:

```json
{"question": "What share of lithium was recovered?", "relevant": [{"doc": "paper.pdf", "page": 2}]}
```

Results are saved to `eval/results/report.md` and `report.json`.

**Metric definitions**

- **Recall@K:** share of relevant (document, page) pairs found in the top K results.
- **MRR:** mean of 1 / rank of the first relevant result.
- **Faithfulness:** share of factual answer sentences that have a cited source with meaningful claim-term overlap and a minimum lexical match to the question. Units and bare numbers do not count as evidence by themselves.
- **Citation validity:** share of `[n]` markers that point to a retrieved source.
- **Citation precision:** share of cited sources that are labelled relevant.

Sample run in offline mode (hashing embedder, 3 documents, 16 questions):

| Mode | Recall@1 | Recall@3 | MRR |
|---|---|---|---|
| BM25 | 0.938 | 0.969 | 0.969 |
| Dense | 0.656 | 0.906 | 0.789 |
| Hybrid (RRF) | 0.812 | 0.938 | 0.891 |
| Hybrid + rerank | 0.938 | 1.000 | 0.969 |

The sample corpus is tiny and synthetic, so these numbers only show that the pipeline works. Before quoting figures on a resume, run the evaluation with Gemini embeddings on real papers and a larger question set.

## Tests

```bash
cd backend
pytest -q
```

## Notes and limits

- Scanned (image-only) PDFs are rejected; OCR is not included.
- The faithfulness score and offline answer filter are conservative lexical heuristics. They reduce obvious mismatches, including generic unit/number overlaps, but do not prove entailment or guarantee factual faithfulness; they can reject valid paraphrases and may miss subtle contradictions. Review evidence passages and citations for consequential use.
- Standalone local evaluation can persist embedded Qdrant data under `backend/data/qdrant`; authenticated API requests always use ephemeral in-memory Qdrant/BM25 indexes and do not rely on that directory.
- If you change `EMBED_DIM` or the embedding model, delete `backend/data/` and re-upload your documents.
