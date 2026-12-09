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

You need Python 3.10+, Node 18+, and a Gemini API key from https://aistudio.google.com/apikey.

### 1. Backend

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # then put your GEMINI_API_KEY in .env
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

Open http://localhost:5173, upload PDFs, and ask questions.

### Try it without an API key

Set `OFFLINE=true` in `backend/.env`. Retrieval and the UI work the same; answers are extractive (best-matching sentences) instead of generated.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | status, model, reranker |
| POST | `/api/documents` | upload one or more PDFs (`files` form field) |
| GET | `/api/documents` | list indexed documents |
| DELETE | `/api/documents/{doc_id}` | remove a document |
| POST | `/api/ask` | `{"question": "...", "doc_ids": [...], "top_k": 6}` |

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
- **Faithfulness:** share of factual answer sentences that are cited and whose cited source contains at least 50% of the sentence's content words.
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
- The faithfulness score is a lexical-overlap check: fast and transparent, but it cannot detect paraphrased contradictions. An LLM-as-judge check is a natural next step.
- Qdrant runs in embedded local mode (data in `backend/data/qdrant`). To use a Qdrant server, change `QdrantClient(path=...)` in `vector_store.py` to `QdrantClient(url=...)`.
- If you change `EMBED_DIM` or the embedding model, delete `backend/data/` and re-upload your documents.
