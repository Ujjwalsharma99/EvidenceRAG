"""Evaluate retrieval (Recall@K, Hit@K, MRR) across modes and, optionally, answers
(faithfulness, citation validity/precision, unsupported-answer rate).

Usage (from backend/):
    python -m eval.run_eval                         # sample corpus, retrieval only
    python -m eval.run_eval --answers               # also generate + check answers
    python -m eval.run_eval --docs my_pdfs --qa my_qa.jsonl --offline

QA file format (one JSON object per line):
    {"question": "...", "relevant": [{"doc": "paper.pdf", "page": 3}]}
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

from app.config import Settings
from app.generation.citations import MARKER, validate_citations
from app.generation.llm import NO_ANSWER
from app.pipeline import RAGPipeline
from eval.metrics import citation_metrics, hit_at_k, mean, recall_at_k, reciprocal_rank

HERE = Path(__file__).parent
MODES = ["bm25", "dense", "hybrid", "hybrid_rerank"]
KS = [1, 3, 5, 10]


def load_qa(path: Path) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    for r in rows:
        r["_rel"] = {(x["doc"], int(x["page"])) for x in r["relevant"]}
    return rows


def dedupe_keys(chunks) -> list[tuple[str, int]]:
    """Collapse chunks to (doc, page) in rank order, keeping first occurrence."""
    seen, out = set(), []
    for c in chunks:
        k = (c.doc_name, c.page)
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def eval_retrieval(pipe: RAGPipeline, qa: list[dict]) -> dict:
    report = {}
    for mode in MODES:
        if mode == "hybrid_rerank" and pipe.reranker is None:
            continue
        rec = {k: [] for k in KS}
        hits = {k: [] for k in KS}
        rr = []
        t0 = time.perf_counter()
        for row in qa:
            res = pipe.retriever.retrieve(row["question"], top_k=max(KS) * 3, mode=mode)
            keys = dedupe_keys(res)
            for k in KS:
                rec[k].append(recall_at_k(keys, row["_rel"], k))
                hits[k].append(hit_at_k(keys, row["_rel"], k))
            rr.append(reciprocal_rank(keys, row["_rel"]))
        report[mode] = {
            **{f"Recall@{k}": round(mean(rec[k]), 3) for k in KS},
            **{f"Hit@{k}": round(mean(hits[k]), 3) for k in KS},
            "MRR": round(mean(rr), 3),
            "avg_ms": round((time.perf_counter() - t0) * 1000 / max(len(qa), 1), 1),
        }
    return report


def eval_answers(pipe: RAGPipeline, qa: list[dict]) -> tuple[dict, list[dict]]:
    rows, details = [], []
    for row in qa:
        sources = pipe.retriever.retrieve(row["question"])
        answer = pipe.generator.generate(row["question"], sources, "local")
        check = validate_citations(answer, sources, "local")
        markers = [int(m) for m in MARKER.findall(answer)]
        cited_keys = [(c.doc_name, c.page) for c in check["citations"]]
        cm = citation_metrics(markers, len(sources), cited_keys, row["_rel"])
        abstained = answer.strip() == NO_ANSWER
        rows.append({**cm, "faithfulness": check["faithfulness"], "abstained": abstained,
                     "uncited": check["uncited_sentences"]})
        details.append({"question": row["question"], "answer": answer, **cm,
                        "faithfulness": check["faithfulness"], "invalid_markers": check["invalid_markers"]})
    answered = [r for r in rows if not r["abstained"]]
    summary = {
        "questions": len(rows),
        "abstained": sum(r["abstained"] for r in rows),
        "faithfulness": round(mean(r["faithfulness"] for r in answered), 3),
        "citation_validity": round(mean(r["citation_validity"] for r in answered), 3),
        "citation_precision": round(mean(r["citation_precision"] for r in answered), 3),
        "unsupported_answer_rate": round(mean(1.0 if r["faithfulness"] < 1.0 else 0.0 for r in answered), 3),
    }
    return summary, details


def to_markdown(retrieval: dict, answers: dict | None, settings: Settings, n_q: int, n_docs: int) -> str:
    cols = [f"Recall@{k}" for k in KS] + ["Hit@3", "MRR", "avg_ms"]
    lines = [
        "# EvidenceRAG evaluation report",
        "",
        f"- Questions: {n_q} | Documents: {n_docs}",
        f"- Mode: {'offline (hashing embedder)' if settings.offline else settings.gemini_embed_model}",
        "",
        "## Retrieval",
        "",
        "| Mode | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for mode, m in retrieval.items():
        lines.append(f"| {mode} | " + " | ".join(str(m[c]) for c in cols) + " |")
    if answers:
        lines += ["", "## Answers", "", "| Metric | Value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in answers.items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate EvidenceRAG")
    ap.add_argument("--docs", type=Path, default=HERE / "data" / "sample_docs")
    ap.add_argument("--qa", type=Path, default=HERE / "data" / "sample_qa.jsonl")
    ap.add_argument("--answers", action="store_true", help="also evaluate generated answers")
    ap.add_argument("--offline", action="store_true", help="no API calls (hashing embedder)")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()

    base = Settings()
    with tempfile.TemporaryDirectory() as tmp:
        settings = base.model_copy(update={"data_dir": Path(tmp), "offline": args.offline or base.offline,
                                           "final_top_k": base.final_top_k})
        pipe = RAGPipeline(settings)
        pdfs = sorted(args.docs.glob("*.pdf"))
        if not pdfs:
            raise SystemExit(f"No PDFs in {args.docs}")
        for p in pdfs:
            info = pipe.ingest_pdf(p.read_bytes(), p.name)
            print(f"ingested {info.doc_name}: {info.pages} pages, {info.chunks} chunks")

        qa = load_qa(args.qa)
        retrieval = eval_retrieval(pipe, qa)
        answers, details = (eval_answers(pipe, qa) if args.answers else (None, []))
        pipe.close()

    args.out.mkdir(parents=True, exist_ok=True)
    md = to_markdown(retrieval, answers, settings, len(qa), len(pdfs))
    (args.out / "report.md").write_text(md)
    (args.out / "report.json").write_text(json.dumps({"retrieval": retrieval, "answers": answers,
                                                      "details": details}, indent=2))
    print("\n" + md)
    print(f"Saved {args.out / 'report.md'} and report.json")


if __name__ == "__main__":
    main()
