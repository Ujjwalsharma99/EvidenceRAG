import { useState } from "react";

// Turn "[2]" markers in the answer into clickable chips.
function renderAnswer(text, citations, active, setActive) {
  const valid = new Set(citations.map((c) => c.marker));
  return text.split(/(\[\d+\])/g).map((part, i) => {
    const m = part.match(/^\[(\d+)\]$/);
    if (!m) return <span key={i}>{part}</span>;
    const n = Number(m[1]);
    const cls = valid.has(n) ? (active === n ? "cite active" : "cite") : "cite invalid";
    return (
      <button key={i} className={cls} onClick={() => setActive(active === n ? null : n)} title={valid.has(n) ? "Show source" : "Invalid citation"}>
        {n}
      </button>
    );
  });
}

const pct = (x) => `${Math.round(x * 100)}%`;

export default function AnswerCard({ result }) {
  const [active, setActive] = useState(null);
  const [showSources, setShowSources] = useState(false);
  const { citations, sources } = result;
  const shown = active ? citations.filter((c) => c.marker === active) : citations;

  return (
    <section className="card">
      <div className="q">{result.question}</div>
      <div className="answer">{renderAnswer(result.answer, citations, active, setActive)}</div>

      <div className="badges">
        <span className={`badge ${result.faithfulness >= 0.99 ? "good" : result.faithfulness >= 0.6 ? "warn" : "bad"}`}>
          faithfulness {pct(result.faithfulness)}
        </span>
        <span className="badge">{citations.length} citation(s)</span>
        {result.uncited_sentences > 0 && <span className="badge warn">{result.uncited_sentences} uncited sentence(s)</span>}
        {result.invalid_markers.length > 0 && <span className="badge bad">invalid: {result.invalid_markers.join(", ")}</span>}
        <span className="badge">{result.latency_ms} ms</span>
      </div>

      {citations.length > 0 && (
        <div className="citations">
          {shown.map((c) => (
            <div key={c.marker} className={`citation ${c.supported ? "" : "unsupported"}`}>
              <div className="chead">
                <span className="num">[{c.marker}]</span>
                <span>{c.doc_name}</span>
                <span className="muted">p. {c.page}</span>
                <span className={`support ${c.supported ? "good" : "bad"}`}>
                  {c.supported ? "supported" : "weak support"} · {pct(c.support_score)}
                </span>
              </div>
              <blockquote>{c.snippet}</blockquote>
            </div>
          ))}
        </div>
      )}

      <button className="link" onClick={() => setShowSources((s) => !s)}>
        {showSources ? "Hide" : "Show"} retrieved evidence ({sources.length})
      </button>
      {showSources && (
        <table className="sources">
          <thead>
            <tr>
              <th>#</th><th>Document</th><th>Page</th><th>BM25 rank</th><th>Dense rank</th><th>RRF</th><th>Rerank</th><th>Text</th>
            </tr>
          </thead>
          <tbody>
            {sources.map((s, i) => (
              <tr key={s.chunk_id}>
                <td>{i + 1}</td>
                <td>{s.doc_name}</td>
                <td>{s.page}</td>
                <td>{s.bm25_rank ?? "–"}</td>
                <td>{s.dense_rank ?? "–"}</td>
                <td>{s.fused_score.toFixed(4)}</td>
                <td>{s.rerank_score?.toFixed(3) ?? "–"}</td>
                <td className="txt">{s.text.slice(0, 220)}{s.text.length > 220 ? "…" : ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
