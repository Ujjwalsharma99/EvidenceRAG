import { useCallback, useEffect, useState } from "react";
import { api } from "./api.js";
import DocumentPanel from "./components/DocumentPanel.jsx";
import AnswerCard from "./components/AnswerCard.jsx";

const EXAMPLES = [
  "What are the main findings?",
  "What limitations do the authors report?",
  "Which methods were compared and how did they differ?",
];

export default function App() {
  const [health, setHealth] = useState(null);
  const [docs, setDocs] = useState([]);
  const [selected, setSelected] = useState([]);
  const [question, setQuestion] = useState("");
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const refresh = useCallback(async () => {
    try {
      const [h, d] = await Promise.all([api.health(), api.listDocuments()]);
      setHealth(h);
      setDocs(d);
      setSelected((s) => s.filter((id) => d.some((x) => x.doc_id === id)));
    } catch {
      setHealth(null);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  async function ask(q) {
    const text = (q ?? question).trim();
    if (text.length < 3 || loading) return;
    setLoading(true);
    setError("");
    try {
      const res = await api.ask(text, selected);
      setHistory((h) => [res, ...h]);
      setQuestion("");
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="layout">
      <header className="topbar">
        <div className="brand">
          <span className="logo">◆</span> EvidenceRAG
          <span className="tagline">answers grounded in your research papers</span>
        </div>
        <div className={`status ${health ? "ok" : "down"}`}>
          {health
            ? `API online · ${health.offline_mode ? "offline mode" : health.chat_model} · reranker: ${health.reranker ?? "off"}`
            : "API offline: start the backend on :8000"}
        </div>
      </header>

      <DocumentPanel docs={docs} selected={selected} setSelected={setSelected} onChange={refresh} />

      <main className="main">
        <form
          className="ask"
          onSubmit={(e) => {
            e.preventDefault();
            ask();
          }}
        >
          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                ask();
              }
            }}
            placeholder={docs.length ? "Ask a question about your documents…" : "Upload a PDF to get started"}
            disabled={!docs.length}
            rows={2}
          />
          <button type="submit" disabled={loading || !docs.length || question.trim().length < 3}>
            {loading ? "Searching…" : "Ask"}
          </button>
        </form>
        <div className="scope">
          Searching {selected.length ? `${selected.length} selected document(s)` : `all ${docs.length} document(s)`}
        </div>

        {error && <div className="error">{error}</div>}

        {!history.length && docs.length > 0 && (
          <div className="examples">
            {EXAMPLES.map((q) => (
              <button key={q} onClick={() => ask(q)} disabled={loading}>
                {q}
              </button>
            ))}
          </div>
        )}

        {history.map((r, i) => (
          <AnswerCard key={history.length - i} result={r} />
        ))}
      </main>
    </div>
  );
}
