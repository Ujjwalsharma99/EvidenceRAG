import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api.js";
import { useAuth } from "./AuthContext.jsx";
import AuthScreen from "./AuthScreen.jsx";
import AnswerCard from "./components/AnswerCard.jsx";
import DocumentPanel from "./components/DocumentPanel.jsx";

export default function App() {
  const { configured, session, loading: authLoading, signOut } = useAuth();
  const [health, setHealth] = useState(null);
  const [docs, setDocs] = useState([]);
  const [selected, setSelected] = useState([]);
  const [question, setQuestion] = useState("");
  const [questionOwner, setQuestionOwner] = useState(null);
  const [answer, setAnswer] = useState(null);
  const [answerOwner, setAnswerOwner] = useState(null);
  const [docsOwner, setDocsOwner] = useState(null);
  const [selectedOwner, setSelectedOwner] = useState(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const userId = session?.user?.id ?? null;
  const currentUser = useRef(userId);
  currentUser.current = userId;

  const refreshDocuments = useCallback(async () => {
    const next = await api.listDocuments();
    if (currentUser.current !== userId) return;
    setDocs(next);
    setDocsOwner(userId);
    setSelected((current) => current.filter((id) => next.some((doc) => doc.doc_id === id)));
    setSelectedOwner(userId);
  }, [userId]);

  useEffect(() => {
    let active = true;
    api.health().then((result) => {
      if (active) setHealth(result);
    }).catch(() => {
      if (active) setHealth(null);
    });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    let active = true;
    setDocs([]);
    setDocsOwner(null);
    setSelected([]);
    setSelectedOwner(userId);
    setAnswer(null);
    setAnswerOwner(null);
    setQuestion("");
    setQuestionOwner(userId);
    setBusy(false);
    setMessage("");
    if (!userId) {
      return undefined;
    }
    api.listDocuments().then((next) => {
      if (active && currentUser.current === userId) {
        setDocs(next);
        setDocsOwner(userId);
      }
    }).catch((error) => {
      if (active && currentUser.current === userId) setMessage(error.message);
    });
    return () => { active = false; };
  }, [userId]);

  if (!configured) return <AuthScreen configured={false} />;
  if (authLoading) {
    return <main className="auth-shell"><div className="auth-card" role="status">Loading secure session…</div></main>;
  }
  if (!session) return <AuthScreen configured />;

  async function logout() {
    await signOut();
  }

  async function ask(event) {
    event.preventDefault();
    const questionText = questionOwner === userId ? question.trim() : "";
    if (!questionText || busy) return;
    setBusy(true);
    setMessage("");
    const requestUser = userId;
    try {
      const result = await api.ask(questionText, selectedOwner === userId ? selected : [], 6);
      if (currentUser.current === requestUser) {
        setAnswer(result);
        setAnswerOwner(requestUser);
      }
    } catch (error) {
      if (currentUser.current === requestUser) setMessage(error.message);
    } finally {
      setBusy(false);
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
        <div className="account-controls">
          <span title={session.user.email}>{session.user.email}</span>
          <button type="button" className="link" onClick={logout}>Sign out</button>
        </div>
      </header>

      <DocumentPanel key={userId} docs={docsOwner === userId ? docs : []} selected={selectedOwner === userId ? selected : []} setSelected={setSelected} onChange={refreshDocuments} />

      <main className="main">
        <section className="card access-notice">
          <h2>Your private workspace</h2>
          <p>Uploaded PDFs and answers are scoped to your signed-in account.</p>
        </section>
        <form className="ask" onSubmit={ask}>
          <textarea value={questionOwner === userId ? question : ""} onChange={(event) => { setQuestion(event.target.value); setQuestionOwner(userId); }} placeholder="Ask a question about your PDFs…" rows={2} />
          <button type="submit" disabled={busy || !(questionOwner === userId && question.trim())}>{busy ? "Searching…" : "Ask"}</button>
        </form>
        {message && <p className="note" role="alert">{message}</p>}
        {answer && answerOwner === userId && <AnswerCard result={answer} />}
        <div className="scope">Only your uploaded, ready documents are searched. Choose documents in the sidebar to narrow retrieval.</div>
      </main>
    </div>
  );
}
