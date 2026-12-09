import { useEffect, useState } from "react";
import { api } from "./api.js";
import { useAuth } from "./AuthContext.jsx";
import AuthScreen from "./AuthScreen.jsx";
import DocumentPanel from "./components/DocumentPanel.jsx";

export default function App() {
  const { configured, session, loading: authLoading, signOut } = useAuth();
  const [health, setHealth] = useState(null);

  useEffect(() => {
    let active = true;
    api.health().then((result) => {
      if (active) setHealth(result);
    }).catch(() => {
      if (active) setHealth(null);
    });
    return () => { active = false; };
  }, []);

  if (!configured) return <AuthScreen configured={false} />;
  if (authLoading) {
    return <main className="auth-shell"><div className="auth-card" role="status">Loading secure session…</div></main>;
  }
  if (!session) return <AuthScreen configured />;

  async function logout() {
    await signOut();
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

      <DocumentPanel docs={[]} selected={[]} setSelected={() => {}} disabled />

      <main className="main">
        <section className="card access-notice">
          <h2>Private workspace ready</h2>
          <p>You are signed in. Document upload, listing, deletion, and question answering are paused until each user's data is isolated.</p>
          <span className="badge warn">Personal document access is not enabled yet</span>
        </section>
        <form className="ask" onSubmit={(event) => event.preventDefault()}>
          <textarea placeholder="Document questions will be available when private indexing is ready" disabled rows={2} />
          <button type="submit" disabled>Ask</button>
        </form>
        <div className="scope">Your documents and questions will be private to your account once owner-scoped storage is implemented.</div>
      </main>
    </div>
  );
}
