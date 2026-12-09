import { useState } from "react";
import { useAuth } from "./AuthContext.jsx";

export default function AuthScreen({ configured }) {
  const { signIn, signUp } = useAuth();
  const [mode, setMode] = useState("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  async function submit(event) {
    event.preventDefault();
    if (!configured || busy) return;

    setBusy(true);
    setError("");
    setNotice("");
    try {
      if (mode === "register") {
        const { data, error: authError } = await signUp(email.trim(), password);
        if (authError) throw authError;
        if (!data.session) {
          setNotice("Check your email to confirm your account, then sign in.");
        }
      } else {
        const { error: authError } = await signIn(email.trim(), password);
        if (authError) throw authError;
      }
      setPassword("");
    } catch (authError) {
      setError(authError.message || "Authentication failed. Please try again.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="auth-shell">
      <section className="auth-card">
        <div className="auth-brand"><span className="logo">◆</span> EvidenceRAG</div>
        <p className="auth-tagline">answers grounded in your research papers</p>

        {!configured ? (
          <div className="auth-config-message" role="status">
            <h1>Authentication needs setup</h1>
            <p>Set <code>VITE_SUPABASE_URL</code> and <code>VITE_SUPABASE_PUBLISHABLE_KEY</code> in <code>frontend/.env</code>, then restart Vite.</p>
          </div>
        ) : (
          <>
            <h1>{mode === "login" ? "Welcome back" : "Create your account"}</h1>
            <p className="auth-description">{mode === "login" ? "Sign in to continue to EvidenceRAG." : "Register with your email to get started."}</p>
            <form className="auth-form" onSubmit={submit}>
              <label htmlFor="auth-email">Email</label>
              <input
                id="auth-email"
                type="email"
                autoComplete="email"
                required
                value={email}
                onChange={(event) => setEmail(event.target.value)}
              />
              <label htmlFor="auth-password">Password</label>
              <input
                id="auth-password"
                type="password"
                autoComplete={mode === "login" ? "current-password" : "new-password"}
                minLength={8}
                required
                value={password}
                onChange={(event) => setPassword(event.target.value)}
              />
              {error && <div className="error" role="alert">{error}</div>}
              {notice && <div className="auth-notice" role="status">{notice}</div>}
              <button className="auth-submit" type="submit" disabled={busy}>
                {busy ? "Please wait…" : mode === "login" ? "Sign in" : "Create account"}
              </button>
            </form>
            <p className="auth-switch">
              {mode === "login" ? "New to EvidenceRAG?" : "Already have an account?"}{" "}
              <button
                type="button"
                onClick={() => {
                  setMode(mode === "login" ? "register" : "login");
                  setError("");
                  setNotice("");
                }}
              >
                {mode === "login" ? "Create account" : "Sign in"}
              </button>
            </p>
          </>
        )}
      </section>
    </main>
  );
}
