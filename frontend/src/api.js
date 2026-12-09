import { supabase } from "./supabaseClient.js";

const BASE = import.meta.env.VITE_API_URL || "";

async function request(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (supabase) {
    const { data, error } = await supabase.auth.getSession();
    if (error) throw new Error("Could not retrieve the current sign-in session.");
    if (data.session?.access_token) {
      headers.set("Authorization", `Bearer ${data.session.access_token}`);
    }
  }
  const res = await fetch(`${BASE}${path}`, { ...options, headers });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(body.detail) ? body.detail.map((d) => d.msg).join(", ") : body.detail;
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return body;
}

export const api = {
  health: () => request("/api/health"),
  listDocuments: () => request("/api/documents"),
  deleteDocument: (id) => request(`/api/documents/${id}`, { method: "DELETE" }),
  upload: (files) => {
    const form = new FormData();
    [...files].forEach((f) => form.append("files", f));
    return request("/api/documents", { method: "POST", body: form });
  },
  ask: (question, docIds, topK) =>
    request("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, doc_ids: docIds?.length ? docIds : null, top_k: topK || null }),
    }),
};
