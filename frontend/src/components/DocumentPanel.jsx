import { useRef, useState } from "react";
import { api } from "../api.js";

export default function DocumentPanel({ docs, selected, setSelected, onChange, disabled = false }) {
  const input = useRef(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");
  const [drag, setDrag] = useState(false);

  async function upload(files) {
    const pdfs = [...files].filter((f) => f.name.toLowerCase().endsWith(".pdf"));
    if (!pdfs.length) return setMsg("Only PDF files are supported.");
    setBusy(true);
    setMsg(`Indexing ${pdfs.length} file(s)…`);
    try {
      const out = await api.upload(pdfs);
      setMsg(`Indexed ${out.map((d) => `${d.doc_name} (${d.chunks} chunks)`).join(", ")}`);
      await onChange();
    } catch (e) {
      setMsg(e.message);
    } finally {
      setBusy(false);
      if (input.current) input.current.value = "";
    }
  }

  async function remove(id) {
    if (!confirm("Remove this document from the index?")) return;
    setBusy(true);
    try {
      await api.deleteDocument(id);
      await onChange();
      setMsg("Document removed.");
    } catch (e) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  }

  const toggle = (id) =>
    setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]));

  if (disabled) {
    return (
      <aside className="sidebar">
        <h3>Documents</h3>
        <div className="access-pending">
          <strong>Private indexing is coming</strong>
          <p>Uploads and document access stay disabled until each account has an isolated index.</p>
        </div>
      </aside>
    );
  }

  return (
    <aside className="sidebar">
      <div
        className={`dropzone ${drag ? "drag" : ""} ${busy ? "busy" : ""}`}
        onClick={() => !busy && input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          upload(e.dataTransfer.files);
        }}
      >
        <strong>{busy ? "Indexing…" : "Upload PDFs"}</strong>
        <span>drag & drop or click</span>
        <input ref={input} type="file" accept="application/pdf" multiple hidden onChange={(e) => upload(e.target.files)} />
      </div>
      {msg && <p className="note">{msg}</p>}

      <h3>Documents ({docs.length})</h3>
      {!docs.length && <p className="muted">No documents indexed yet.</p>}
      <ul className="doclist">
        {docs.map((d) => (
          <li key={d.doc_id} className={selected.includes(d.doc_id) ? "sel" : ""}>
            <label>
              <input type="checkbox" checked={selected.includes(d.doc_id)} onChange={() => toggle(d.doc_id)} />
              <span className="docname" title={d.doc_name}>{d.doc_name}</span>
            </label>
            <span className="meta">
              {d.pages != null && d.chunks != null ? `${d.pages} pages · ${d.chunks} chunks` : d.status}
              <button className="link danger" onClick={() => remove(d.doc_id)}>remove</button>
            </span>
          </li>
        ))}
      </ul>
      {docs.length > 0 && <p className="muted small">Tick documents to limit the search; leave all unticked to search everything.</p>}
    </aside>
  );
}
