import {Icon} from "./Art.jsx";
import { Fragment, useEffect, useRef, useState } from "react";
import { ACCEPT, FORMATS_HINT, api } from "../api.js";

const UNIT = { page: "pages", slide: "slides", sheet: "sheets", image: "image" };
const progressText = (p) => !p ? "" : `${{ ocr: "OCR page", embedding: "embedding", sheets: "sheet", slides: "slide", reading: "reading" }[p.stage] || p.stage}${p.total ? ` ${p.current}/${p.total}` : ""}`;
const STATUS = { indexed: "Indexed", partial: "Partly indexed", failed: "Failed", indexing: "Indexing", pending: "Waiting", needs_reembedding: "Needs re-embedding" };

function DocDetail({ doc }) {
  const [chunks, setChunks] = useState(null);
  const [groups, setGroups] = useState([]);
  const [report, setReport] = useState(null);
  const [offset, setOffset] = useState(0);
  useEffect(() => {
    api.chunks(doc.id, offset, 10).then(setChunks);
  }, [doc.id, offset]);
  useEffect(() => {
    api.groups(doc.id).then((r) => setGroups(r.groups));
    api.validate(doc.id).then(setReport).catch(() => {});
  }, [doc.id]);
  const label = Object.fromEntries(groups.map((g) => [g.id, g.label]));
  return (
    <div className="doc-detail">
      {report && (
        <p className={report.ok ? "integrity ok" : "integrity warn"}>
          {report.ok ? "Integrity check passed: " : "Integrity check found issues: "}
          {report.indexed_chunks}/{report.total_chunks} chunks indexed, {report.groups} groups
          {report.issues.length > 0 && `, ${report.issues.length} issue${report.issues.length > 1 ? "s" : ""} (${[...new Set(report.issues.map((i) => i.type))].join(", ")})`}.
        </p>
      )}
      {chunks?.chunks.map((c) => (
        <div key={c.id} className={`chunk ${c.index_status !== "indexed" ? "bad" : ""}`}>
          <div className="chunk-meta">
            <span>#{c.position}</span>
            {c.page_start && <span>p. {c.page_start}{c.page_end !== c.page_start ? `–${c.page_end}` : ""}</span>}
            <span>{label[c.group_id] || c.group_id}</span>
            {c.index_status !== "indexed" && <span className="status-bad">{c.index_status}{c.error ? `: ${c.error}` : ""}</span>}
          </div>
          <p>{c.preview}{c.length > 400 ? "…" : ""}</p>
        </div>
      ))}
      {chunks && chunks.total > 10 && (
        <div className="pager">
          <button disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 10))}>Previous</button>
          <span>{offset + 1}–{Math.min(offset + 10, chunks.total)} of {chunks.total}</span>
          <button disabled={offset + 10 >= chunks.total} onClick={() => setOffset(offset + 10)}>Next</button>
        </div>
      )}
    </div>
  );
}

export default function Library({ documents, refresh, caps }) {
  const [open, setOpen] = useState(null);
  const [busy, setBusy] = useState("");
  const [msg, setMsg] = useState("");
  const [stats, setStats] = useState(null);
  const fileRef = useRef(null);
  useEffect(() => { api.stats().then(setStats).catch(() => {}); }, [documents]);

  const act = async (label, fn) => {
    setBusy(label); setMsg("");
    try { await fn(); await refresh(); } catch (e) { setMsg(e.message); } finally { setBusy(""); }
  };

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Documents</h1>
          {stats && documents.length>0 && <p className="muted">{stats.indexed_chunks} of {stats.total_chunks} chunks indexed in {stats.groups} groups, {stats.graph.entities} entities, {stats.graph.relations} relationships. Embeddings: {stats.embedding.model_id}{stats.embedding.is_fallback ? " (fallback)" : ""}.</p>}
        </div>
        <button className="primary" onClick={() => fileRef.current?.click()} disabled={!!busy}><Icon name="upload" size={17}/>Upload documents</button>
        <input ref={fileRef} type="file" multiple accept={ACCEPT} hidden
          onChange={(e) => { const f = e.target.files; act("upload", async () => {
            const r = await api.upload(f);
            const bad = r.results.filter((x) => !x.ok);
            if (bad.length) setMsg(bad.map((x) => `${x.filename}: ${x.error}`).join("; "));
          }); e.target.value = ""; }} />
      </div>
      {busy === "upload" && <div className="banner" role="status">Uploading…</div>}
      {caps && !caps.formats.scanned_pdf && (
        <div className="banner" role="status">Scanned PDFs and images need OCR. Run <code>pip install rapidocr-onnxruntime pypdfium2</code> in the backend environment, then restart it.</div>
      )}
      {msg && <div className="banner error" role="alert">{msg}</div>}
      {documents.length === 0 ? (
        <div className="empty small"><Icon name="docs" size={32}/><h2>Add your first document</h2><p>Upload {FORMATS_HINT} to search them.</p></div>
      ) : (
        <div className="table-scroll"><table className="docs">
          <thead><tr><th>Name</th><th>Status</th><th>Length</th><th>Chunks</th><th>Groups</th><th>Failed</th><th /></tr></thead>
          <tbody>
            {documents.map((d) => (
              <Fragment key={d.id}>
                <tr>
                  <td><button className="link" onClick={() => setOpen(open === d.id ? null : d.id)} aria-expanded={open === d.id}>{d.filename}</button></td>
                  <td>
                    <span className={`status ${d.status}`}>{STATUS[d.status] || d.status}</span>
                    {d.progress && <span className="muted small"> {progressText(d.progress)}</span>}
                    {d.ocr_pages > 0 && <span className="badge" title={`Text on ${d.ocr_pages} page(s) was read with OCR${d.ocr_confidence != null ? `, average confidence ${Math.round(d.ocr_confidence * 100)}%` : ""}. Check important answers against the original.`}>OCR · {d.ocr_pages}</span>}
                    {d.error && <div className="muted small">{d.error}</div>}
                    {d.warnings?.length > 0 && <details className="muted small"><summary>{d.warnings.length} note{d.warnings.length > 1 ? "s" : ""}</summary>{d.warnings.map((w, i) => <div key={i}>{w}</div>)}</details>}
                  </td>
                  <td>{d.page_count ? `${d.page_count} ${UNIT[d.page_unit] || "pages"}` : "–"}</td><td>{d.chunk_count}</td><td>{d.group_count}</td>
                  <td>{d.failed_chunks + d.stale_chunks || 0}</td>
                  <td className="row-actions">
                    {(d.failed_chunks > 0 || d.stale_chunks > 0 || d.status === "failed") &&
                      <button onClick={() => act(d.id, () => api.retryDocument(d.id))} disabled={!!busy}>Retry</button>}
                    <a href={api.fileUrl(d.id)} target="_blank" rel="noreferrer">Open</a>
                    <button className="danger" disabled={!!busy}
                      onClick={() => confirm(`Delete ${d.filename} and its index?`) && act(d.id, () => api.deleteDocument(d.id))}>Delete</button>
                  </td>
                </tr>
                {open === d.id && <tr><td colSpan={7}><DocDetail doc={d} /></td></tr>}
              </Fragment>
            ))}
          </tbody>
        </table></div>
      )}
    </div>
  );
}
