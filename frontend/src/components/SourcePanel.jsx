import { useEffect, useRef } from "react";
import { api } from "../api.js";

// PDF text keeps the original line breaks; reflow single newlines for reading (display only).
const reflow = (s) => s.replace(/([a-z])-\n([a-z])/g, "$1-$2").replace(/([^\n])\n(?!\n)/g, "$1 ");

function highlight(rawText, rawQuotes) {
  const text = reflow(rawText);
  const quotes = (rawQuotes || []).map(reflow);
  // Mark each quoted sentence inside the chunk text (whitespace-insensitive).
  const norm = (s) => s.replace(/\s+/g, " ").trim();
  let parts = [{ t: text, mark: false }];
  for (const q of quotes) {
    const words = norm(q).split(" ").map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    const re = new RegExp(words.join("\\s+"));
    parts = parts.flatMap((p) => {
      if (p.mark) return [p];
      const m = p.t.match(re);
      if (!m) return [p];
      return [{ t: p.t.slice(0, m.index), mark: false }, { t: m[0], mark: true }, { t: p.t.slice(m.index + m[0].length), mark: false }];
    });
  }
  return parts.map((p, i) => (p.mark ? <mark key={i}>{p.t}</mark> : <span key={i}>{p.t}</span>));
}

export default function SourcePanel({ citation: c, onClose }) {
  const closeRef = useRef(null);
  useEffect(() => {
    if (!c) return;
    closeRef.current?.focus();
    const onKey = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [c, onClose]);
  if (!c) return null;
  const pages = c.page_label || (c.page_start ? (c.page_end && c.page_end !== c.page_start ? `Pages ${c.page_start}–${c.page_end}` : `Page ${c.page_start}`) : "No page numbers in this file");
  return (
    <aside className="source-panel" aria-label="Source">
      <div className="source-head">
        <span className="cite static">{c.n}</span>
        <div className="source-title">
          <strong>{c.filename}</strong>
          <span>{pages}{c.section ? ` · ${c.section}` : ""}</span>
        </div>
        <button ref={closeRef} className="icon-btn" onClick={onClose} aria-label="Close source">×</button>
      </div>
      {["jpg", "jpeg", "webp", "png", "bmp"].includes(c.file_type) && (
        <img className="source-image" src={api.fileUrl(c.document_id)} alt={c.filename} />
      )}
      {c.ocr && (
        <p className="ocr-note" role="note">
          This text was read from an image by OCR{c.ocr_confidence != null ? ` (confidence ${Math.round(c.ocr_confidence * 100)}%)` : ""}.
          Recognition errors are possible, so check numbers and names against the original.
        </p>
      )}
      <div className="source-body">{highlight(c.text, c.quotes)}</div>
      <dl className="kv small">
        <dt>Chunk</dt><dd><code>{c.chunk_id}</code> (position {c.position})</dd>
        {c.group_label && <><dt>Group</dt><dd>{c.group_label}</dd></>}
        {c.char_start != null && <><dt>Offsets</dt><dd>characters {c.char_start}–{c.char_end}</dd></>}
        {c.role && <><dt>Supports</dt><dd>{c.role}</dd></>}
        {c.retrieval_reason && <><dt>Found by</dt><dd>{c.retrieval_reason}</dd></>}
      </dl>
      <a className="open-doc" target="_blank" rel="noreferrer"
        href={api.fileUrl(c.document_id) + (c.file_type === "pdf" && c.page_start ? `#page=${c.page_start}` : "")}>
        Open document{c.file_type === "pdf" && c.page_start ? ` at page ${c.page_start}` : ""}
      </a>
    </aside>
  );
}
