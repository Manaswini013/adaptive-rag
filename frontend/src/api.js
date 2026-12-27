// Thin wrapper around the FastAPI backend. All requests go to /api (proxied by Vite).
async function request(path, options = {}) {
  const res = await fetch(`/api${path}`, options);
  let body = null;
  try { body = await res.json(); } catch { /* empty body */ }
  if (!res.ok) {
    const detail = body?.detail;
    const msg = typeof detail === "string" ? detail : Array.isArray(detail) ? detail.map(d => d.msg).join("; ") : `Request failed (${res.status})`;
    throw new Error(msg);
  }
  return body;
}
// Everything the backend can read. Kept in one place so the file pickers and the hints always agree.
export const ACCEPT = ".pdf,.txt,.md,.markdown,.docx,.pptx,.xlsx,.xls,.csv,.png,.jpg,.jpeg,.bmp,.tif,.tiff,.webp";
export const FORMATS_HINT = "PDF (including scans), Word, PowerPoint, Excel, CSV, text, Markdown or images";
const json = (method, data, signal) => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(data), signal });

export const api = {
  health: () => request("/health"),
  capabilities: () => request("/capabilities"),
  searchMemory: (query, document_ids) => request("/memory/search", json("POST", { query, document_ids })),
  saveContext: (id, saved) => request("/messages/" + id + "/memory", json("POST", { saved })),
  rate: (id, vote) => request("/messages/" + id + "/feedback", json("POST", { vote })),
  clearRatings: () => request("/feedback", { method: "DELETE" }),
  chat: (payload, signal) => request("/chat", json("POST", payload, signal)),
  fallbackChoice: (mid, data, signal) => request(`/messages/${mid}/fallback`, json("POST", data, signal)),
  conversations: () => request("/conversations"),
  conversation: (id) => request(`/conversations/${id}`),
  renameConversation: (id, title) => request(`/conversations/${id}`, json("PATCH", { title })),
  deleteConversation: (id) => request(`/conversations/${id}`, { method: "DELETE" }),
  documents: () => request("/documents"),
  upload: (files) => {
    const fd = new FormData();
    [...files].forEach((f) => fd.append("files", f));
    // Index in the background so a scanned 50-page PDF does not block the page; the UI polls for progress.
    return request("/documents?wait=false", { method: "POST", body: fd });
  },
  deleteDocument: (id) => request(`/documents/${id}`, { method: "DELETE" }),
  retryDocument: (id) => request(`/documents/${id}/retry`, { method: "POST" }),
  validate: (id) => request(`/documents/${id}/validate`),
  chunks: (id, offset = 0, limit = 20) => request(`/documents/${id}/chunks?offset=${offset}&limit=${limit}`),
  groups: (id) => request(`/documents/${id}/groups`),
  stats: () => request("/index/stats"),
  evaluation: () => request("/evaluation"),
  metrics: () => request("/metrics"),
  figureUrl: (id, page, index) => "/api/documents/" + encodeURIComponent(id) + "/figures/" + page + "/" + index,
  fileUrl: (id) => `/api/documents/${id}/file`,
};
