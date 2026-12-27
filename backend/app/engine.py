"""RAGEngine: owns storage, indexing (incremental, reusing compatible chunks and
embeddings), legacy migration, and the question-answering pipeline."""
from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from .bm25_index import BM25Index
from .chunking import build_chunk_records
from .config import Settings
from .db import Database
from .embeddings import get_embedder, embedder_status
from .decompose import decompose
from .evidence import extractive_answer, raw_duplicate_rate
from .qa_modes import AnswerModes
from .question_types import classify_question, overview_kind
from .graph import EntityGraph
from .ingestion import IngestionError, extract, safe_filename, sha256, validate_upload
from .integrity import validate_document_chunks
from .retrieval import Retriever
from .rerank import Reranker
from .router import AdaptiveRouter
from .shortcuts import lookup as shortcut_lookup
from . import conflicts, ollama_fallback, recall, discovery, formulas, study, passages, question_focus, reference_notes
from .vector_index import VectorIndex
from .numeric import explicit_change

log = logging.getLogger(__name__)

ABSTAIN_MESSAGE = "I couldn't find enough supporting evidence in your uploaded documents."
CHUNK_FIELDS = ["id", "document_id", "filename", "position", "text", "page_start", "page_end", "section",
                "char_start", "char_end", "group_id", "prev_id", "next_id", "embedding_model", "index_status", "error"]


class RAGEngine(AnswerModes):
    def __init__(self, settings: Settings):
        self.settings = settings
        settings.ensure_dirs()
        self.db = Database(settings.sqlite_path)
        self.embedder = get_embedder(settings.embedding_model, settings.allow_fallback_embedder)
        self.model_id = self.embedder.model_id
        self.vectors = VectorIndex(settings.chroma_dir, settings.collection_name, self.model_id)
        self.bm25 = BM25Index()
        self.graph = EntityGraph(self.db)
        self.reranker = Reranker(settings, self.idf)
        self.parents = passages.Library(self)
        self.retriever = Retriever(self)
        self.router = AdaptiveRouter(self)
        self._index_lock = threading.Lock()
        self._upload_lock = threading.Lock()
        self._progress: dict[str, dict] = {}
        self._limit_threads()
        self._text_cache: dict[str, str] = {}
        self._query_cache: dict[str, list[float]] = {}
        self._entity_cache: dict = {}
        self._mark_incompatible_chunks()
        self._recover_interrupted()

    def _limit_threads(self) -> None:
        """Keep a basic laptop responsive: cap PyTorch's CPU threads (0 = leave to PyTorch)."""
        n = self.settings.torch_threads
        if n > 0:
            try:
                import torch
                torch.set_num_threads(n)
            except Exception:
                pass

    def _recover_interrupted(self) -> None:
        """A server stop during indexing leaves documents in 'pending'/'indexing'. Mark them so the UI shows a
        Retry button instead of an endless spinner."""
        self.db.execute("UPDATE documents SET status='failed', error='Indexing was interrupted (the server stopped). "
                        "Click Retry.' WHERE status IN ('pending','indexing')")

    # ------------------------------------------------------------------ caches
    def corpus_version(self) -> str:
        return self.db.get_meta("corpus_version", "0")

    def bump_version(self) -> None:
        self.db.set_meta("corpus_version", str(time.time_ns()))
        self._text_cache.clear()
        self.parents.clear()
        self._entity_cache.clear()

    def ensure_bm25(self) -> None:
        self.bm25.ensure(self.corpus_version(), self.db.all_indexed_chunks)

    def ensure_graph(self) -> None:
        self.graph.ensure(self.corpus_version())

    def idf(self, term: str) -> float:
        self.ensure_bm25()
        return self.bm25.idf(term)

    def entities_of(self, text: str) -> set[str]:
        key = (self.corpus_version(), text)
        hit = self._entity_cache.get(key)
        if hit is None:
            self.ensure_graph()
            if len(self._entity_cache) > 5000:
                self._entity_cache.clear()
            hit = self._entity_cache[key] = set(self.graph.entities_in_text(text))
        return hit

    def embed_query(self, query: str) -> list[float]:
        vec = self._query_cache.get(query)
        if vec is None:
            if len(self._query_cache) > 512:
                self._query_cache.clear()
            vec = self.embedder.embed([query])[0]
            self._query_cache[query] = vec
        return vec

    def full_texts(self, doc_ids) -> dict[str, str]:
        out = {}
        for d in set(doc_ids):
            if d not in self._text_cache:
                row = self.db.one("SELECT full_text FROM documents WHERE id=?", (d,))
                if row and row["full_text"] is not None:
                    self._text_cache[d] = row["full_text"]
            text = self._text_cache.get(d)
            if text is not None:
                out[d] = text
        return out

    def group_chunks(self, group_id: str) -> list[dict]:
        return self.db.query("SELECT * FROM chunks WHERE group_id=? ORDER BY position", (group_id,))

    # ------------------------------------------------------------------ compatibility
    def _mark_incompatible_chunks(self) -> None:
        """Chunks embedded with a different model are kept (text, groups, citations) but
        marked 'stale' so they are re-embedded on retry instead of being deleted."""
        cur = self.db.execute("UPDATE chunks SET index_status='stale' WHERE index_status='indexed' "
                              "AND embedding_model IS NOT NULL AND embedding_model != ?", (self.model_id,))
        if cur.rowcount:
            log.warning("%d chunks were embedded with another model and are marked stale", cur.rowcount)
            self.db.execute("UPDATE documents SET status='needs_reembedding' WHERE id IN "
                            "(SELECT DISTINCT document_id FROM chunks WHERE index_status='stale')")
            self.bump_version()

    # ------------------------------------------------------------------ documents
    def add_document(self, filename: str, data: bytes, defer: bool = False) -> dict:
        """defer=True stores the file and returns immediately with status 'pending'; the caller then runs
        index_document(doc_id) in the background (used for slow OCR uploads)."""
        name = safe_filename(filename)
        ext = validate_upload(name, data, self.settings.allowed_extensions, self.settings.max_upload_mb)
        digest = sha256(data)
        with self._upload_lock:
            existing = self.db.one("SELECT * FROM documents WHERE sha256=?", (digest,))
            if existing:
                return {"document": self.document_summary(existing["id"]), "duplicate": True}
            doc_id = digest[:16]  # stable: same bytes -> same id
            stored = self.settings.uploads_dir / f"{doc_id}{ext}"
            stored.write_bytes(data)
            self.db.execute("INSERT INTO documents(id,filename,stored_path,sha256,file_type,status,created_at) "
                            "VALUES(?,?,?,?,?,?,?)", (doc_id, name, stored.name, digest, ext.lstrip("."), "pending", time.time()))
        if not defer:
            self.index_document(doc_id)
        return {"document": self.document_summary(doc_id), "duplicate": False}

    def index_document(self, doc_id: str) -> dict:
        with self._index_lock:
            t0 = time.perf_counter()
            doc = self.db.one("SELECT * FROM documents WHERE id=?", (doc_id,))
            if not doc:
                raise KeyError(doc_id)
            self.db.execute("UPDATE documents SET status='indexing', error=NULL WHERE id=?", (doc_id,))
            self.bump_version()
            self._progress[doc_id] = {"stage": "reading", "current": 0, "total": 0}

            def on_progress(stage: str, current: int, total: int) -> None:
                self._progress[doc_id] = {"stage": stage, "current": current, "total": total}
            try:
                path = self.settings.uploads_dir / Path(doc["stored_path"]).name
                extracted = extract(path.read_bytes(), "." + doc["file_type"], self.settings, on_progress)
                chunks, groups = build_chunk_records(doc_id, doc["filename"], extracted, self.settings.chunk_size,
                                                     self.settings.chunk_overlap, self.settings.max_chunks_per_group,
                                                     self.model_id)
            except (IngestionError, OSError, ValueError) as exc:
                self._progress.pop(doc_id, None)
                self.db.execute("UPDATE documents SET status='failed', error=? WHERE id=?", (str(exc)[:300], doc_id))
                self.db.log_failure(doc_id, None, "extract", str(exc))
                raise IngestionError(str(exc)) from exc

            # Reuse: an existing chunk with the same id and text keeps its embedding.
            old = {c["id"]: c for c in self.db.chunks_for_document(doc_id)}
            stored_ids = self.vectors.existing_ids(list(old)) if old else set()
            for c in chunks:
                prev = old.get(c["id"])
                if prev and c["id"] in stored_ids and prev["text"] == c["text"] and prev["index_status"] == "indexed" \
                        and prev["embedding_model"] == self.model_id:
                    c["index_status"] = "indexed"
            new_ids = {c["id"] for c in chunks}
            removed = [cid for cid in old if cid not in new_ids]
            if removed:
                self.vectors.delete_ids(removed)
                marks = ",".join("?" * len(removed))
                self.db.execute(f"DELETE FROM chunks WHERE id IN ({marks})", removed)
            self.db.execute("UPDATE documents SET full_text=?, page_count=?, char_count=?, embedding_model=?, "
                            "page_unit=?, ocr_pages=?, ocr_confidence=?, warnings=?, ocr_page_list=? WHERE id=?",
                            (extracted.text, extracted.page_count, len(extracted.text), self.model_id,
                             extracted.page_unit, len(extracted.ocr_pages), extracted.ocr_confidence,
                             json.dumps(extracted.warnings), json.dumps(extracted.ocr_pages), doc_id))
            self._save_groups(doc_id, groups)
            self.db.executemany(
                f"INSERT OR REPLACE INTO chunks({','.join(CHUNK_FIELDS)}) VALUES({','.join('?' * len(CHUNK_FIELDS))})",
                [[c.get(f) for f in CHUNK_FIELDS] for c in chunks])
            reused = sum(1 for c in chunks if c["index_status"] == "indexed")
            stats = self._embed_pending(doc_id)
            stats.update(self._finalize(doc_id, t0))
            stats["reused_embeddings"] = reused
            return stats

    def _save_groups(self, doc_id: str, groups: list[dict]) -> None:
        self.db.execute("DELETE FROM groups WHERE document_id=?", (doc_id,))
        self.db.executemany(
            "INSERT INTO groups(id,document_id,label,kind,first_position,last_position,chunk_count) VALUES(?,?,?,?,?,?,?)",
            [(g["id"], g["document_id"], g["label"], g["kind"], g["first_position"], g["last_position"], g["chunk_count"])
             for g in groups])

    def _embed_pending(self, doc_id: str) -> dict:
        batch = max(1, min(512, self.settings.embed_batch_size))
        pending = self.db.query("SELECT * FROM chunks WHERE document_id=? AND index_status IN ('pending','failed','stale') "
                                "ORDER BY position", (doc_id,))
        ok = failed = 0
        for i in range(0, len(pending), batch):
            part = pending[i:i + batch]
            self._progress[doc_id] = {"stage": "embedding", "current": min(i + batch, len(pending)), "total": len(pending)}
            try:
                self._embed_and_store(part)
                ok += len(part)
            except Exception as exc:  # retry one by one so one bad chunk does not fail the batch
                log.warning("Batch embedding failed (%s); retrying individually", type(exc).__name__)
                for c in part:
                    try:
                        self._embed_and_store([c])
                        ok += 1
                    except Exception as exc2:
                        failed += 1
                        msg = f"{type(exc2).__name__}: {exc2}"[:300]
                        self.db.execute("UPDATE chunks SET index_status='failed', error=? WHERE id=?", (msg, c["id"]))
                        self.db.log_failure(doc_id, c["id"], "embed", msg)
        return {"embedded": ok, "failed": failed}

    def _embed_and_store(self, chunks: list[dict]) -> None:
        vecs = self.embedder.embed([(c.get("section") or "") + "\n" + c["text"] for c in chunks])
        self.vectors.upsert([c["id"] for c in chunks], vecs, [
            {"document_id": c["document_id"], "filename": c["filename"], "position": c["position"],
             "group_id": c["group_id"], "page_start": c["page_start"], "page_end": c["page_end"],
             "section": c["section"], "embedding_model": self.model_id} for c in chunks])
        self.db.executemany("UPDATE chunks SET index_status='indexed', error=NULL, embedding_model=? WHERE id=?",
                            [(self.model_id, c["id"]) for c in chunks])

    def _finalize(self, doc_id: str, t0: float) -> dict:
        chunks = self.db.chunks_for_document(doc_id)
        self.graph.index_chunks([c for c in chunks if c["index_status"] == "indexed"])
        related = self.graph.related_groups()
        self.db.executemany("UPDATE groups SET related_group_ids=? WHERE id=?",
                            [(json.dumps(related.get(g["id"], [])), g["id"]) for g in self.db.query("SELECT id FROM groups")])
        failed = sum(1 for c in chunks if c["index_status"] != "indexed")
        status = "indexed" if failed == 0 else ("partial" if failed < len(chunks) else "failed")
        ms = (time.perf_counter() - t0) * 1000
        self.db.execute("UPDATE documents SET status=?, indexed_at=?, indexing_ms=? WHERE id=?",
                        (status, time.time(), ms, doc_id))
        self.bump_version()
        self._progress.pop(doc_id, None)
        return {"status": status, "chunks": len(chunks), "indexing_ms": round(ms, 1)}

    def retry_document(self, doc_id: str) -> dict:
        """Re-embed only failed/pending/stale chunks; successful chunks are untouched.
        A document that never produced chunks (e.g. extraction failed) is re-indexed."""
        if not self.db.chunks_for_document(doc_id):
            return self.index_document(doc_id)
        with self._index_lock:
            t0 = time.perf_counter()
            indexed = [r["id"] for r in self.db.chunks_for_document(doc_id) if r["index_status"] == "indexed"]
            missing = set(indexed) - self.vectors.existing_ids(indexed)
            if missing:
                self.db.executemany("UPDATE chunks SET index_status='pending' WHERE id=?", [(cid,) for cid in missing])
            stats = self._embed_pending(doc_id)
            stats.update(self._finalize(doc_id, t0))
            return stats

    def delete_document(self, doc_id: str) -> bool:
        with self._index_lock:
            doc = self.db.one("SELECT * FROM documents WHERE id=?", (doc_id,))
            if not doc:
                return False
            ids = [c["id"] for c in self.db.chunks_for_document(doc_id)]
            if ids:
                self.vectors.delete_ids(ids)
            self.db.execute("DELETE FROM entity_mentions WHERE document_id=?", (doc_id,))
            self.db.execute("DELETE FROM relations WHERE document_id=?", (doc_id,))
            self.db.execute("DELETE FROM chunks WHERE document_id=?", (doc_id,))
            self.db.execute("DELETE FROM groups WHERE document_id=?", (doc_id,))
            self.db.execute("DELETE FROM documents WHERE id=?", (doc_id,))
            if doc["stored_path"]:
                p = (self.settings.uploads_dir / Path(doc["stored_path"]).name).resolve()
                if p.parent == self.settings.uploads_dir.resolve() and p.exists():
                    p.unlink()
            self.bump_version()
            return True

    def document_summary(self, doc_id: str) -> dict:
        d = self.db.one("SELECT id,filename,file_type,page_count,char_count,status,error,created_at,indexed_at,"
                        "indexing_ms,embedding_model,page_unit,ocr_pages,ocr_confidence,warnings,ocr_page_list "
                        "FROM documents WHERE id=?", (doc_id,))
        if not d:
            raise KeyError(doc_id)
        d["page_unit"] = d.get("page_unit") or "page"
        d["ocr_pages"] = d.get("ocr_pages") or 0
        for key in ("warnings", "ocr_page_list"):
            try:
                d[key] = json.loads(d[key]) if d.get(key) else []
            except ValueError:
                d[key] = []
        d["progress"] = self._progress.get(doc_id)
        counts = self.db.one("SELECT COUNT(*) total, SUM(index_status='indexed') n_ok, "
                             "SUM(index_status='failed') n_failed, SUM(index_status='stale') n_stale "
                             "FROM chunks WHERE document_id=?", (doc_id,))
        d["chunk_count"] = counts["total"] or 0
        d["indexed_chunks"] = counts["n_ok"] or 0
        d["failed_chunks"] = counts["n_failed"] or 0
        d["stale_chunks"] = counts["n_stale"] or 0
        d["group_count"] = self.db.one("SELECT COUNT(*) n FROM groups WHERE document_id=?", (doc_id,))["n"]
        return d

    def list_documents(self) -> list[dict]:
        return [self.document_summary(r["id"]) for r in self.db.query("SELECT id FROM documents ORDER BY created_at DESC")]

    def validate(self, doc_id: str) -> dict:
        doc = self.db.one("SELECT * FROM documents WHERE id=?", (doc_id,))
        if not doc:
            raise KeyError(doc_id)
        chunks = self.db.chunks_for_document(doc_id)
        groups = self.db.query("SELECT * FROM groups WHERE document_id=?", (doc_id,))
        return validate_document_chunks(doc, chunks, groups, self.vectors.existing_ids([c["id"] for c in chunks]))

    def index_stats(self) -> dict:
        docs = self.db.one("SELECT COUNT(*) n, SUM(indexing_ms) ms FROM documents")
        c = self.db.one("SELECT COUNT(*) total, SUM(index_status='indexed') ok, SUM(index_status='failed') n_failed, "
                        "SUM(index_status='stale') n_stale FROM chunks")
        self.ensure_graph()
        return {"documents": docs["n"], "total_chunks": c["total"] or 0, "indexed_chunks": c["ok"] or 0,
                "failed_chunks": c["n_failed"] or 0, "stale_chunks": c["n_stale"] or 0,
                "groups": self.db.one("SELECT COUNT(*) n FROM groups")["n"],
                "vectors_in_collection": self.vectors.count(), "indexing_ms_total": round(docs["ms"] or 0, 1),
                "embedding": {**embedder_status(), "collection": self.vectors.name}, "graph": self.graph.stats()}

    # ------------------------------------------------------------------ legacy migration
    def migrate_legacy_collection(self, collection: str, assume_model: str | None = None) -> dict:
        """Import chunks from an older Chroma collection without deleting it.
        Embeddings are copied only when the old collection's model matches ours;
        otherwise chunks are imported as 'stale' and re-embedded on retry."""
        old = self.vectors.client.get_collection(collection)
        meta = old.metadata or {}
        old_model = assume_model or meta.get("embedding_model")
        compatible = old_model == self.model_id
        data = old.get(include=["documents", "metadatas", "embeddings"])
        by_doc: dict[str, list] = {}
        for i, cid in enumerate(data["ids"]):
            m = data["metadatas"][i] or {}
            src = m.get("document_id") or m.get("source") or m.get("filename") or "legacy"
            by_doc.setdefault(str(src), []).append((cid, data["documents"][i] or "", m,
                                                    data["embeddings"][i] if data["embeddings"] is not None else None))
        report = {"collection": collection, "old_model": old_model, "embeddings_reused": compatible, "documents": []}
        for src, items in by_doc.items():
            items.sort(key=lambda x: (x[2].get("position", x[2].get("chunk_index", 0)), x[0]))
            doc_id = sha256(("legacy:" + collection + ":" + src).encode())[:16]
            if self.db.one("SELECT id FROM documents WHERE id=?", (doc_id,)):
                report["documents"].append({"source": src, "skipped": "already migrated"})
                continue
            fname = safe_filename(Path(src).name)
            self.db.execute("INSERT INTO documents(id,filename,file_type,status,created_at,embedding_model) "
                            "VALUES(?,?,?,?,?,?)", (doc_id, fname, "legacy", "indexing", time.time(), self.model_id))
            rows, group_rows, gi, gstart = [], [], 0, 0
            for pos, (old_id, text, m, emb) in enumerate(items):
                cid = f"{doc_id}:{pos:05d}"
                prev_text = items[pos - 1][1] if pos else ""
                continues = pos > 0 and (prev_text.rstrip()[-1:] not in ".!?" or text[:1].islower()) and \
                    (m.get("section") == items[pos - 1][2].get("section"))
                if pos > 0 and (not continues or pos - gstart >= self.settings.max_chunks_per_group):
                    gi += 1
                    gstart = pos
                rows.append({"id": cid, "document_id": doc_id, "filename": fname, "position": pos, "text": text,
                             "page_start": m.get("page") or m.get("page_start"), "page_end": m.get("page") or m.get("page_end"),
                             "section": m.get("section"), "char_start": None, "char_end": None,
                             "group_id": f"{doc_id}:g{gi:03d}", "prev_id": f"{doc_id}:{pos - 1:05d}" if pos else None,
                             "next_id": f"{doc_id}:{pos + 1:05d}" if pos + 1 < len(items) else None,
                             "embedding_model": old_model if compatible else None,
                             "index_status": "pending", "error": None, "_emb": emb})
            for g in range(gi + 1):
                members = [r for r in rows if r["group_id"] == f"{doc_id}:g{g:03d}"]
                group_rows.append({"id": f"{doc_id}:g{g:03d}", "document_id": doc_id,
                                   "label": members[0]["section"] or f"Legacy passage group {g + 1}",
                                   "kind": "legacy-continuation", "first_position": members[0]["position"],
                                   "last_position": members[-1]["position"], "chunk_count": len(members)})
            self._save_groups(doc_id, group_rows)
            self.db.executemany(f"INSERT INTO chunks({','.join(CHUNK_FIELDS)}) VALUES({','.join('?' * len(CHUNK_FIELDS))})",
                                [[r.get(f) for f in CHUNK_FIELDS] for r in rows])
            if compatible:
                with_emb = [r for r in rows if r["_emb"] is not None]
                self.vectors.upsert([r["id"] for r in with_emb], [list(r["_emb"]) for r in with_emb],
                                    [{"document_id": doc_id, "filename": fname, "position": r["position"],
                                      "group_id": r["group_id"], "embedding_model": self.model_id} for r in with_emb])
                self.db.executemany("UPDATE chunks SET index_status='indexed', embedding_model=? WHERE id=?",
                                    [(self.model_id, r["id"]) for r in with_emb])
            stats = self._embed_pending(doc_id)  # embeds only chunks still pending
            stats.update(self._finalize(doc_id, time.perf_counter()))
            report["documents"].append({"source": src, "document_id": doc_id, "chunks": len(rows), **stats})
        return report

    # ------------------------------------------------------------------ conversations
    def new_conversation(self, title: str = "New chat") -> str:
        cid = uuid.uuid4().hex[:12]
        now = time.time()
        self.db.execute("INSERT INTO conversations(id,title,created_at,updated_at) VALUES(?,?,?,?)", (cid, title, now, now))
        return cid

    # ------------------------------------------------------------------ answering
    def answer(self, query: str, mode: str = "documents", document_ids: list[str] | None = None,
               broaden: bool = False, forced: str | None = None, allow_local_llm: bool = True,
               history: list[dict] | None = None, return_context: bool = False,
               local_only: bool = False, allow_ollama_fallback: bool = True) -> dict:
        if mode != "documents":
            raise ValueError("The retrieval engine accepts document queries only.")
        res = None
        if mode == "documents" and forced is None:
            numbered = question_focus.numbered(query)
            raw_query = query.strip()
            query = discovery.normalize(query)
            scope = set(document_ids) if document_ids else None
            explicit, query = passages.named_scope(self, query, scope)
            if explicit == []:
                res = discovery.unavailable(self, classify_question(query), "field_lookup",
                    "That filename isn't in the selected documents. Select the file or check its name.")
            elif explicit:
                document_ids = explicit
                scope = set(explicit)
            original_query = query
            if not numbered and explicit is None:
                query = question_focus.clarified(query,history)
            query = passages.resolve_reference(self, query, scope, history)
            profile = classify_question(query)
            intent = overview_kind(query)
            if intent and res is None:
                # Apply scope before local summarisation.
                selected = discovery.overview_scope(self, query, scope)
                if selected == []:
                    res = discovery.unavailable(self, profile, "summary", "Select or upload an indexed PDF first.")
                elif selected:
                    document_ids = selected
                    scope = set(selected)
            if res is None:
                # Decide whether the question identifies a target before any
                # retriever or optional rewriter can answer.
                prompt = question_focus.missing(query)
                if prompt:
                    source = question_focus.prior_ratio(query, history, scope, numbered)
                    if source:
                        res = study.previous_ratio(self, source, profile, history)
                    if res is None:
                        res = passages._clarify(self, profile, prompt)
                        if explicit is None:
                            pending = re.search(r"(?i)\b(ratio|formula)\b", query)
                            if pending:
                                res["details"]["pending_topic"] = pending[1].lower()
                else:
                    res = passages.ambiguous(self,query,profile,history)
            if res is None and not intent:
                res = conflicts.check(self, query, scope, profile)
            if res is None and not intent:
                res = study.focused_math(self,query,scope,profile)
            if res is None and not intent:
                res = reference_notes.lookup(self,query,scope,profile)
            if res is None:
                res = discovery.image_answer(self, query, scope, profile, broaden)
            if res is None and not intent:
                res = study.multipart(self, query, scope, profile, broaden)
            if res is None and not intent:
                res = study.lookup(self, query, scope, profile, broaden, history)
            if res is None:
                res = formulas.lookup(self, query, scope, profile, broaden)
        if res is None:
            res = self._answer(query, mode, document_ids, broaden, forced, allow_local_llm, history)
            if mode == "documents" and not forced and allow_local_llm and self.settings.local_llm_model:
                res = study.verified_retry(self, query, scope, profile, res)
        if mode == "documents" and forced is None and res["details"]["route"] not in {"clarify", "source_conflict"}:
            if explicit != [] and res["details"].get("route_attempted") != "multipart" and not res.get("error"):
                retry = passages.recover(self,query,scope,profile,history,res)
                if retry:
                    res = retry
            if query != original_query:
                res["details"]["resolved_query"] = query
            # Overview citations describe the span of a section and can
            # support more than the line selected for the highlight.
            if res["details"]["route"] != "summary":
                passages.narrow_citations(self, res["citations"])
            passages._state_from_response(res, query)
        if mode=="documents" and forced is None and query != raw_query and query:
            res["details"].setdefault("normalized_query", query)
        if res.get("abstained"):
            details = res["details"]
            details["verification"] = {"method": "No answer to verify", "grounding": None}
            details.pop("confidence", None)
            if details.get("route_attempted") == "abstain":
                details["route_attempted"] = next((s["stage"] for s in reversed(details.get("steps", []))
                                                   if s["stage"] not in {"stop", "abstain"}), None)
            if (mode == "documents" and forced is None and allow_local_llm and allow_ollama_fallback
                    and not local_only and not return_context and explicit is None and not intent
                    and query == original_query):
                ollama_fallback.offer(self, raw_query, scope, res)
        if not return_context:
            res.pop("context_text", None)
        return res
    
    def _answer(self, query, mode, document_ids, broaden, forced, allow_local_llm, history) -> dict:
        query = query.strip()
        docs = set(document_ids) if document_ids else None

        profile = classify_question(query)
        if not forced:
            shortcut = shortcut_lookup(self, query, docs, profile)
            if shortcut is not None:
                return shortcut
        # ---- question understanding (skipped for forced baselines so evaluation ablations stay comparable)
        legacy = forced is not None
        decomp = decompose(query, profile)
        if not legacy:
            if profile.type == "summarization":
                return self._summarize_answer(query, docs, profile, decomp, allow_local_llm)
            if profile.type == "comparative" and (decomp.kind == "comparison" or profile.compare_docs):
                res = self._compare_answer(query, docs, profile, decomp, broaden, allow_local_llm)
                if res is not None:
                    return res

        if not legacy and len(profile.sub_questions) >= 2:
            return self._multipart_answer(query, docs, profile, decomp, broaden, allow_local_llm)

        rr = self.router.route(query, docs, broaden=broaden, forced=forced,
                               profile=None if legacy else profile, decomp=None if legacy else decomp)

        details = {
            "mode": "documents", "route": rr.route, "features": rr.features,
            "question_type": profile.type, "question_profile": profile.public(),
            "decomposition": decomp.public(), "rerank": rr.rerank, "chain": rr.chain_log,
            "steps": [{"stage": st.stage, "reason": st.reason, "chunks": st.chunks, "latency_ms": st.latency_ms,
                       "score": st.sufficiency.get("score"), "sufficient": st.sufficiency.get("sufficient"), **st.extra}
                      for st in rr.steps],
            "sufficiency": rr.sufficiency, "retrieval_ms": rr.retrieval_ms, "generation_ms": 0.0,
            "chunks_retrieved": len(rr.evidence),
            "chunks_added_by_expansion": sum(1 for ev in rr.evidence if ev.source in ("neighbor", "group")),
            "expansion_log": rr.expansion_log[:20], "hops": rr.hops, "hop_count": max((h["hop"] for h in rr.hops), default=0),
            "rounds": sum(1 for st in rr.steps if st.stage not in ("direct", "stop")),
            "cost_units": rr.cost_units, "external_api_calls": 0, "estimated_cost_usd": 0.0,
            "duplicate_rate_raw": raw_duplicate_rate([ev.chunk for ev in rr.evidence]),
            "duplicate_rate_after_dedupe": rr.assembly.duplicate_rate if rr.assembly else 0.0,
            "context_chars": len(rr.assembly.text) if rr.assembly else 0,
            "embedding_model": self.model_id,
            "verification": {"method": "verbatim sentences from the documents", "grounding": 1.0},
            "missing_information": [],
        }
        if rr.chain_log:
            details["hop_count"] = max(details["hop_count"], max(x["hop"] for x in rr.chain_log))
        context_text = rr.assembly.text if rr.assembly else ""

        def abstain(missing: list[str] | None = None) -> dict:
            details["route"] = "abstain"
            details["route_attempted"] = rr.route
            miss = missing or [f"The documents do not contain enough evidence to answer: {query}"]
            details["missing_information"] = miss
            return {"answer": ABSTAIN_MESSAGE, "abstained": True, "citations": [], "segments": [],
                    "details": details, "suggestions": ["broaden"], "context_text": context_text,
                    "missing_information": miss, "question_type": profile.type}

        if not legacy and profile.type in ("factual", "conceptual") and rr.evidence:
            field = discovery.exact_field(self, query, profile, rr.evidence)
            if field is not None:
                for name in ("steps", "cost_units", "rounds", "retrieval_ms", "rerank"):
                    field["details"][name] = details[name]
                return field

        if rr.abstained:
            return abstain()

        limit = {"analytical": 6, "descriptive": 6, "conceptual": 4}.get(profile.type) if not legacy else None
        ext = extractive_answer(query, rr.assembly, self.idf, self.entities_of, max_sentences=limit)
        if not ext["segments"]:
            return abstain()

        # Numerical questions: list the exact figures and, only when every operand is in the evidence, calculate.
        calc, calc_segments = None, []
        if not legacy and (profile.type == "numerical" or profile.computation):
            nx = self._numeric_extras(query, profile, rr.assembly, ext["segments"])
            details["figures"] = nx["figures"]
            calc = nx["calc"]
            if calc is not None:
                details["calculation"] = {"operation": calc.op, "ok": calc.ok, "expression": calc.expression,
                                          "reason": calc.reason}
                if calc.ok:
                    calc_segments = [{"text": o.sentence, "chunk_ids": o.chunk_ids, "passage": -1} for o in calc.operands]
        all_segments = ext["segments"]
        citations, cite_index = self._citations(all_segments + calc_segments, rr)
        answer_md = self._render_extractive(all_segments, cite_index)
        missing: list[str] = []
        change = explicit_change(query, all_segments)
        if change:
            marks = self._mark(dict.fromkeys(c for sg in all_segments for c in sg["chunk_ids"]), cite_index)
            answer_md += f"\n\n**Calculated change** {change} {marks}"
            details["calculation"] = {"operation": "difference", "ok": True, "expression": change}
            calc = None
        if calc is not None and calc.ok:
            marks = "".join(self._mark(o.chunk_ids, cite_index) for o in calc.operands)
            answer_md += (f"\n\n**Calculation** ({calc.op.replace('_', ' ')}, computed from the cited figures): "
                          f"{calc.expression} {marks}")
        elif calc is not None and calc.reason and not calc.reason.startswith("the question does not"):
            missing.append(f"I did not calculate the requested {calc.op.replace('_', ' ')} because {calc.reason}.")
        if missing:
            answer_md += self._missing_block(missing)
        details["answer_type"] = "extractive"
        details["answer_coverage"] = ext["coverage"]
        details["flagged_injection_sentences"] = ext.get("flagged_sentences", 0)
        details["missing_information"] = missing
        sc = rr.sufficiency.get("score", 0.0)
        details["confidence"] = {"label": "high" if sc >= 0.75 and ext["coverage"] >= 0.8 else
                                 "medium" if sc >= 0.55 and ext["coverage"] >= 0.6 else "low",
                                 "score": round(sc, 3), "answer_coverage": ext["coverage"]}

        # Optional local synthesis: the model only rewrites selected evidence, and its output must pass verify.py
        passages_used = sorted({sg["passage"] for sg in ext["segments"]})
        if allow_local_llm and passages_used and not change and not missing:
            # Do not let a rewrite of one source cite the first chunk of a
            # multi-chunk passage by accident. Supply just the actual cited chunks.
            ps = [c["text"] for c in citations]
            pc = [[c["chunk_id"]] for c in citations]
            llm = self._llm_synthesize(query, profile, ps, pc, cite_index, details)
            if llm:
                tail = answer_md[answer_md.index("\n\n**Calculation**"):] if calc is not None and calc.ok and "\n\n**Calculation**" in answer_md else ""
                answer_md = llm + tail
        return {"answer": answer_md, "abstained": False, "citations": citations,
                "segments": all_segments, "details": details, "suggestions": [], "context_text": context_text,
                "missing_information": missing, "question_type": profile.type}

    
    def _citations(self, segments, rr):
        groups = {}
        cite_index: dict[str, int] = {}
        citations: list[dict] = []
        reasons = {ev.id: (ev.source, ev.reason) for ev in rr.evidence}
        rows = {ev.id: ev.chunk for ev in rr.evidence}
        for sg in segments:
            for cid in sg["chunk_ids"]:
                if cid in cite_index:
                    citations[cite_index[cid] - 1]["quotes"].append(sg["text"])
                    continue
                c = rows[cid]
                if c["group_id"] not in groups:
                    groups[c["group_id"]] = self.db.one("SELECT label,kind,chunk_count FROM groups WHERE id=?", (c["group_id"],)) or {}
                cite_index[cid] = len(citations) + 1
                citations.append({
                    "n": cite_index[cid], "chunk_id": cid, "document_id": c["document_id"], "filename": c["filename"],
                    "page_start": c["page_start"], "page_end": c["page_end"], "section": c["section"],
                    "group_id": c["group_id"], "group_label": groups[c["group_id"]].get("label"),
                    "position": c["position"], "char_start": c["char_start"], "char_end": c["char_end"],
                    "text": c["text"], "quotes": [sg["text"]],
                    "retrieved_by": reasons.get(cid, ("", ""))[0], "retrieval_reason": reasons.get(cid, ("", ""))[1]})
                self._decorate_citation(citations[-1], c)
        return citations, cite_index

    @staticmethod
    def _escape_md(text: str) -> str:
        text = re.sub(r"([a-z])-\n([a-z])", r"\1-\2", text)  # re-join words hyphenated at a PDF line break
        text = re.sub(r"^\s*[-•*]\s+", "", text)               # list marker belongs to the layout, not the sentence
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"^([#>\-+*]|\d+\.)\s", r"\\\1 ", text)
        return text.replace("[[", "[ [")

    def _render_extractive(self, segments, cite_index) -> str:
        paras: list[list[str]] = []
        last = None
        for sg in segments:
            marks = "".join(f"[[{cite_index[c]}]]" for c in sg["chunk_ids"])
            piece = f"{self._escape_md(sg['text'])} {marks}"
            if sg["passage"] != last:
                paras.append([piece])
                last = sg["passage"]
            else:
                paras[-1].append(piece)
        return "\n\n".join(" ".join(p) for p in paras)

    def _map_local_citations(self, text, passage_ids, rr, cite_index, citations) -> str:
        """Local model cites passages [[n]]; map each to the first cited chunk of that passage."""
        def repl(m):
            n = int(m.group(1))
            p = rr.assembly.passages[passage_ids[n - 1]]
            for cid in p.chunk_ids:
                if cid in cite_index:
                    return f"[[{cite_index[cid]}]]"
            return ""
        return re.sub(r"\[\[(\d+)\]\]", repl, text)

    def close(self):
        self.db.close()


def copy_tree_safe(src: Path, dst: Path) -> None:
    """Backup helper used by the migration script before touching an index."""
    if src.exists():
        shutil.copytree(src, dst, dirs_exist_ok=True)
