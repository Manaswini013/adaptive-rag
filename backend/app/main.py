"""FastAPI routes. CPU-bound engine calls run in a thread pool so the event loop stays
responsive. Errors are returned as clear messages without internal details or secrets."""
from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi import Path as ParamPath
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from .config import BACKEND_DIR, Settings, settings as default_settings
from .engine import RAGEngine
from .ingestion import IngestionError
from . import ollama_fallback, recall, tools
from .schemas import ChatRequest, ChatResponse, FallbackChoice, MemorySearch, Rating, RenameRequest, SaveContext

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rag")

RESULTS_DIR = BACKEND_DIR / "eval" / "results"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or default_settings
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["engine"] = await run_in_threadpool(RAGEngine, settings)
        yield
        state["engine"].close()

    app = FastAPI(title="Cost-Aware Adaptive Graph RAG", version="12.0.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=False,
                       allow_methods=["GET", "POST", "DELETE", "PATCH"], allow_headers=["Content-Type"])

    def eng() -> RAGEngine:
        return state["engine"]

    # ---------------------------------------------------------------- health
    @app.get("/api/health")
    def health():
        e = eng()
        return {"status": "ok", "embedding_model": e.model_id, "documents": e.db.one("SELECT COUNT(*) n FROM documents")["n"],
                "local_llm_configured": bool(settings.local_llm_model),
                "local_llm_model": settings.local_llm_model,
                "ollama_fallback": ollama_fallback.enabled(settings)}

    @app.get("/api/settings")
    def public_settings():
        return settings.public_dict()

    # ---------------------------------------------------------------- documents
    def _index_in_background(doc_id: str) -> None:
        try:
            eng().index_document(doc_id)
        except IngestionError:
            pass  # the failure and its message are stored on the document row
        except Exception:
            log.exception("Background indexing failed")
            eng().db.execute("UPDATE documents SET status='failed', error=? WHERE id=?",
                             ("Unexpected error while indexing. See the server log.", doc_id))

    @app.post("/api/documents")
    async def upload(background: BackgroundTasks, files: list[UploadFile] = File(...),
                     wait: bool = Query(True, description="false = return at once and index in the background "
                                                          "(poll GET /api/documents for status/progress)")):
        results = []
        limit = settings.max_upload_mb * 1024 * 1024
        for f in files:
            data = await f.read(limit + 1)
            try:
                if len(data) > limit:
                    raise IngestionError(f"The file is larger than the {settings.max_upload_mb} MB limit.")
                res = await run_in_threadpool(eng().add_document, f.filename or "document", data, not wait)
                if not wait and not res.get("duplicate"):
                    background.add_task(_index_in_background, res["document"]["id"])
                results.append({"filename": f.filename, "ok": True, **res})
            except IngestionError as exc:
                results.append({"filename": f.filename, "ok": False, "error": str(exc)})
        return {"results": results}

    @app.get("/api/capabilities")
    def capabilities():
        """What this installation can read, and whether OCR is ready (loaded lazily on first use)."""
        from .ocr import ocr_status
        from .rerank import reranker_status
        import importlib.util as iu
        have = lambda m: iu.find_spec(m) is not None
        return {"extensions": list(settings.allowed_extensions), "max_upload_mb": settings.max_upload_mb,
                "formats": {"pdf": have("pypdf"), "scanned_pdf": have("pypdfium2") and have("rapidocr_onnxruntime"),
                            "images": have("PIL") and have("rapidocr_onnxruntime"), "docx": have("docx"),
                            "pptx": have("pptx"), "xlsx": have("openpyxl"), "xls": have("xlrd"), "csv": True,
                            "txt": True, "md": True},
                "ocr": {"mode": settings.ocr_mode, "engine": settings.ocr_engine, "loaded": ocr_status()["loaded"],
                        "error": ocr_status()["error"]},
                "reranker": {"mode": settings.reranker, **reranker_status()},
                "local_llm": bool(settings.local_llm_model)}

    @app.get("/api/documents")
    def list_documents():
        return {"documents": eng().list_documents()}

    def _doc_or_404(doc_id: str) -> dict:
        try:
            return eng().document_summary(doc_id)
        except KeyError:
            raise HTTPException(404, "Document not found.")

    @app.get("/api/documents/{doc_id}")
    def get_document(doc_id: str):
        return _doc_or_404(doc_id)

    @app.delete("/api/documents/{doc_id}")
    async def delete_document(doc_id: str):
        if not await run_in_threadpool(eng().delete_document, doc_id):
            raise HTTPException(404, "Document not found.")
        return {"deleted": doc_id}

    @app.post("/api/documents/{doc_id}/index")
    async def reindex(doc_id: str):
        _doc_or_404(doc_id)
        try:
            return await run_in_threadpool(eng().index_document, doc_id)
        except IngestionError as exc:
            raise HTTPException(422, str(exc))

    @app.post("/api/documents/{doc_id}/retry")
    async def retry(doc_id: str):
        _doc_or_404(doc_id)
        try:
            return await run_in_threadpool(eng().retry_document, doc_id)
        except IngestionError as exc:
            raise HTTPException(422, str(exc))

    @app.get("/api/documents/{doc_id}/validate")
    def validate(doc_id: str):
        _doc_or_404(doc_id)
        return eng().validate(doc_id)

    @app.get("/api/documents/{doc_id}/chunks")
    def chunks(doc_id: str, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=500)):
        _doc_or_404(doc_id)
        rows = eng().db.query("SELECT id,position,page_start,page_end,section,group_id,prev_id,next_id,char_start,"
                              "char_end,index_status,error,substr(text,1,400) AS preview, length(text) AS length "
                              "FROM chunks WHERE document_id=? ORDER BY position LIMIT ? OFFSET ?", (doc_id, limit, offset))
        total = eng().db.one("SELECT COUNT(*) n FROM chunks WHERE document_id=?", (doc_id,))["n"]
        return {"chunks": rows, "total": total, "offset": offset}

    @app.get("/api/chunks/{chunk_id}")
    def chunk(chunk_id: str):
        row = eng().db.one("SELECT * FROM chunks WHERE id=?", (chunk_id,))
        if not row:
            raise HTTPException(404, "Chunk not found.")
        return row

    @app.get("/api/documents/{doc_id}/groups")
    def groups(doc_id: str):
        _doc_or_404(doc_id)
        rows = eng().db.query("SELECT * FROM groups WHERE document_id=? ORDER BY first_position", (doc_id,))
        for r in rows:
            r["related_group_ids"] = json.loads(r["related_group_ids"] or "[]")
        return {"groups": rows}

    @app.get("/api/documents/{doc_id}/figures/{page}/{index}")
    def source_figure(doc_id: str, page: int, index: int):
        from .discovery import original_path
        from .formulas import figure_png
        doc = _doc_or_404(doc_id)
        path = original_path(eng(), doc_id)
        if not path or doc["file_type"] != "pdf":
            raise HTTPException(404, "PDF not available.")
        try:
            data = figure_png(path, page, index)
        except Exception:
            raise HTTPException(404, "Figure unavailable.") from None
        return Response(content=data, media_type="image/png", headers={"Cache-Control": "private, no-store"})

    @app.get("/api/documents/{doc_id}/file")
    def original_file(doc_id: str):
        d = eng().db.one("SELECT filename, stored_path, file_type FROM documents WHERE id=?", (doc_id,))
        if not d or not d["stored_path"]:
            raise HTTPException(404, "Original file not available.")
        base = settings.uploads_dir.resolve()
        p = (base / Path(d["stored_path"]).name).resolve()
        if p.parent != base or not p.exists():
            raise HTTPException(404, "Original file not available.")
        office = "application/vnd.openxmlformats-officedocument."
        media = {"pdf": "application/pdf", "txt": "text/plain; charset=utf-8", "md": "text/markdown; charset=utf-8",
                 "markdown": "text/markdown; charset=utf-8", "csv": "text/csv; charset=utf-8",
                 "docx": office + "wordprocessingml.document", "pptx": office + "presentationml.presentation",
                 "xlsx": office + "spreadsheetml.sheet", "xls": "application/vnd.ms-excel",
                 "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "bmp": "image/bmp",
                 "tif": "image/tiff", "tiff": "image/tiff", "webp": "image/webp"}
        return FileResponse(p, media_type=media.get(d["file_type"], "application/octet-stream"),
                            filename=d["filename"], content_disposition_type="inline")

    @app.get("/api/index/stats")
    def index_stats():
        return eng().index_stats()

    @app.post("/api/memory/search")
    def search_memory(req: MemorySearch):
        return {"items": recall.find(eng(), req.query, req.document_ids)}

    @app.post("/api/messages/{mid}/memory")
    def remember(req: SaveContext, mid: int = ParamPath(ge=1, le=9223372036854775807)):
        try:
            recall.register(eng(), mid, req.saved)
        except recall.SelectionError as exc:
            raise HTTPException(409, str(exc)) from None
        return {"saved": req.saved}

    @app.post("/api/messages/{mid}/feedback")
    def feedback(req: Rating, mid: int = ParamPath(ge=1, le=9223372036854775807)):
        try:
            recall.rate(eng(), mid, req.vote)
        except recall.SelectionError as exc:
            raise HTTPException(409, str(exc)) from None
        return {"vote": req.vote}

    @app.delete("/api/feedback")
    def clear_feedback():
        eng().db.execute("DELETE FROM retrieval_votes")
        return {"cleared": True}

    # ---------------------------------------------------------------- chat
    def chat_metrics(res):
        d = res["details"]
        return (d.get("route"), int(res["abstained"]),
                json.dumps([step.get("reason") for step in d.get("steps", [])]),
                json.dumps({k: d.get(k) for k in ("retrieval_ms", "generation_ms", "chunks_retrieved", "rounds",
                                                 "hop_count", "cost_units", "external_api_calls", "estimated_cost_usd")}))

    def chat_payload(res, question, selection):
        payload = {k: res.get(k) for k in ("citations", "details", "abstained", "suggestions", "general_knowledge",
                                           "error", "question_type", "missing_information")}
        payload.update(question=question, document_ids=selection or [])
        return payload

    def chat_response(cid, mid, res):
        return ChatResponse(conversation_id=cid, message_id=mid, answer=res["answer"], abstained=res["abstained"],
                            general_knowledge=bool(res.get("general_knowledge")), error=res.get("error"),
                            citations=res["citations"], details=res["details"], suggestions=res.get("suggestions") or [],
                            question_type=res.get("question_type"), missing_information=res.get("missing_information") or [])

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest):
        e = eng()
        question, selection = req.message, req.document_ids
        saved = None
        if req.context_id:
            if req.mode != "documents":
                raise HTTPException(422, "Saved contexts are local to document mode.")
            try:
                question, selection, saved = recall.resume(e, req.context_id, req.message, req.document_ids)
            except recall.SelectionError as exc:
                raise HTTPException(409, str(exc)) from None
        cid = req.conversation_id
        if not cid or not e.db.one("SELECT id FROM conversations WHERE id=?", (cid,)):
            cid = e.new_conversation(req.message.strip()[:60])
        history = e.db.query("SELECT role, content FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT 12", (cid,))[::-1]
        # A short follow-up may update an input only within the same successful document scope.
        if history and history[-1]["role"] == "assistant":
            last = e.db.one("SELECT payload FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT 1", (cid,))
            payload = json.loads(last["payload"] or "{}") if last else {}
            if (set(payload.get("document_ids") or []) == set(req.document_ids or [])
                    and (payload.get("details") or {}).get("mode") == "documents"
                    and not payload.get("abstained") and not payload.get("general_knowledge")):
                history[-1]["study_state"] = (payload.get("details") or {}).get("study_state")
            else:
                history[-1]["ignore_study"] = True
                # A clarification can carry the kind of missing target only.
                # A change of scope discards even this hint.
                details = payload.get("details") or {}
                if (details.get("route") == "clarify" and req.mode == "documents"
                        and set(payload.get("document_ids") or []) == set(req.document_ids or [])):
                    history[-1]["pending_topic"] = details.get("pending_topic")
        if saved:
            history = saved
        version = e.corpus_version()
        e.db.add_message(cid, "user", req.message)
        try:
            if req.mode in {"calculator", "research"}:
                res = await run_in_threadpool(tools.answer, e, req)
            else:
                res = await run_in_threadpool(e.answer, question, req.mode, selection, req.broaden, None, not saved, history,
                                             local_only=bool(saved),
                                             allow_ollama_fallback=req.allow_ollama_fallback)
            res["details"]["index_version"] = version
            if saved:
                res["details"]["saved_context_id"] = req.context_id
        except Exception:
            log.exception("Query failed")
            raise HTTPException(500, "Something went wrong while answering. Check the server log for details.")
        payload = chat_payload(res, question, selection)
        log_id = e.db.execute(
            "INSERT INTO query_logs(conversation_id,query,route,abstained,reasons,metrics,created_at) VALUES(?,?,?,?,?,?,?)",
            (cid, req.message[:500], *chat_metrics(res), time.time())).lastrowid
        if res["details"].get("ollama_offer"):
            payload["query_log_id"] = log_id
        mid = e.db.add_message(cid, "assistant", res["answer"], payload)
        return chat_response(cid, mid, res)

    # Single server event loop. Reserve the message before the first await to reject double clicks.
    deciding = set()

    @app.post("/api/messages/{mid}/fallback", response_model=ChatResponse)
    async def choose_fallback(req: FallbackChoice, mid: int = ParamPath(ge=1, le=9223372036854775807)):
        e, cid = eng(), req.conversation_id
        row = e.db.one("SELECT id,role,content,payload FROM messages WHERE conversation_id=? "
                       "ORDER BY id DESC LIMIT 1", (cid,))
        stale = HTTPException(409, "This choice has expired. Ask the question again.")
        if not row or row["id"] != mid or row["role"] != "assistant" or mid in deciding:
            raise stale
        saved = json.loads(row["payload"] or "{}")
        details = saved.get("details") or {}
        offer = details.get("ollama_offer") or {}
        if (offer.get("id") != req.offer_id or not saved.get("query_log_id")
                or details.get("mode") != "documents" or details.get("saved_context_id")):
            raise stale
        question, selection = saved["question"], saved["document_ids"]
        if req.action != "cancel" and (
                not ollama_fallback.enabled(e.settings) or offer.get("model") != e.settings.local_llm_model
                or details.get("index_version") != e.corpus_version()
                or not ollama_fallback.eligible(e, question, selection, saved)):
            raise stale

        deciding.add(mid)
        try:
            saved["answer"] = row["content"]
            res = await run_in_threadpool(ollama_fallback.resolve, e, question, selection, saved, req.action)
            res["details"]["index_version"] = details["index_version"]
            payload = chat_payload(res, question, selection)
            payload["query_log_id"] = saved["query_log_id"]
            reply = chat_response(cid, mid, res)
            if not e.db.resolve_offer(cid, mid, row["payload"], reply.answer, payload, chat_metrics(res)):
                raise stale
            return reply
        finally:
            deciding.discard(mid)

    # ---------------------------------------------------------------- conversations
    @app.get("/api/conversations")
    def conversations():
        return {"conversations": eng().db.query("SELECT * FROM conversations ORDER BY updated_at DESC LIMIT 100")}

    @app.get("/api/conversations/{cid}")
    def conversation(cid: str):
        c = eng().db.one("SELECT * FROM conversations WHERE id=?", (cid,))
        if not c:
            raise HTTPException(404, "Conversation not found.")
        msgs = eng().db.query("SELECT m.*, v.vote, s.message_id AS saved FROM messages m "
                              "LEFT JOIN retrieval_votes v ON m.id=v.message_id "
                              "LEFT JOIN saved_contexts s ON m.id=s.message_id "
                              "WHERE m.conversation_id=? ORDER BY m.id", (cid,))
        for m in msgs:
            m["payload"] = json.loads(m["payload"]) if m["payload"] else None
            if m["payload"]:
                m["payload"].update(message_id=m["id"], vote=m["vote"], saved=bool(m["saved"]))
        return {"conversation": c, "messages": msgs}

    @app.patch("/api/conversations/{cid}")
    def rename(cid: str, req: RenameRequest):
        eng().db.execute("UPDATE conversations SET title=? WHERE id=?", (req.title.strip(), cid))
        return {"ok": True}

    @app.delete("/api/conversations/{cid}")
    def delete_conversation(cid: str):
        eng().db.execute("DELETE FROM conversations WHERE id=?", (cid,))
        eng().db.execute("DELETE FROM query_logs WHERE conversation_id=?", (cid,))
        return {"deleted": cid}

    # ---------------------------------------------------------------- research
    @app.get("/api/metrics")
    def metrics():
        rows = eng().db.query("SELECT route, abstained, metrics FROM query_logs ORDER BY id DESC LIMIT 1000")
        by_route: dict[str, dict] = {}
        for r in rows:
            m = json.loads(r["metrics"] or "{}")
            b = by_route.setdefault(r["route"] or "unknown", {"count": 0, "retrieval_ms": 0.0, "cost_units": 0.0, "api_calls": 0})
            b["count"] += 1
            b["retrieval_ms"] += m.get("retrieval_ms") or 0
            b["cost_units"] += m.get("cost_units") or 0
            b["api_calls"] += m.get("external_api_calls") or 0
        for b in by_route.values():
            b["avg_retrieval_ms"] = round(b.pop("retrieval_ms") / b["count"], 1)
            b["avg_cost_units"] = round(b.pop("cost_units") / b["count"], 2)
        return {"queries": len(rows), "routes": by_route}

    @app.get("/api/evaluation")
    def evaluation():
        f = RESULTS_DIR / "latest.json"
        if not f.exists():
            return {"available": False, "message": "No evaluation has been run yet. Run: python -m eval.run_experiments"}
        return {"available": True, **json.loads(f.read_text(encoding="utf-8"))}

    # Serve the packaged React build on the API port. Development via Vite
    # continues to work if the build is absent.
    dist = BACKEND_DIR.parent / "frontend" / "dist"
    if (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dist, html=True), name="ui")
    return app


app = create_app()
