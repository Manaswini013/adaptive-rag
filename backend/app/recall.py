"""User-selected, source-backed recall and a local nearest-neighbour routing policy."""

from __future__ import annotations

import json
import re
import time
from hashlib import sha256

import numpy as np

from .text_utils import content_terms


class SelectionError(ValueError):
    pass


def _signature(rows):
    # A re-index might retain the chunk ID but change its text.
    return sha256(json.dumps(sorted((r["id"], r["document_id"], r["text"]) for r in rows)).encode()).hexdigest()


def _vector(engine, text):
    return np.asarray(engine.embed_query(text), dtype="<f4")


def _message(engine, mid):
    msg = engine.db.one("SELECT payload,conversation_id FROM messages WHERE id=? AND role='assistant'", (mid,))
    payload = json.loads(msg["payload"] or "{}") if msg else {}
    if not payload.get("question") or (payload.get("details") or {}).get("mode") != "documents":
        raise SelectionError("Choose a document response.")
    return payload


def _scope(docs):
    return json.dumps(sorted(set(docs or [])))


def _refs(engine, payload):
    ids = sorted({c["chunk_id"] for c in payload.get("citations", [])})
    rows = engine.db.chunks_by_ids(ids)
    if not ids or len(ids) != len(rows) or any(r["index_status"] != "indexed" for r in rows.values()):
        raise SelectionError("These sources are unavailable. Ask the question again.")
    return ids, rows


def register(engine, mid, saved):
    if not saved:
        engine.db.execute("DELETE FROM saved_contexts WHERE message_id=?", (mid,))
        return
    p = _message(engine, mid)
    if p.get("abstained") or p["details"]["route"] == "source_conflict":
        raise SelectionError("Choose one source and get a cited answer first.")
    ids, rows = _refs(engine, p)
    snippets = " ".join(q for c in p["citations"] for q in c.get("quotes", []))[:500]
    question = p["question"]
    vec = _vector(engine, question + " " + snippets)
    docs = sorted({r["document_id"] for r in rows.values()})
    engine.db.execute(
        "INSERT OR REPLACE INTO saved_contexts(message_id, question, docs, refs, signature, vector, model, saved_at) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (
            mid,
            question,
            json.dumps(docs),
            json.dumps(ids),
            _signature(rows.values()),
            vec.tobytes(),
            engine.model_id,
            time.time(),
        ),
    )


def _allowed(item, selected, live):
    ids = set(json.loads(item["docs"]))
    return ids and ids <= live and (not selected or ids <= set(selected))


def find(engine, query="", selected=None):
    """Search only explicitly saved contexts. Query text never goes to an external model."""
    live = {r["id"]: r["filename"] for r in engine._in_scope_documents(None)}
    entries = engine.db.query("SELECT * FROM saved_contexts ORDER BY saved_at DESC")
    shortlist = []
    live_ids = set(live)
    if query.strip() and entries:
        v = _vector(engine, query)
        terms = set(content_terms(query))
    for item in entries:
        if item["model"] != engine.model_id or not _allowed(item, selected, live_ids):
            continue
        score = 0
        if query.strip():
            other = np.frombuffer(item["vector"], dtype="<f4")
            if v.shape != other.shape:
                continue
            tokens = set(content_terms(item["question"]))
            score = 0.8 * float(v @ other) + 0.2 * len(tokens & terms) / max(1, len(terms))
            if score < 0.12:
                continue
        shortlist.append((score, item))
    results = []
    for score, item in sorted(shortlist, key=lambda x: -x[0]):
        refs = json.loads(item["refs"])
        rows = engine.db.chunks_by_ids(refs)
        if _signature(rows.values()) != item["signature"] or any(
            r["index_status"] != "indexed" for r in rows.values()
        ):
            continue
        results.append(
            {
                "message_id": item["message_id"],
                "question": item["question"],
                "sources": [live[d] for d in json.loads(item["docs"])],
                "score": round(score, 3),
            }
        )
        if len(results) == 30:
            break
    return results


def resume(engine, mid, query, selected):
    item = engine.db.one("SELECT * FROM saved_contexts WHERE message_id=?", (mid,))
    live = {r["id"] for r in engine._in_scope_documents(None)}
    if not item or item["model"] != engine.model_id or not _allowed(item, selected, live):
        raise SelectionError("This saved context is unavailable in the current document selection.")
    p = _message(engine, mid)
    _, rows = _refs(engine, p)
    if item["signature"] != _signature(rows.values()):
        raise SelectionError("The source changed. Search the document again.")
    # Only structured state goes into local resolution. No assistant prose becomes evidence.
    history = [
        {"role": "user", "content": p["question"]},
        {"role": "assistant", "content": "", "study_state": p["details"].get("study_state")},
    ]
    if re.fullmatch(
        r"(?i)(?:again|repeat|repeat that|show (?:that|it) again|what was (?:that|the answer) again)[ .?!]*",
        query,
    ):
        query = p["question"]
    return query, json.loads(item["docs"]), history


def rate(engine, mid, vote):
    if vote == "clear":
        engine.db.execute("DELETE FROM retrieval_votes WHERE message_id=?", (mid,))
        return
    p = _message(engine, mid)
    d = p["details"]
    if d["route"] in {"clarify", "source_conflict"} or (p.get("abstained") and vote == "helpful"):
        raise SelectionError("Rate an answer or mark a missed result.")
    if d.get("index_version") != engine.corpus_version():
        raise SelectionError("The index changed. Ask the question again before rating.")
    q = d.get("resolved_query") or d.get("normalized_query") or p["question"]
    steps = d.get("steps") or []
    first = steps[0]["stage"] if steps else ""
    score = (d.get("sufficiency") or {}).get("score")
    # Only learn acceptance thresholds from actually delivered local answers.
    if p.get("abstained") or d["route"] not in {"vector", "direct", "hybrid", "expanded", "graph", "chain"}:
        score = None
    engine.db.execute(
        "INSERT OR REPLACE INTO retrieval_votes(message_id,question,scope,version,model,vector,vote,first_stage,"
        "score,kind,rated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (
            mid,
            q,
            _scope(p.get("document_ids")),
            d["index_version"],
            engine.model_id,
            _vector(engine, q).tobytes(),
            vote,
            first,
            score,
            p.get("question_type") or "factual",
            time.time(),
        ),
    )


def policy(engine, query, docs, kind):
    """Instance-based learning with conservative cold-start behaviour. No global settings mutation."""
    rows = engine.db.query(
        "SELECT question,vector,vote,first_stage,score FROM retrieval_votes WHERE scope=? AND version=? AND model=? "
        "AND kind=? ORDER BY rated_at DESC LIMIT 512",
        (_scope(docs), engine.corpus_version(), engine.model_id, kind),
    )
    if not rows:
        return {}
    v = _vector(engine, query)
    seen, neighbours = set(), []
    for row in rows:
        key = " ".join(row["question"].casefold().split()).rstrip("?.!")
        if key in seen:
            continue
        seen.add(key)
        other = np.frombuffer(row["vector"], dtype="<f4")
        if v.shape != other.shape:
            continue
        similarity = float(v @ other)
        if similarity >= 0.53:
            neighbours.append((similarity, row))
    nearest = sorted(neighbours, key=lambda pair: -pair[0])[:9]
    if not nearest:
        return {}
    # Weighted k-nearest-neighbour classifier. A successful hybrid run or a
    # failed cheap run favours hybrid search. Never bypass mandatory hybrid routes.
    votes = [(sim**2, row) for sim, row in nearest]
    mass = sum(w for w, _ in votes)
    adverse = sum(w for w, r in votes if r["vote"] == "missed") / mass
    hybrid = sum(w for w, r in votes if r["vote"] == "missed" or r["first_stage"] == "hybrid") / mass
    enough = len(votes) >= 2 or nearest[0][0] >= 0.92
    base = engine.settings.sufficiency_threshold
    cut = base
    labelled = [(w, r["score"], r["vote"] == "helpful") for w, r in votes if r["score"] is not None]
    if len(labelled) >= 4 and {ok for _, _, ok in labelled} == {True, False}:
        # Minimise weighted classification error with a penalty for accepting a bad answer.
        # Never relax the base threshold or any structural evidence check.
        def loss(t):
            return sum(w * (1 if ok else 1.5) for w, score, ok in labelled if (score >= t) != ok)

        options = [base] + [base + i / 100 for i in range(1, 13) if base + i / 100 <= 0.95]
        cut = min(options, key=loss)
    return {
        "neighbours": len(nearest),
        "prefer_hybrid": enough and hybrid >= 0.6,
        "widen": enough and adverse >= 0.55,
        "threshold": round(cut, 6),
        "base_threshold": base,
        "calibration_examples": len(labelled),
    }
