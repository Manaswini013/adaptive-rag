"""Intent handling for questions about whole sources and short image text."""
from __future__ import annotations

import re
import time
from pathlib import Path

from .ingestion import IMAGE_EXTS, NO_IMAGE_TEXT
from .text_utils import looks_like_injection
from . import vision, question_focus


def normalize(query):
    query = question_focus.clean(query)
    q = re.sub(r"(?i)^(?:(?:hi|hey|please|pls|plz|buddy|can you|could you)[ ,]+)+", "", query.strip())
    q = re.sub(r"(?i)^((?:explain|tell me|describe)\s+)?(?:what['’]?s|whts|wats|wts)\b",
               lambda m: (m[1] or "") + "what is", q)
    q = re.sub(r"(?i)^wht\b", "what", q)
    q = re.sub(r"\bnd\b", "and", q)
    q = re.sub(r"\babt\b", "about", q)
    return q or query


def overview_scope(engine, query, docs):
    """Prefer the document when a picture and a document are both in scope."""
    sources = engine._in_scope_documents(docs)
    if re.search(r"(?i)\bpdfs?\b", query):
        return [d["id"] for d in sources if Path(d["filename"]).suffix.lower() == ".pdf"]
    if re.search(r"(?i)\b(?:doc|document|file|guide|book|report|paper)\b", query):
        prose = [d["id"] for d in sources if Path(d["filename"]).suffix.lower() not in IMAGE_EXTS]
        if prose and len(prose) != len(sources):
            return prose
    return None


def original_path(engine, doc_id):
    row = engine.db.one("SELECT stored_path FROM documents WHERE id=?", (doc_id,))
    if row and row["stored_path"]:
        base = engine.settings.uploads_dir.resolve()
        path = (base / Path(row["stored_path"]).name).resolve()
        if path.parent == base and path.is_file():
            return path
    return None


def indexed(engine, doc_id):
    return [c for c in engine.db.chunks_for_document(doc_id)
            if c["index_status"] == "indexed" and c["char_start"] is not None and c["char_end"] is not None]


def source_response(engine, profile, route, start, items, reason, method, intro="", **extra):
    """Each item supplies one page, exact indexed evidence, display text and optional figure indices."""
    details = engine._base_details(profile, None, route)
    citations, segments, body, figures = [], [], [], []
    for i, item in enumerate(items):
        n = len(citations) + 1
        marks = []
        for row, quotes in [(item["row"], item["quotes"]), *item.get("support", [])]:
            if item.get("page"):
                row = dict(row, page_start=item["page"], page_end=item["page"])
            seg = [{"text": line, "chunk_ids": [row["id"]], "passage": i} for line in quotes]
            ev = engine._evidence_from_chunks([row], route, reason)
            cite = engine._citations(seg, engine._shim(ev))[0][0]
            cite["n"] = len(citations) + 1
            marks.append("[[" + str(cite["n"]) + "]]")
            citations.append(cite)
            segments.extend(seg)
        body.append(item["display"] + " " + "".join(marks))
        for index in item.get("indices", ()):
            figures.append({"citation": n, "index": index, "title": item["title"]})
    if figures:
        details["formula_figures"] = figures
    details.update(answer_type=route, rounds=1, chunks_retrieved=len({c["chunk_id"] for c in citations}),
                   verification={"grounding": None, "method": method}, **extra)
    elapsed = (time.perf_counter() - start) * 1000
    details["retrieval_ms"] = round(max(0, elapsed - details["generation_ms"]), 1)
    return engine._respond(intro + "\n\n".join(body), citations, segments, details, [],
                           context_text="\n".join(s["text"] for s in segments))


def unavailable(engine, profile, route, message):
    d = engine._base_details(profile, None, "abstain")
    d["route_attempted"] = route
    return engine._respond(message, [], [], d, [message], abstained=True, suggestions=[])


_IMAGE = re.compile(r"\b(?:images?|pictures?|photos?|posters?|screenshots?|pics?|img)\b", re.I)
_SCENE = re.compile(r"\b(?:scene|background|scenery|visuals?|objects?)\b", re.I)
_TEXT = re.compile(r"\b(?:text|read|say|says|words?|quote|written|transcribe|ocr)\b", re.I)
_OVERVIEW = re.compile(r"\b(?:about|describe|summari[sz]e|summary|explain|shows?|meaning|message|depict|"
                       r"contains?|see|what (?:is|are|do|does))\b", re.I)
_MOTIVE = re.compile(r"\b(?:dream|believe|achieve|inspire|aspire|succeed|hope|persevere|courage|strive|"
                     r"success|goals?|greatness|never give up|keep going)\b", re.I)


def image_answer(engine, query, docs, profile, broaden):
    image = _IMAGE.search(query)
    scene = _SCENE.search(query)
    text_only = _TEXT.search(query) and not scene
    if not image and not scene:
        if not re.fullmatch(r"(?i)(?:what is (?:this|it) about|describe (?:this|it)|summari[sz]e this)[?. ]*", query):
            return None
        selected = engine._in_scope_documents(docs)
        if len(selected) != 1 or Path(selected[0]["filename"]).suffix.lower() not in IMAGE_EXTS:
            return None
    if not (text_only or scene or _OVERVIEW.search(query) or _IMAGE.fullmatch(query.strip(" ?"))):
        return None
    # Keep focused questions ("what is the invoice total in the image?") in normal retrieval.
    remaining = re.sub(r"(?i)\b(?:what|is|it|this|that|these|those|my|your|the|an?|in|on|of|from|for|me|"
                       r"and|are|can|you|tell|give|do|does|show|shown|here|attached|uploaded|given|all|"
                       r"visible|extract|write|out|there|please|to|us|say|main|behind|meaning|content|contents|actually|briefly|detail|details)\b", "",
                       _IMAGE.sub("", _SCENE.sub("", _TEXT.sub("", _OVERVIEW.sub("", query)))))
    if re.search(r"\w", remaining):
        return None
    start = time.perf_counter()
    sources = [d for d in engine._in_scope_documents(docs) if Path(d["filename"]).suffix.lower() in IMAGE_EXTS]
    if not sources:
        if not image:
            return None
        return unavailable(engine, profile, "image_overview", "Select or upload an indexed image to describe it.")
    items, elapsed = [], 0.0
    for d in sources[:10 if broaden else 4]:
        rows = indexed(engine, d["id"])
        usable = [(r, [s.strip() for s in r["text"].splitlines() if s.strip() and not looks_like_injection(s)])
                  for r in rows]
        usable = [(r, lines) for r, lines in usable if lines]
        if not usable:
            continue
        row, lines = usable[0]
        empty = lines == [NO_IMAGE_TEXT]
        heading = "**" + engine._escape_md(d["filename"]) + "**\n\n" if len(sources) > 1 else ""
        parts = []
        if not empty:
            message = " ".join(lines).lower()
            if (not text_only and len(row["text"]) < 220 and len(set(_MOTIVE.findall(message))) >= 2
                    and not re.search(r"\b(?:do not|cannot|never will|no|don.t|can.t|fail to)\b", message)):
                parts.append("The message appears motivational. It encourages you to aim high and work toward your goals.")
            parts.append(("Text from the image" if len(usable) == 1 else "Opening text from the image") +
                         "\n\n> " + "  \n> ".join(engine._escape_md(s) for s in lines))
        description = None
        if not text_only:
            t = time.perf_counter()
            path = original_path(engine, d["id"])
            overlay = not empty and len(row["text"]) < 220
            try:
                if path and (empty or scene or overlay):
                    description = vision.caption(path, overlay=overlay, request_download=bool(empty or scene))
            except Exception:
                # An uncached model or a missing original must not discard usable OCR.
                pass
            elapsed += 1000 * (time.perf_counter() - t)
            if description:
                view = "lower half" if overlay else "whole image"
                parts.append(f"**Estimated scene ({view})** — {engine._escape_md(description).rstrip('.')}.")
            elif scene:
                parts.append("Scene captioning is unavailable. Check the local model or its download settings.")
            elif overlay and not description:
                parts.append("Ask “Describe the scene in the image” for an optional local visual estimate.")
        if empty and not description:
            continue
        if text_only and len(usable) > 1:
            for r, content in usable[:12 if broaden else 5]:
                items.append(dict(row=r, quotes=content, display=heading + "> " +
                                  "  \n> ".join(engine._escape_md(s) for s in content)))
                heading = ""
        else:
            items.append(dict(row=row, quotes=lines, display=heading + "\n\n".join(parts)))
    if not items:
        return unavailable(engine, profile, "image_overview",
                           "I couldn't read text or produce a reliable caption. Check the image and local caption settings.")
    shown = len({item["row"]["document_id"] for item in items})
    intro = f"Showing {shown} of {len(sources)} images. Select one to focus on it.\n\n" if shown < len(sources) else ""
    return source_response(engine, profile, "image_overview", start, items, "Selected image and its OCR text",
                           "Check OCR and any estimated scene against the original image.", intro,
                           generation_ms=round(elapsed, 1))


_FIELD = re.compile(r"^([\w.][\w .()/&%-]{0,60}?)\s*(?::|=|\s[-–—])\s*(\S.{0,150})$")
_ASK_FIELD = re.compile(r"(?i)^(?:(?:what (?:is|was|are|were)|give me|show me|tell me|define|meaning of)"
                        r"\s+(?:the\s+)?)?([\w .()/&%-]{2,62})[?!.]*$")


def exact_field(engine, query, profile, evidence):
    """A complete label and a nonempty value can be shorter than a sentence."""
    match = _ASK_FIELD.fullmatch(query)
    if not match or re.match(r"(?i)^(who|why|where|when|how|which)\b", query):
        return None

    def key(label):
        return " ".join(label.strip().casefold().replace(".", "").split())

    requested = key(match[1])
    if not requested or requested.isnumeric():
        return None
    start = time.perf_counter()
    matches = {}
    for ev in evidence:
        row = ev.chunk
        # Do not pair values from different rows or adjacent labels.
        for line in row["text"].splitlines():
            line = line.strip()
            field = _FIELD.fullmatch(line)
            if not field or key(field[1]) != requested or looks_like_injection(line):
                continue
            if field[2].strip(" .").lower() in {"", "n/a", "null", "none", "nan", "unknown", "-", "—"}:
                continue
            if ";" in field[2] or "=" in field[2] or ":" in field[2]:
                continue
            matches[(row["document_id"], field[2])] = dict(row=row, quotes=[line], display=engine._escape_md(line))
    if not matches or len(matches) > 6:
        return None
    return source_response(engine, profile, "field_lookup", start, matches.values(),
                           "Exact field label and value on the same line", "Exact source lines")
