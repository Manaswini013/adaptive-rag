"""Local numbered-guide lookup. Preserve source offsets and keep entries separate."""
from __future__ import annotations

import re
import time
from collections import Counter

from .question_types import overview_kind

from .text_utils import looks_like_injection, content_terms

_HEADER = re.compile(r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?Shortcut[ \t]*#?[ \t]*(\d{1,8})[ \t]*[-:–—][ \t]*([^\n]+)")
_LOOKUP = re.compile(r"\bshortcut\s*(?:no\.?\s*|number\s*|#\s*)?(\d{1,8})\b", re.I)
_INDEX = re.compile(r"\b(?:list|all|every|titles?|topics?|overview|index|different|how many)\b", re.I)


def _entries(text, chunks, detail):
    headers = list(_HEADER.finditer(text))
    cursor = 0
    for i, m in enumerate(headers):
        stop = headers[i+1].start() if i+1 < len(headers) else len(text)
        lines = [m] + [x for x in re.compile(r"(?m)^[ \t]*\S[^\n]*").finditer(text, m.end(), stop)
                       if not looks_like_injection(x.group())][:5 if detail else 1]
        if looks_like_injection(m.group()):
            continue
        spans = []
        for line in lines:
            while cursor < len(chunks) and chunks[cursor]["char_end"] <= line.start():
                cursor += 1
            ids, end = [], line.start()
            for j in range(cursor, len(chunks)):
                c = chunks[j]
                if c["char_start"] >= line.end():
                    break
                if c["char_end"] <= end:
                    continue
                if text[end:c["char_start"]].strip():
                    break
                ids.append(c["id"])
                end = c["char_end"]
                if end >= line.end():
                    break
            if not ids or text[end:line.end()].strip():
                break
            spans.append({"text": line.group().strip(), "chunk_ids": ids, "passage": i})
        if spans:
            yield int(m.group(1)), m.group(2).strip(), spans


def guide_summary(engine, doc_id, brief):
    """Use real section names, intended audience and a sample exercise instead of isolated equations."""
    text = engine.full_texts([doc_id]).get(doc_id, "")
    first_header = _HEADER.search(text)
    if not first_header:
        return None
    chunks = [c for c in engine.db.chunks_for_document(doc_id)
              if c["index_status"] == "indexed" and c["char_start"] is not None and c["char_end"] is not None]
    entries = list(_entries(text, chunks, True))
    if len(entries) < 2:
        return None
    counts = Counter(topic.rstrip(".") for _, topic, _ in entries)
    top = {topic for topic, _ in counts.most_common(3 if brief else 6)}
    selected = {}
    for _, topic, spans in entries:
        topic = topic.rstrip(".")
        if topic in top:
            selected.setdefault(topic, spans[0])
    quantitative = len(set(re.findall(
        r"(?i)\b(?:ratio|proportion|percentage|profit|interest|average|algebra|arithmetic|probability|geometry)\b",
        " ".join(counts).lower()))) >= 3
    purpose = []
    for c in chunks:
        if c["char_start"] >= first_header.start():
            break
        for line in text[c["char_start"]:min(c["char_end"], first_header.start())].splitlines():
            if (re.search(r"(?i)\b(?:exams?|tests?|examinations?|assessments?)\s*\.?$", line)
                    and 6 <= len(line.strip()) <= 90 and not looks_like_injection(line) and line.strip() in c["text"]):
                purpose.append({"text": line.strip().rstrip("."), "chunk_ids": [c["id"]]})
    example = []
    if not brief:
        for _, _, spans in entries:
            for i, s in enumerate(spans[1:], 1):
                if re.fullmatch(r"(?i)(?:solution|answer)\s*\d*\s*[:.]?", s["text"]) and i >= 2:
                    prompt = spans[i - 1]
                    if (12 <= len(prompt["text"]) <= 155 and prompt["text"].endswith(("?", "."))
                            and not re.match(r"(?i)^(?:question|example)\b", prompt["text"])):
                        example = [prompt]
                        break
            if example:
                break
    purpose = purpose[:2]
    sources = purpose + list(selected.values()) + example
    rows = {c["id"]: c for c in chunks}
    used = [rows[k] for k in dict.fromkeys(k for s in sources for k in s["chunk_ids"])]
    return dict(topics=selected, purpose=purpose, example=example, quantitative=quantitative,
                sources=sources, rows=used)


def render_guide(engine, guide, cite_index):
    def marks(items):
        return engine._mark(dict.fromkeys(k for item in items for k in item["chunk_ids"]), cite_index)

    topics = guide["topics"]
    names = list(topics)
    if guide["quantitative"]:
        intro = "This is a **quantitative aptitude guide**"
    else:
        intro = "This guide presents shortcuts for **" + engine._escape_md(names[0]) + "**"
        if len(names) > 1:
            intro += " and related topics"
    audience = guide["purpose"]
    if audience:
        labels = [engine._escape_md(s["text"]) for s in audience]
        labels = [re.sub(r"^All ", "", s).lower() if s.istitle() or not re.search(r"\b[A-Z]{2,}\b", s)
                  else s for s in labels]
        intro += " for " + " and ".join(labels)
    body = [intro + ". " + marks(audience + list(topics.values())[:1])]
    if len(topics) > 1:
        examples = [engine._escape_md(t) + " " + marks([s]) for t, s in topics.items()]
        body.append("It teaches shortcuts for topics including " + ", ".join(examples[:-1]) +
                    (" and " if len(examples) == 2 else ", and ") + examples[-1] + ".")
    if guide["example"]:
        item = guide["example"][0]
        problem = re.sub(r"^\d+[.)]\s+", "", item["text"])
        body.append("One exercise asks, “" + engine._escape_md(problem) + "” " + marks([item]))
    return "\n\n".join(body)


def lookup(engine, query, docs, profile):
    """Handle a precise entry or a listing. Leave ordinary how-to questions to retrieval."""
    overview = overview_kind(query) == "topics"
    query = re.sub(r"(?i)\btrick(s?)\b", r"shortcut\1", query)
    if not overview and not re.search(r"\bshortcuts?\b", query, re.I):
        return None
    numbers = {int(x) for x in _LOOKUP.findall(query)}
    numbers.update(int(n) for n in re.findall(r"\b(\d{1,8})(?:st|nd|rd|th)?\s+shortcut\b", query, re.I))
    if not numbers and not (overview or _INDEX.search(query) or re.search(r"(?i)\bshortcuts\b", query)):
        return None
    start = time.perf_counter()
    entries, rows = [], {}
    for doc in engine._in_scope_documents(docs):
        if overview and "pdf" in query.lower() and not doc["filename"].lower().endswith(".pdf"):
            continue
        doc_id = doc["id"]
        text = engine.full_texts([doc_id]).get(doc_id, "")
        if not _HEADER.search(text):
            continue
        chunks = [c for c in engine.db.chunks_for_document(doc_id)
                  if c["index_status"] == "indexed" and c["char_start"] is not None and c["char_end"] is not None]
        rows.update({c["id"]: c for c in chunks})
        for num, topic, spans in _entries(text, chunks, bool(numbers)):
            if numbers and num not in numbers:
                continue
            entries.append((doc["filename"], num, topic.rstrip("."), spans))
    if not rows:
        return None
    if not numbers and not overview:
        filters = set(content_terms(query)) - set(content_terms(
            "how many total shortcuts shortcut list index different every title topic overview document file pdf covered available there related important chapter about"))
        if filters:
            matches = [e for e in entries if filters <= set(content_terms(" ".join(s["text"] for s in e[3])))]
            specific = [e for e in matches if filters <= set(content_terms(" ".join(s["text"] for s in e[3][1:])))]
            entries = specific or matches
    details = engine._base_details(profile, None, "shortcut_lookup" if numbers else "document_overview")
    details["retrieval_ms"] = round((time.perf_counter() - start) * 1000, 1)
    details["shortcuts_found"] = len(entries)
    if not entries:
        details["route"] = "abstain"
        return engine._respond("I couldn't find that shortcut in the selected documents.", [], [], details,
                               ["No matching numbered entry."], abstained=True)
    compact = overview and len(entries) > 12
    if compact:
        first = {}
        for filename, _, topic, spans in entries:
            first.setdefault((filename, topic), spans[0])
        segments = list(first.values())
    else:
        segments = [s for _, _, _, spans in entries for s in spans]
    ids = list(dict.fromkeys(cid for s in segments for cid in s["chunk_ids"]))
    ev = engine._evidence_from_chunks([rows[c] for c in ids], "shortcut", "Numbered entry and its source lines")
    citations, idx = engine._citations(segments, engine._shim(ev))
    details.update(chunks_retrieved=len(ids), topics_found=len({e[2] for e in entries}),
                   answer_type=details["route"])
    details["verification"] = {"method": "Numbered entries located in the selected text", "grounding": None}
    missing = [f"Shortcut #{n}" for n in sorted(numbers - {e[1] for e in entries})]
    body = [f"**{len(entries)} matching shortcut{'s' if len(entries) != 1 else ''}**"]
    if overview:
        body = [f"I found **{len(entries)} numbered shortcuts** across **{details['topics_found']} topics**. "
                "Ask for a shortcut by number or a formula by topic.\n"]
    grouped = {}
    for filename, num, topic, spans in entries:
        grouped.setdefault((filename, topic), []).append((num, spans))
    many = len({e[0] for e in entries}) > 1
    for (filename, topic), items in grouped.items():
        label = f"{filename} · {topic}" if many else topic
        body.append(f"\n### {engine._escape_md(label)}")
        if compact:
            nums = [n for n, _ in items]
            ranges = []
            for n in nums:
                if ranges and n == ranges[-1][1] + 1:
                    ranges[-1][1] = n
                else:
                    ranges.append([n, n])
            labels = ", ".join(f"#{a}–{b}" if a != b else f"#{a}" for a, b in ranges)
            marks = engine._mark(items[0][1][0]["chunk_ids"], idx)
            body[-1] = f"- **{engine._escape_md(label)}** {labels} {marks}"
            continue
        for num, spans in items:
            title = " ".join(engine._escape_md(s["text"]) for s in spans[1:])
            marks = engine._mark(dict.fromkeys(cid for s in spans for cid in s["chunk_ids"]), idx)
            body.append(f"- **Shortcut #{num}** {title} {marks}")
    return engine._respond("\n".join(body) + engine._missing_block(missing), citations, segments, details,
                           missing, context_text="\n".join(s["text"] for s in segments))
