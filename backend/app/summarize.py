"""Extractive summarisation that cites its sources and needs no model.

Similarity search is the wrong tool for "summarise this document": the answer is spread over the whole text,
not near any query. So we rank sentences by how central they are to the document instead:

  centrality(s) = sum over distinct terms t in s of  tf_doc(t) * idf(t)   /  (len(s)^0.6 + 1)

(terms that are frequent in this document but rare across the corpus carry its topic), then pick sentences
greedily with MMR so the summary is not repetitive, capped per section so every part of the document is
represented, and finally restore document order. Every selected sentence is a verbatim sentence with the
chunk it came from, so each bullet can carry a page citation.

Spreadsheets/CSVs are summarised structurally (columns, row count, sample rows) because a table has no
"topic sentences".
"""
from __future__ import annotations

import bisect
import math
import re
from collections import Counter

from .evidence import ANAPHORA, _is_heading_like
from .text_utils import content_terms, looks_like_injection, split_sentences, split_sentences_with_offsets

_TABLE_ROW = re.compile(r"^Row \d+:")
_CODE_CALL = re.compile(r"\b(?:print|def|return|import|input|int|len|range|append)\s*\(|\bfor\s+\w+\s+in\b|:=|==|->|=>")


def good_heading(label: str | None) -> bool:
    """A section label worth showing: mostly letters, no equation signs, not a one-word fragment."""
    if not label:
        return False
    t = label.strip().lstrip("\\")
    visible = [c for c in t if not c.isspace()]
    if not visible or len(t) > 70 or "=" in t or re.search(r"[\[\]{}()]\s*\d|\d\s*[\[\]{}()]", t):
        return False
    if sum(c.isalpha() for c in visible) / len(visible) < 0.65:
        return False
    return len(re.findall(r"[A-Za-z]{3,}", t)) >= 1


def is_prose(text: str) -> bool:
    """Real sentences, not code, formulas or fragments: enough words, mostly letters, few symbols."""
    t = text.strip()
    words = re.findall(r"[A-Za-z]{2,}", t)
    if len(words) < 6:
        return False
    visible = [c for c in t if not c.isspace()]
    if sum(c.isalpha() for c in visible) / max(1, len(visible)) < 0.72:
        return False
    if t.count("=") >= 2 or _CODE_CALL.search(t) or len(re.findall(r"[=(){}\[\];<>_]", t)) / max(1, len(t)) > 0.04:
        return False
    return True


def _chunk_for(starts: list[int], chunks: list[dict], s: int, e: int) -> dict | None:
    i = bisect.bisect_right(starts, s) - 1
    while 0 <= i < len(chunks):
        c = chunks[i]
        if c["char_start"] <= s and e <= c["char_end"]:
            return c
        if c["char_end"] <= s:
            break
        i -= 1
    # sentence spans a chunk boundary: use the chunk containing its start
    i = bisect.bisect_right(starts, s) - 1
    return chunks[i] if 0 <= i < len(chunks) and chunks[i]["char_start"] <= s < chunks[i]["char_end"] else None


def document_sentences(engine, doc_id: str) -> list[dict]:
    """Every sentence of the document with its chunk, group label and position."""
    chunks = [c for c in engine.db.chunks_for_document(doc_id) if c["index_status"] == "indexed"]
    if not chunks:
        return []
    groups = {g["id"]: g["label"] for g in engine.db.query("SELECT id,label FROM groups WHERE document_id=?", (doc_id,))}
    out: list[dict] = []
    if all(c["char_start"] is not None and c["char_end"] is not None for c in chunks):
        chunks.sort(key=lambda c: c["char_start"])
        starts = [c["char_start"] for c in chunks]
        text = engine.full_texts([doc_id]).get(doc_id, "")
        for n, (s, e) in enumerate(split_sentences_with_offsets(text)):
            c = _chunk_for(starts, chunks, s, e)
            if c:
                out.append({"text": text[s:e], "chunk": c, "label": groups.get(c["group_id"]), "pos": n})
    else:                                   # legacy chunks without offsets: use chunk texts, dedupe repeats
        seen, n = set(), 0
        for c in sorted(chunks, key=lambda c: c["position"]):
            for sent in split_sentences(c["text"]):
                if sent not in seen:
                    seen.add(sent)
                    out.append({"text": sent, "chunk": c, "label": groups.get(c["group_id"]), "pos": n})
                    n += 1
    return out


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def summarize_table(sents: list[dict], per_group: int = 3) -> tuple[list[dict], list[str]]:
    """Columns line + a few sample rows per sheet/section, plus row counts as plain notes."""
    picked, notes = [], []
    by_label: dict[str | None, list[dict]] = {}
    for s in sents:
        by_label.setdefault(s["label"], []).append(s)
    for label, items in by_label.items():
        cols = [x for x in items if x["text"].startswith("Columns:")]
        rows = [x for x in items if _TABLE_ROW.match(x["text"])]
        if not rows and not cols:
            continue
        picked += cols[:1] + rows[:per_group]
        name = label.replace("Sheet:", "Sheet").strip() if label and label.startswith("Sheet:") else "table"
        notes.append(f"{name}: {len(rows)} data row(s)" + (f", showing the first {per_group}" if len(rows) > per_group else ""))
    return picked, notes


def is_table_document(sents: list[dict]) -> bool:
    if not sents:
        return False
    rows = sum(1 for s in sents if _TABLE_ROW.match(s["text"]) or s["text"].startswith("Columns:"))
    return rows / len(sents) >= 0.6


def summarize_sentences(engine, sents: list[dict], max_sentences: int, allowed_groups: set | None = None) -> list[dict]:
    """Pick the representative sentences (document order)."""
    if allowed_groups:
        sents = [s for s in sents if s["chunk"]["group_id"] in allowed_groups]
    cand = [s for s in sents
            if 30 <= len(s["text"]) <= 400 and not _is_heading_like(s["text"]) and not looks_like_injection(s["text"])
            and not s["text"].startswith("Columns:") and is_prose(s["text"])]
    if not cand:
        return []
    terms = [set(content_terms(s["text"])) for s in cand]
    tf = Counter(t for ts in terms for t in ts)
    first_in_group: set[int] = set()
    seen_labels: set = set()
    for i, s in enumerate(cand):
        key = s["chunk"]["group_id"]
        if key not in seen_labels:
            seen_labels.add(key)
            first_in_group.add(i)
    raw = []
    for i, ts in enumerate(terms):
        c = sum(tf[t] * engine.idf(t) for t in ts) / (len(ts) ** 0.6 + 1)
        if i in first_in_group:
            c *= 1.2
        if ANAPHORA.match(cand[i]["text"]):
            c *= 0.7                      # depends on a sentence that may not be selected
        if re.search(r"\d", cand[i]["text"]):
            c *= 1.05
        raw.append(c)
    top = max(raw) or 1.0
    score = [r / top for r in raw]
    n_groups = max(1, len(seen_labels))
    cap = max(1, math.ceil(max_sentences / n_groups) + 1)
    per_group: Counter = Counter()
    chosen: list[int] = []
    while len(chosen) < min(max_sentences, len(cand)):
        best, best_val = None, -1.0
        for i in range(len(cand)):
            if i in chosen or per_group[cand[i]["chunk"]["group_id"]] >= cap:
                continue
            red = max((_jaccard(terms[i], terms[j]) for j in chosen), default=0.0)
            if red > 0.6:
                continue
            val = 0.7 * score[i] - 0.3 * red
            if val > best_val:
                best, best_val = i, val
        if best is None:
            break
        chosen.append(best)
        per_group[cand[best]["chunk"]["group_id"]] += 1
    return [cand[i] for i in sorted(chosen, key=lambda i: cand[i]["pos"])]


def short_overview(sentences, limit):
    """Preserve readable short notes and slide bullets when no prose qualified."""
    from .ingestion import NO_IMAGE_TEXT
    result, seen = [], set()
    for sent in sentences:
        text = sent["text"].strip()
        if (not 3 <= len(text) <= 250 or text in seen or text == NO_IMAGE_TEXT
                or looks_like_injection(text) or _CODE_CALL.search(text) or text.count("=") > 1
                or text not in sent["chunk"]["text"] or not content_terms(text)):
            continue
        if len(re.findall(r"[^\W\d_]+", text)) < 2:
            continue
        result.append(dict(sent, text=text, label=None))
        seen.add(text)
        if len(result) >= limit:
            break
    return result


def target_size(n_sentences: int, maximum: int) -> int:
    return max(3, min(maximum, math.ceil(n_sentences / 12)))


def topic_headings(sents: list[dict], limit: int = 10) -> list[dict]:
    """Distinct real section headings in document order, each with the chunk where the section starts."""
    out, seen = [], set()
    for s in sents:
        label = (s["label"] or "").strip()
        if (not label or label in seen or label.startswith(("Passage starting", "Sheet:", "Columns"))
                or not good_heading(label)):
            continue
        seen.add(label)
        out.append({"label": label, "chunk": s["chunk"]})
        if len(out) >= limit:
            break
    return out
