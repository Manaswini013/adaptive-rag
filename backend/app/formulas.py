"""Source-first equation search, including figures on PDFs that also have text."""
from __future__ import annotations

import hashlib
import io
import re
import time
from functools import lru_cache

from .discovery import indexed, original_path, source_response, unavailable
from .ingestion import _assemble, _clean, strip_repeated_lines
from .shortcuts import _HEADER
from .text_utils import content_terms, looks_like_injection

_QUERY = re.compile(r"\b(?:formulae?|formulas|formule|formuls|equations?|formlas?)\b", re.I)
_FILLER = set(content_terms("what whats which give show find list tell explain need want share provide some common "
                            "important basic different related finding available mathematical math maths all any more please "
                            "document documents attached uploaded pdf book file example examples used use calculate calculating "
                            "following above topic section here there respective relevant shortcut shortcuts"))
_ASSIGN = re.compile(r"(?:^|;)\s*([A-Za-z](?:\.?[A-Za-z]){0,2})\s*=\s*(\d+(?:\.\d+)?)\s*(?=;|$)")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_OPERATION = re.compile(r"[+\-–−×*/÷^√²³]|(?<=\d)\s*[xX]\s*(?=\d)|\)\s*\(")
_EQ = re.compile(r"^([^=;?]{1,65}?)\s*=\s*([^=;?]{2,160})(?:[=;]|$)")
_FIGURE_CLUE = re.compile(r"\b(?:equation|formula|percentage|interest|ratio|speed|distance|area|volume|"
                          r"algebra|average|probability|calculate|calculation|profit|loss|discount|rate)\b", re.I)


def _topics(text):
    text = re.sub(r"(?i)\bp\s*&\s*l\b", "profit and loss", text)
    text = re.sub(r"(?i)\bgains?\b", "profit", text)
    text = re.sub(r"(?i)\b(?:pct|percent)\b", "percentage", text)
    return set(content_terms(text))


@lru_cache(maxsize=12)
def _pdf_layout(path, stamp, size):
    """Cache offsets and image numbers only. No extracted user text or pixels stay here."""
    from pypdf import PdfReader
    reader = PdfReader(path)
    texts, figures = [], []
    for page in reader.pages:
        texts.append(_clean(page.extract_text() or ""))
        indices = []
        resources = page.get("/Resources")
        objects = resources.get_object().get("/XObject") if resources else None
        if objects:
            objects = objects.get_object()
            for i, name in enumerate(page.images.keys()):
                if not isinstance(name, str) or name not in objects:
                    continue
                obj = objects[name].get_object()
                w, h = int(obj.get("/Width", 0)), int(obj.get("/Height", 0))
                if w >= 130 and h >= 22 and w >= 1.35 * h and w * h <= 4_000_000:
                    indices.append(i)
        figures.append(tuple(indices[:3]))
    full, spans = _assemble(strip_repeated_lines(texts)[0])
    return hashlib.sha256(full.encode()).digest(), tuple((*s, v) for s, v in zip(spans, figures))


def figure_png(path, page, index):
    """Return the original PDF figure, preserving fractions, exponents and signs."""
    from pypdf import PdfReader
    if page < 1 or index < 0:
        raise IndexError
    stat = path.stat()
    _, spans = _pdf_layout(path, stat.st_mtime_ns, stat.st_size)
    if index not in spans[page-1][3]:
        raise IndexError
    image = PdfReader(path).pages[page-1].images[index].image
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _pages(engine, doc, text):
    if doc["filename"].lower().endswith(".pdf"):
        try:
            path = original_path(engine, doc["id"])
            if path:
                stat = path.stat()
                signature, spans = _pdf_layout(path, stat.st_mtime_ns, stat.st_size)
                # Never attach pixels from a different revision or an unmatched OCR layer.
                if signature == hashlib.sha256(text.encode()).digest():
                    return spans
        except Exception:
            pass
    return [(None, 0, len(text), ())]


def _math(line):
    match = _EQ.match(line)
    if not match:
        return None
    lhs, rhs = [s.strip() for s in match.groups()]
    if not re.search(r"[A-Za-zΑ-ω]", lhs) or not _OPERATION.search(rhs):
        return None
    if re.match(r"^(?:[x×*/÷]|[-–]\s)", rhs) or re.search(r"[-+*/×÷]$", rhs):
        return None
    if len(rhs.split()) > 16 or "://" in rhs:
        return None
    return lhs, rhs


def _symbolic(lhs, rhs, assignments):
    """Undo only unambiguous numeric substitutions within a single worked example."""
    if not re.fullmatch(r"[\d., \t()/*×÷\[\]+–−xX-]+", rhs):
        return None
    nums = set(_NUMBER.findall(rhs))
    # Never rewrite constants like the percentage multiplier as variables.
    if len(nums) < 2 or "100" in assignments or nums - {"100"} != set(assignments):
        return None
    if len(assignments) < 2 or len(set(assignments.values())) != len(assignments) or any(not v for v in assignments.values()):
        return None
    if any(rhs.count(a) != rhs.count(b) for a, b in (("(", ")"), ("[", "]"))):
        return None
    rhs = re.sub(r"\s*([xX×*/÷+–−-])\s*", lambda m: " " + m[1].translate(str.maketrans("xX*–-", "×××−−")) + " ", rhs)
    rhs = _NUMBER.sub(lambda m: assignments.get(m[0], m[0]), rhs)
    return f"{lhs} = {rhs}"


def _code(value):
    tick = chr(96)
    return tick + value.replace(tick, "").replace("[[", "[ [") + tick


def _lines(text, start, end):
    for match in re.compile(r"(?m)^[ \t]*\S[^\n]*").finditer(text, start, end):
        line = match[0].strip()
        if not looks_like_injection(line):
            yield match.start() + len(match[0]) - len(match[0].lstrip()), line


def _candidates(engine, doc, wanted):
    doc_id = doc["id"]
    text = engine.full_texts([doc_id]).get(doc_id, "")
    if not wanted <= _topics(text):
        return
    chunks = indexed(engine, doc_id)
    for page, start, end, pictures in _pages(engine, doc, text):
        active = [r for r in chunks if r["char_start"] < end and r["char_end"] > start]
        if not active:
            continue

        def owner(offset, line):
            return next((r for r in active if r["char_start"] <= offset and r["char_end"] >= offset + len(line)
                         and line in r["text"]), None)

        lines = list(_lines(text, start, end))
        if not lines:
            continue
        head = next((i for i, (_, s) in enumerate(lines[:3]) if _HEADER.match(s)), None)
        if head is not None and head + 1 < len(lines):
            heading = _HEADER.match(lines[head][1])[2].strip()
            offset, title = lines[head + 1]
        else:
            offset, title = lines[0]
            heading = title.strip("# ")
        source_title = title
        title = title.strip("# ").rstrip(".")
        primary, secondary = _topics(title), _topics(heading)
        early = _topics(" ".join(s for _, s in lines[2:6]))
        on_topic = wanted == secondary or wanted <= primary or (wanted <= (secondary | primary) and wanted <= (early | primary))
        if head is not None and not on_topic:
            continue
        if pictures:
            lead = " ".join(s for _, s in lines[:8])
            if not (any(_math(s) for _, s in lines) or re.search(r"(?i)\b(?:formula|equation)s?\b", lead)
                    or (head is not None and _FIGURE_CLUE.search(lead))):
                pictures = ()
        if not on_topic or len(title) > 135:
            pictures = ()
        score = (6 if wanted and wanted <= primary else 0) + len(wanted & primary)
        if wanted and wanted <= secondary:
            score += 6
        assignments, assignment_lines = {}, []
        derived, direct, worked = [], [], []
        for pos, line in lines:
            row = owner(pos, line)
            if not row or re.match(r"(?i)^(?:question|answer|example)\b", line):
                assignments, assignment_lines = {}, []
                continue
            pairs = _ASSIGN.findall(line)
            if pairs and not _math(line):
                for name, num in pairs:
                    assignments[num] = None if num in assignments else name
                assignment_lines.append(line)
                continue
            eq = _math(line)
            if not eq:
                if len(assignment_lines) > 5 or (not re.search("substitut", line, re.I) and len(line) > 12):
                    assignments, assignment_lines = {}, []
                continue
            lhs, rhs = eq
            local = _topics(line)
            related = wanted <= local or (on_topic and (head is not None or
                                                      (len(lines) <= 12 and "=" not in title)))
            if related:
                symbolic = _symbolic(lhs, rhs, assignments)
                if symbolic and all(v in row["text"] for v in assignment_lines):
                    derived.append((row, [*assignment_lines, line], symbolic))
                elif re.search(r"[a-wyzA-WYZΑ-ω]|(?<!\d)\bx\b(?!\s*\d)", rhs) and not re.search(r"\d{3,}", rhs):
                    direct.append((row, [line], f"{lhs} = {rhs}"))
                elif wanted and not pictures:
                    worked.append((row, [line], line))
            assignments, assignment_lines = {}, []
        options = derived or direct or worked
        kind = "From the example" if derived else ("Example" if not direct else "")
        if not pictures and not options:
            continue
        # For equation lists, title/section and equation are frequently in different chunks.
        # Cite the exact equation, including all assignments used for any substitutions.
        if not pictures and head is None:
            for row, quotes, expr in options[:30]:
                display = (kind + " · " if kind else "") + _code(expr)
                yield (8 if not kind else 5), expr, dict(row=row, page=page, quotes=quotes, display=display)
            continue
        parts, support = [], {}
        if options:
            row = options[0][0]
            quotes = []
            for r, q, expr in options[:3]:
                if r["id"] == row["id"]:
                    quotes.extend(q)
                else:
                    support.setdefault(r["id"], (r, []))[1].extend(q)
                parts.append((kind + " · " if kind else "") + _code(expr))
        else:
            row = owner(offset, source_title)
            if not row:
                continue
            quotes = [source_title]
        # Keep short source definitions and constraints with a displayed figure.
        if pictures or derived:
            glossary = []
            for off, line in lines[2:]:
                if len(line) > 105 or not re.match(
                        r"(?i)^(?:[a-z](?:\.?[a-z])?\s+[–—=-]\s+[a-z]|shortcut applicable only|only when)", line):
                    continue
                ref = owner(off, line)
                if not ref:
                    continue
                if ref["id"] == row["id"]:
                    quotes.append(line)
                else:
                    support.setdefault(ref["id"], (ref, []))[1].append(line)
                glossary.append(engine._escape_md(line))
                if len(glossary) == 3:
                    break
            if glossary:
                parts.append(" · ".join(v.rstrip(".") for v in glossary))
        display = "**" + engine._escape_md(title) + "**"
        if parts:
            display += "  \n" + "  \n".join(parts)
        elif pictures:
            display += " · See the original figure below"
        ranking = score + (12 if derived else 4 if direct else 0) + (6 if pictures else 0)
        yield ranking, heading, dict(row=row, quotes=list(dict.fromkeys(quotes)), display=display, title=title,
                                     indices=pictures, page=page, support=list(support.values()))


def lookup(engine, query, docs, profile, broaden):
    calculation = re.match(r"(?i)^how (?:do (?:i|we)|can (?:i|we)|to) (?:calculate|compute|find)\s+", query)
    if calculation and not re.search(r"\d", query):
        query = "formula for " + query[calculation.end():]
    if not _QUERY.search(query) or re.search(r"(?i)\b(?:how many|define|meaning of|who|invented|why)\b", query):
        return None
    start = time.perf_counter()
    wanted = _topics(_QUERY.sub(" ", query)) - _FILLER
    candidates = [c for d in engine._in_scope_documents(docs) for c in _candidates(engine, d, wanted)]
    candidates.sort(key=lambda c: -c[0])
    if wanted and candidates and candidates[0][2].get("indices"):
        # Prefer a chapter dedicated to the complete topic over unrelated worked examples.
        chapters = {g for _, g, item in candidates if wanted <= _topics(g) and item.get("indices")}
        if chapters:
            candidates = [c for c in candidates if c[1] in chapters or not c[2].get("page")]
    chosen, seen = [], set()
    for score, group, item in candidates:
        key = item["display"] if wanted else group.lower()
        if key in seen:
            continue
        seen.add(key)
        chosen.append(item)
        if len(chosen) >= (20 if broaden or re.search(r"(?i)\ball\b", query) else 5):
            break
    if not chosen and calculation:
        return None
    if not chosen:
        return unavailable(engine, profile, "formula_lookup",
                           "I couldn't find an equation for that topic in the selected files. Try another topic or select a different file.")
    intro = "Here are example formulas from the selected files.\n\n" if not wanted and len(chosen) > 1 else ""
    return source_response(engine, profile, "formula_lookup", start, chosen, "Equation or figure on the cited page",
                           "Original source figures and equations. Reconstructed expressions are labeled.", intro)
