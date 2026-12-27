"""Small, evidence-first queries about APIs, operations and technical definitions.

Expansions are retrieval hints. The answer and its quotes are copied only from
indexed passages. A function under discussion must be named in the evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import time

from . import discovery
from .text_utils import normalized, stem, looks_like_injection, split_sentences_with_offsets

_EXPANSIONS = {
    "ai": "artificial intelligence",
    "ml": "machine learning",
    "nlp": "natural language processing",
    "api": "application programming interface",
    "sql": "structured query language",
    "rag": "retrieval augmented generation",
    "dbms": "database management system",
}
_ABBR = re.compile(r"\b(" + "|".join(_EXPANSIONS) + r")\b", re.I)
_CALL = re.compile(r"(?<![\w.])([a-zA-Z_]\w*(?:\.\w+)*)\s*\(\s*\)")
_OPERATION = re.compile(r"\b(add|append|insert|remove|delete|sort|reverse|extend|push|pop)\b", re.I)
_CONTAINER = re.compile(
    r"\b(list|array|stack|queue|set|tuple|dictionary|sequence|collection|vector)s?\b", re.I
)
_TYPES = re.compile(
    r"\b(?:programming )?(?:language|library|framework|tool|package|platform|database|protocol|algorithm|model|module)\b",
    re.I,
)
_ACTIONS = {
    "add": ("add", "append", "insert", "push"),
    "insert": ("insert", "add", "append"),
    "append": ("append", "add"),
    "push": ("push", "add"),
    "pop": ("pop",),
    "remove": ("remove", "delete", "pop", "discard"),
    "delete": ("delete", "remove", "discard"),
}
_IGNORE = set(
    (
        "what which that is are do does a an the of it in used for as can commonly widely often typically mainly usually "
        "to using use and or also suitable supports used help me name identify tell both with"
    ).split()
)


@dataclass(frozen=True)
class Plan:
    kind: str
    key: str
    hint: str
    terms: frozenset = frozenset()
    container: str = ""


def expand(q):
    return _ABBR.sub(lambda m: _EXPANSIONS[m[1].casefold()], q)


def _terms(q):
    return {stem(t) for t in re.findall(r"\b\w+\b", normalized(expand(q))) if t not in _IGNORE}


def plan(query):
    if len(query) > 500 or looks_like_injection(query):
        return None
    q = normalized(query).strip(" .!?").replace("`", "")
    calls = _CALL.findall(q)
    if len(calls) == 1:
        rest = _CALL.sub(" ", q)
        rest = re.sub(
            r"\b(?:what|why|is|are|can|could|how|we|it|use|used|using|do|does|the|a|an|of|to|in|for|"
            r"purpose|function|method|meaning|call|command|work|working|explain|describe|define|"
            r"tell|me|you|please|role|builtin|built-in|by|and|example|with|give|show)\b",
            " ",
            rest,
        )
        qualifier = re.findall(r"\w+", rest)
        if not qualifier or (
            len(qualifier) == 1 and qualifier[0] in {"python", "java", "javascript", "cpp"}
        ):
            return Plan("call", calls[0], calls[0] + "() function method", frozenset(qualifier))
        return None
    op = _OPERATION.search(q)
    target = _CONTAINER.search(q)
    if (
        op
        and target
        and not calls
        and len(_OPERATION.findall(q)) == 1
        and len(_CONTAINER.findall(q)) == 1
    ):
        action = op[1]
        container = target[1]
        if re.search(
            r"\b(?:not|without|except|instead|between|multiple|all|each|avoid|compare|why)\b", q
        ):
            return None
        # Preserve extra constraints such as position, language, or a value.
        extra = _terms(_CONTAINER.sub(" ", _OPERATION.sub(" ", q))) - _terms(
            "how could would I you please we another existing new single one into from my this current "
            "element value item method function at by on command"
        )
        if action in ("add", "insert") and ("position" in q or "index" in q or "middle" in q):
            action = "insert"
            extra -= _terms("specified particular given specific certain index position middle")
            extra.add("position")
        if "end" in q or "last" in q:
            extra -= _terms("end last")
            extra.add("end")
        return Plan(
            "operation",
            action,
            container + " " + " ".join(_ACTIONS.get(action, (action,))) + " element item",
            frozenset(extra),
            container,
        )
    kind = _TYPES.search(q)
    if (
        kind
        and re.match(r"(?:which|what|identify|name|tell me)\b", q)
        and re.search(r"\b(?:used|uses|use|supports|for)\b", q)
    ):
        wanted = _terms(q)
        if len(wanted) >= 3:
            return Plan("description", kind[0], expand(q), frozenset(wanted))
    return None


def _call_pattern(name):
    prefix = r"(?<!\w)" if "." not in name else r"(?<![\w.])"
    return re.compile(prefix + re.escape(name) + r"\s*\([^()\n]{0,70}\)", re.I)


def score(spec, text, context=""):
    """Score a sentence. Every word used to identify a concept must be present."""
    if not text.strip() or looks_like_injection(text):
        return 0
    line = normalized(text)
    words = _terms(line)
    if spec.kind == "call":
        exact = _call_pattern(spec.key).search(line)
        if not exact and not re.search(
            r"\b" + re.escape(spec.key) + r"\s+(?:function|method|command)\b", line
        ):
            return 0
        if spec.terms and not spec.terms <= _terms(context + " " + text):
            return 0
        remainder = _call_pattern(spec.key).sub("", line)
        if not re.search(r"\b(?:\w{3,})\s+\w+", remainder) or re.match(
            r"^(?:what|which|how|why)\b", line
        ):
            return 0
        if _CALL.search(line) and _CALL.search(line)[1].split(".")[-1] != spec.key.split(".")[-1]:
            return 0
        return (
            3
            + bool(exact)
            + bool(
                re.search(r"\b(?:function|method|command|returns?|reads?|takes?|used|accepts?)\b", line)
            )
        )
    if spec.kind == "description":
        if not spec.terms <= words or not re.search(r"\b(?:is|are|used|supports|can|provides)\b", line):
            return 0
        if re.match(r"^(?:which|what|how|why)\b", line) or re.search(r"\b(?:not|never|cannot)\b", line):
            return 0
        return len(spec.terms) + 1
    if not re.search(r"\b" + spec.container + r"s?\b", line) and not re.search(
        r"(?i)\b" + spec.container + r"s?\b", context
    ):
        return 0
    if re.search(r"\b(?:not|never|cannot)\b", line):
        return 0
    if "index" in words:
        words.add("position")
    if "last" in words or "append" in words:
        words.add("end")
    if not spec.terms <= words | _terms(context):
        return 0
    verbs = _ACTIONS.get(spec.key, (spec.key,))
    matches = [v for v in verbs if re.search(r"\b" + v + r"(?:s|ed|ing)?\b", line)]
    if not matches:
        return 0
    if spec.key in ("append", "push") and spec.key not in matches and "end" not in words:
        return 0
    if (
        "position" in spec.terms
        and "position" not in words
        or "end" in spec.terms
        and "end" not in words
    ):
        return 0
    if not re.search(
        r"\b(?:items?|elements?|values?|entries|objects?|list|array|sets?|stack|queue|collection|sequence|dictionary|vector)\b",
        line,
    ) and not any(_call_pattern(v).search(line) for v in matches):
        return 0
    return (
        2
        + 2 * (spec.key in matches)
        + bool(_CALL.search(line))
        + bool(re.search(r"\b" + spec.container + r"s?\b", line))
    )


def _units(page):
    """Keep line boundaries for code. Join only continuations of a sentence."""
    lines = [v.strip() for v in page.text.splitlines() if v.strip()]
    title = ""
    for i, line in enumerate(lines):
        if looks_like_injection(line):
            title = ""
            continue
        if (
            len(line) <= 55
            and not line.endswith((".", "?", "!"))
            and len(line.split()) <= 6
            and not _CALL.search(line)
        ):
            title = line
        for a, b in split_sentences_with_offsets(line):
            if (
                b == len(line)
                and i + 1 < len(lines)
                and len(line) > 45
                and not re.search(r"[.?!;]$", line)
                and lines[i + 1][:1].islower()
            ):
                continue
            yield [line[a:b]], title
        parts = [line]
        for continuation in lines[i + 1 : i + 4]:
            end = parts[-1]
            if (
                re.search(r"[.?!;]$", end)
                or looks_like_injection(continuation)
                or not (len(end) > 45 or _CALL.search(end) or continuation[:1].islower())
                or (_CALL.search(end) and _CALL.search(continuation))
            ):
                break
            parts.append(continuation)
            # Do not crop a definition in the middle of a wrapped sentence.
            if re.search(r"[.?!;]$", continuation) or len(parts) == 4 or i + len(parts) == len(lines):
                yield list(parts), title


def lookup(engine, query, docs, profile):
    spec = plan(query)
    if not spec:
        return None
    start = time.perf_counter()
    candidates = engine.retriever.hybrid(query, 12, docs)
    if not candidates:
        return None
    keys = {c.id for c in candidates}
    indexes = engine.parents.scope(docs, query, {c.chunk["document_id"] for c in candidates})
    ranked = []
    for index in indexes:
        if index.image or index.ext in {".xlsx", ".xls", ".csv"}:
            continue
        page_ids = sorted({i for k in keys for i in index.by_chunk.get(k, ())})
        for i in page_ids:
            page = index.pages[i]
            for parts, heading in _units(page):
                text = " ".join(parts)
                if len(text) > 450:
                    continue
                weight = score(spec, text, heading + " " + index.filename.replace("_", " "))
                if not weight:
                    continue
                if not all(any(quote in c["text"] for c in page.chunks) for quote in parts):
                    continue
                item = page.item(engine._escape_md(text), quotes=parts)
                if item:
                    ranked.append((weight, -len(text), text, item))
    ranked.sort(key=lambda row: row[:2], reverse=True)
    if not ranked:
        if spec.kind == "call":
            return discovery.unavailable(
                engine,
                profile,
                "reference_notes",
                f"I couldn't find a description of {spec.key}() in the selected files. Check the function name or select the relevant notes.",
            )
        return None
    chosen = []
    for weight, _, text, item in ranked:
        if weight < ranked[0][0] - (2 if spec.kind == "operation" else 1) or len(chosen) >= 2:
            break
        if any(text in prev or prev in text for prev, _ in chosen):
            continue
        if chosen and spec.kind == "operation":
            # Only list alternatives when they perform distinct operations.
            calls = set(_CALL.findall(text))
            if not calls or any(calls & set(_CALL.findall(prev)) for prev, _ in chosen):
                continue
        if (
            chosen
            and spec.kind != "operation"
            and item["row"]["document_id"] == chosen[0][1]["row"]["document_id"]
        ):
            continue
        chosen.append((text, item))
    if len(chosen) > 1 and len({it["row"]["document_id"] for _, it in chosen}) > 1:
        for _, item in chosen:
            item["display"] = (
                "**" + engine._escape_md(item["row"]["filename"]) + "**  \n" + item["display"]
            )
    result = discovery.source_response(
        engine,
        profile,
        "reference_notes",
        start,
        [v for _, v in chosen],
        "Matched technical terms to source statements",
        "Original indexed text with exact source locations.",
        resolved_query=spec.hint if spec.hint != query else None,
    )
    result["details"]["steps"] = [
        dict(
            stage="reference_notes",
            reason="Checked each source statement against the requested terms",
            ranked_chunk_ids=[c.id for c in candidates],
            chunks=len(candidates),
        )
    ]
    return result
