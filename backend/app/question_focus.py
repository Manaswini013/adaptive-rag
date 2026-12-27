"""Separate question formatting from evidence and detect missing operands.

No generated answer is used to fill a missing operand. An unnumbered follow-up
may reuse the parameters of one successful calculation in the current scope.
"""

from __future__ import annotations

import re

# Only strip a list marker followed by a question or command. Leave decimal
# operands, prices, dates, versions, numbered shortcuts and page numbers intact.
_PREFIX = re.compile(
    r"^\s*(?:(?:q(?:uestion)?\s*#?\s*)?\d{1,4}\s*[.)\]:]|\(\d{1,4}\)|q\d{1,4}\s+-)\s*"
    r"(?=(?:please|pls|what|wht|wts|whats|why|when|where|how|which|who|can|could|does|do|is|are|"
    r"give|tell|show|explain|define|identify|find|describe|summari[sz]e|compare|contrast|list|"
    r"compute|calculate|determine|state|write|name|derive|prove|solve|the (?:pdf|book|guide))\b)",
    re.I,
)
_CREDIT = re.compile(
    r"(?:[,.;]?\s+)(?:(?:and|also|please)\s+)*(?:(?:cite|include|mention|provide|give|show)\s+"
    r"(?:(?:the|its|your|a)\s+)?(?:sources?|citations?|references?|page numbers?|source pages?)"
    r"|with\s+(?:a\s+)?(?:source |page )?(?:citations?|references?|sources?|page numbers?)"
    r"|cite\s+(?:it|the source)\s+(?:too|as well))\s*[.?!]*$",
    re.I,
)
_ASK = re.compile(
    r"^(?:(?:and |so |then |please )*(?:(?:what|which) (?:is|was|are|will be|would be)|"
    r"what about|how about|how (?:do|can) (?:i|we) (?:get|find|calculate)|(?:give|show|tell) (?:me|us)|"
    r"find|calculate|compute|determine|give|show|tell|explain|state|provide|write) )?"
    r"(?:(?:me|the|its|their|that|this|our|final|required|resulting|correct|exact|new|desired) )*"
)
_MEASURES = re.compile(
    r"(?:ratio|proportion|percentage|percent|rate|cost|price|amount|value|speed|distance|"
    r"average|difference|probability|total|profit|loss|weight|duration|age|quantity|sum|result|answer|"
    r"solution|method|equation|formula|number|output|length|deadline|date|count)(?: please| here| now)?$"
)
_CODE = re.compile(
    r"(?:(?:what (?:does|is)|explain|describe|how does|show me|what will) )?"
    r"(?:(?:the|this|that|above|following|given|below) )+(?:code|program|snippet|function|line|command)"
    r"(?: do| work| print| return| mean| output| doing| here| used for)?$",
    re.I,
)


def clean(q):
    q = _PREFIX.sub("", q, count=1)
    # A request to cite a source adds no terms to the mathematical topic.
    if re.search(r"(?i)\b(?:formula\w*|equations?)\b", q):
        q = _CREDIT.sub("", q).strip()
    return q


def numbered(q):
    return bool(_PREFIX.match(q))


def missing(q):
    """Return a targeted question for a bare result request. Specific queries pass through."""
    lower = " ".join(q.casefold().strip(" .!?").split())
    # "How do I calculate distance?" requests a method, not a result.
    if re.match(r"how (?:do (?:i|we)|can (?:i|we)|to) (?:find|calculate|compute) ", lower):
        return None
    lower = re.sub(
        r" (?:between them|of (?:these|those|them|it)|in (?:this|that) case|for (?:this|that|it))$",
        "",
        lower,
    )
    if _CODE.fullmatch(lower):
        return "Which code do you mean? Paste the snippet or name the function and its page."
    subject = _ASK.sub("", lower, count=1)
    # Standalone topic names and requests for definitions are searches.
    if re.fullmatch(
        r"(?:what is|explain|define) (?:speed|profit|loss|distance|average|cost|probability|percentage|duration|weight|length)",
        lower,
    ):
        return None
    if lower in ("ratio", "ratio please", "ratio pls", "the ratio"):
        return (
            "Which quantities do you want the ratio of? Please give both values or identify the example."
        )
    if subject == lower or not _MEASURES.fullmatch(subject):
        return None
    if subject.startswith(("ratio", "proportion")):
        return "Which two quantities should I compare, and in what order? You can also give the example or page number."
    if subject.startswith(("formula", "equation", "method")):
        return "Which topic or worked example do you need the formula or method for?"
    return "Which example or quantities do you mean? Please give the topic, values or page number."


def prior_ratio(q, history, docs, standalone):
    """A single previous replacement calculation supplies both volumes and the order."""
    if (
        standalone
        or not history
        or history[-1].get("ignore_study")
        or history[-1].get("role") != "assistant"
    ):
        return None
    prev = history[-1].get("study_state") or {}
    if not _ASK.sub("", q.lower().strip(" .!?"), count=1).startswith("ratio"):
        return None
    if prev.get("kind") == "passages" and len(prev.get("refs", [])) == 1:
        source = prev["refs"][0][0]
        return source if not docs or source in docs else None
    if prev.get("kind") != "replacement" or (docs and prev.get("doc") not in docs):
        return None
    return prev["doc"]


def clarified(q, history):
    """Bind a short reply to the preceding clarification only. Never carry over answers."""
    if not history or history[-1].get("role") != "assistant" or len(q) > 88 or "?" in q:
        return q
    topic = history[-1].get("pending_topic")
    if not topic or re.search(
        r"(?i)\b(?:why|when|what|where|how|give|show|find|explain|which|compare|calculate|who|ratio|formula|code|define)\b",
        q,
    ):
        return q
    fragment = re.sub(r"(?i)^(?:i mean |for |the )+", "", q.strip(" ."))
    if topic == "ratio":
        if re.fullmatch(r"(?i)(?:page|pg\.?|shortcut)\s*#?\s*\d{1,5}", fragment):
            return "What is the ratio on " + fragment + "?"
        if re.fullmatch(r"(?i)[a-z][\w -]{0,32}? (?:and|to|versus|vs) [a-z][\w -]{0,32}", fragment):
            return (
                "What is the ratio between "
                + re.sub(r"(?i) (?:to|versus|vs) ", " and ", fragment, count=1)
                + "?"
            )
        if re.fullmatch(r"(?i)[a-z][\w -]{0,46} (?:example|exercise|problem|mixture)", fragment):
            return "What is the ratio in the " + fragment + "?"
    elif topic == "formula" and re.fullmatch(r"(?i)[a-z]+(?: [a-z]+){0,4}", fragment):
        return "Give the formula for " + fragment
    return q
