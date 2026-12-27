"""Conservative cross-document comparisons of explicit, short factual statements."""

from __future__ import annotations

import datetime
import re
import time
from collections import defaultdict
from decimal import Decimal

from . import discovery
from .text_utils import content_terms, looks_like_injection

_STATEMENT = re.compile(
    r"^(?P<subject>[\w][\w ',’/()&.-]{1,88}?)"
    r"(?:\s+(?:is|are|was|were|equals?|lasts?|costs?|has|will be)\s+|\s*[:=]\s*)"
    r"(?P<value>[^;\n!?]{1,88})$",
    re.IGNORECASE,
)
_PERSON = re.compile(r"^([A-Z][\w.'-]+(?: [A-Z][\w.'-]+){0,4}) (leads|manages|heads|directs) (.+)$")
_MEASURE = re.compile(
    r"(?:for |exactly )?(?P<currency>USD|EUR|INR|Rs\.?|[$€₹£])?\s*"
    r"(?P<num>-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*"
    r"(?P<unit>%|[a-z]{1,18})?",
    re.IGNORECASE,
)
_TIME = {"second": 1, "minute": 60, "hour": 3600, "day": 86400, "week": 604800}
_FACT = re.compile(
    r"\b(?:head|leader|lead|director|manager|owner|founder|president|ceo|chair|capital|"
    r"location|city|headquarters|venue|address|status|contact|code|version|name|colour|color)\b",
    re.IGNORECASE,
)
_SKIP = re.compile(
    r"\b(?:compare|difference|compute|calculate|example|formula|equation|quote|page|"
    r"explain|how to|why|if|unless|between|sum|total of|summari[sz]e|instead|versus)\b",
    re.IGNORECASE,
)


def _value(value, subject):
    text = re.sub(r"\s+", " ", value.lower().strip(" ."))
    if text in {
        "allowed",
        "permitted",
        "enabled",
        "yes",
        "true",
        "available",
        "required",
        "mandatory",
        "not allowed",
        "prohibited",
        "forbidden",
        "not permitted",
        "disabled",
        "no",
        "false",
        "unavailable",
        "not available",
        "not required",
        "optional",
    }:
        for kind, positive, negative in [
            (
                "permission",
                {"allowed", "permitted"},
                {"not allowed", "prohibited", "forbidden", "not permitted"},
            ),
            ("enabled", {"enabled"}, {"disabled"}),
            ("state", {"true", "yes"}, {"false", "no"}),
            ("availability", {"available"}, {"unavailable", "not available"}),
            ("requirement", {"required", "mandatory"}, {"not required", "optional"}),
        ]:
            if text in positive | negative:
                return kind, text in positive
    match = _MEASURE.fullmatch(text)
    if match:
        unit = (match["unit"] or "").removesuffix("s")
        value = Decimal(match["num"].replace(",", ""))
        currency = (match["currency"] or "").rstrip(".")
        currency = {"rs": "inr", "₹": "inr", "€": "eur", "$": "usd"}.get(currency, currency)
        if unit in _TIME and not currency:
            return "seconds", value * _TIME[unit]
        if unit in {"month", "year"} and not currency:
            return "months", value * (12 if unit == "year" else 1)
        return ("number", currency, unit), value
    if re.search(r"\d{4}", text):
        date = text.removeprefix("on ").replace(",", "")
        for fmt in ("%Y-%m-%d", "%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y"):
            try:
                return "date", datetime.datetime.strptime(date, fmt).date()
            except ValueError:
                continue
    if _FACT.search(subject) and re.fullmatch(r"[\w.'-]+(?: [\w.'-]+){0,4}", text):
        return "label", text
    return None


def _terms(text):
    return frozenset(
        content_terms(
            re.sub(
                r"(?i)\b(?:what|when|where|who|how|long|much|many|tell|me|please|according|documents?|files?|"
                r"period|duration|costs?|lasts?|does|say|give|which|is|the|of|for)\b",
                " ",
                text,
            )
        )
    )


def check(engine, query, docs, profile):
    if (
        len(query) > 220
        or _SKIP.search(query)
        or looks_like_injection(query)
        or len(engine._in_scope_documents(docs)) < 2
    ):
        return None
    terms = _terms(query)
    if not terms:
        return None
    start = time.perf_counter()
    hits = engine.retriever.bm25(query, 60, docs)
    groups = defaultdict(dict)
    for hit in hits:
        row = hit.chunk
        if row.get("index_status") != "indexed" or (docs and row["document_id"] not in docs):
            continue
        for line in re.split(r"\n|(?<=[.!?])\s+(?=[A-Z0-9])", row["text"]):
            line = line.strip()
            claim = line.strip(" .•*-")
            if len(claim) > 175 or _SKIP.search(claim) or looks_like_injection(claim):
                continue
            m = _STATEMENT.fullmatch(claim)
            person = _PERSON.fullmatch(claim)
            if person:
                subject, value = "lead " + person[3], person[1]
            elif m:
                subject, value = m["subject"], m["value"]
            else:
                continue
            # Keep the actual subject and property together. Distinct dates,
            # plans, products and currencies cannot be treated as contradictions.
            subject_key = re.sub(r"(?i)^(?:the|a|an) ", "", subject).casefold()
            if not (_terms(subject) <= terms <= _terms(subject + " " + value)):
                continue
            pair = _value(value, subject)
            if pair is None:
                continue
            kind, normal = pair
            # Only exact attribute matches, except a yes/no predicate in the question.
            if terms != _terms(subject) and not (
                kind in {"permission", "requirement", "availability", "enabled"}
                and terms == _terms(subject + " " + value.replace("not ", ""))
            ):
                continue
            key = (subject_key, kind)
            groups[key].setdefault((row["document_id"], normal), (row, line))
    for claims in groups.values():
        # If a document gives several values, it may describe multiple cases.
        # Do not present two cases from one file as a cross-file disagreement.
        if len({doc for doc, _ in claims}) != len(claims) or len({v for _, v in claims}) < 2:
            continue
        # Do not resolve version order or trust by upload time.
        items = []
        for normal in dict.fromkeys(v for _, v in claims):
            row, line = next(info for (_, v), info in claims.items() if v == normal)
            items.append(
                {
                    "row": row,
                    "quotes": [line],
                    "display": f"**{engine._escape_md(row['filename'])}**  \n{engine._escape_md(line)}",
                }
            )
            if len(items) == 6:
                break
        return discovery.source_response(
            engine,
            profile,
            "source_conflict",
            start,
            items,
            "The same field has different source values",
            "Compared explicit statements across selected files",
            "**The sources give different values.** Select the file that applies to your question.\n\n",
            distinct_values=len({v for _, v in claims}),
        )
    return None
