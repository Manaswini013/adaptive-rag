"""Evidence handling: overlap removal with exact attribution, a transparent sufficiency
score, and sentence-level extractive answers where every sentence cites the chunk(s)
that contain it."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .numeric import extract_quantities, parse_row
from .text_utils import (STOPWORDS, content_terms, split_sentences_with_offsets, looks_like_injection, tokenize, stem,
                         synonym_stems, is_heading)

ANAPHORA = re.compile(r"^(this|these|those|it|its|they|their|such|that|the (previous|above|former|latter|same)|"
                      r"however|therefore|thus|in addition|furthermore|moreover|as a result|the method|the approach)\b", re.I)
SECTION_CUES = re.compile(r"\b(summari[sz]e|overview|explain|describe|outline|walk me through|all the|steps|"
                          r"whole|entire|full|section)\b", re.I)
DEFINITION_Q = re.compile(r"^\s*(what is|what are|what does|define|meaning of|what's)\b", re.I)


@dataclass
class EvidenceChunk:
    chunk: dict
    score: float
    source: str                 # vector | bm25 | hybrid | neighbor | group | graph
    reason: str = ""
    vector_sim: float | None = None
    hop: int = 0

    @property
    def id(self) -> str:
        return self.chunk["id"]


@dataclass
class Passage:
    document_id: str
    filename: str
    char_start: int | None
    text: str
    chunk_ids: list[str]
    chunks: list[dict]
    context: str = ""  # document title, filename and section heading(s): what the passage is about


@dataclass
class Assembly:
    passages: list[Passage]
    raw_chars: int
    unique_chars: int

    @property
    def duplicate_rate(self) -> float:
        return 0.0 if self.raw_chars == 0 else round(1 - self.unique_chars / self.raw_chars, 4)

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.passages)


def raw_duplicate_rate(chunks: list[dict]) -> float:
    """Fraction of characters that would be duplicated if chunk texts were concatenated
    as-is (what a naive pipeline feeds to a generator)."""
    total = sum(len(c["text"]) for c in chunks)
    if not total:
        return 0.0
    covered: dict[str, list[tuple[int, int]]] = {}
    unique = 0
    for c in chunks:
        if c.get("char_start") is None:
            unique += len(c["text"])
            continue
        covered.setdefault(c["document_id"], []).append((c["char_start"], c["char_end"]))
    for spans in covered.values():
        spans.sort()
        cur_s, cur_e = spans[0]
        for s, e in spans[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                unique += cur_e - cur_s
                cur_s, cur_e = s, e
        unique += cur_e - cur_s
    return round(1 - unique / total, 4)


def _doc_title(full_text: str | None, filename: str) -> str:
    stem_name = re.sub(r"[_\-.]+", " ", filename.rsplit(".", 1)[0])
    if full_text:
        first = full_text.strip().split("\n", 1)[0].lstrip("#").strip()
        if 0 < len(first) <= 100 and (is_heading(first, None) or full_text.strip().startswith("#")) and not looks_like_injection(first):
            return f"{first} {stem_name}"
    return stem_name


def _context(chunks: list[dict], full_texts: dict[str, str]) -> str:
    c0 = chunks[0]
    return _doc_title(full_texts.get(c0['document_id']), c0['filename'])


def assemble(chunks: list[dict], full_texts: dict[str, str], dedupe: bool = True) -> Assembly:
    """Order chunks by (document, position) and merge overlapping/adjacent chunks into
    passages using exact source offsets. Without offsets each chunk stays separate."""
    raw = sum(len(c["text"]) for c in chunks)
    if not dedupe:
        ps = [Passage(c["document_id"], c["filename"], c.get("char_start"), c["text"], [c["id"]], [c],
                      _context([c], full_texts)) for c in chunks]
        return Assembly(ps, raw, raw)
    ordered = sorted({c["id"]: c for c in chunks}.values(), key=lambda c: (c["document_id"], c["position"]))
    passages: list[Passage] = []
    run: list[dict] = []

    def flush():
        if not run:
            return
        doc = run[0]["document_id"]
        ft = full_texts.get(doc)
        if ft is not None and run[0].get("char_start") is not None:
            s, e = run[0]["char_start"], max(c["char_end"] for c in run)
            passages.append(Passage(doc, run[0]["filename"], s, ft[s:e], [c["id"] for c in run], list(run),
                                    _context(run, full_texts)))
        else:
            for c in run:
                passages.append(Passage(doc, c["filename"], c.get("char_start"), c["text"], [c["id"]], [c],
                                        _context([c], full_texts)))
        run.clear()

    for c in ordered:
        if run:
            last = run[-1]
            same_doc = last["document_id"] == c["document_id"]
            contiguous = same_doc and c["position"] == last["position"] + 1
            if not contiguous:
                flush()
        run.append(c)
    flush()
    unique = sum(len(p.text) for p in passages)
    return Assembly(passages, raw, min(unique, raw))


# ---------------------------------------------------------------- sentences

@dataclass
class Sentence:
    text: str
    passage_index: int
    index_in_passage: int
    chunk_ids: list[str]
    flagged: bool = False
    terms: set[str] = field(default_factory=set)
    context_terms: set[str] = field(default_factory=set)

    context: str = ""
    section: str = ""

    @property
    def all_terms(self) -> set[str]:
        return self.terms | self.context_terms


def passage_sentences(assembly: Assembly) -> list[Sentence]:
    out: list[Sentence] = []
    for pi, p in enumerate(assembly.passages):
        rows = {c["id"]: c for c in p.chunks}
        for si, (s, e) in enumerate(split_sentences_with_offsets(p.text)):
            text = p.text[s:e]
            if p.char_start is not None:
                abs_s, abs_e = p.char_start + s, p.char_start + e
                # A sentence fully inside one chunk cites that chunk (the first, if it sits in an
                # overlap region shared by two chunks). A sentence spanning a chunk boundary
                # cites every chunk it touches, so no text is attributed to the wrong chunk.
                containing = [c["id"] for c in p.chunks if c["char_start"] <= abs_s and abs_e <= c["char_end"]]
                cite = containing[:1] or [c["id"] for c in p.chunks
                                          if c["char_start"] < abs_e and abs_s < c["char_end"]]
            else:
                cite = p.chunk_ids
            if not cite:
                continue
            section = rows[cite[0]].get("section") or ""
            if looks_like_injection(section):
                section = ""
            context = f"{p.context} {section}".strip()
            out.append(Sentence(text, pi, si, cite, looks_like_injection(text),
                                set(content_terms(text)), set(content_terms(context)), context, section))
    return out


def _is_heading_like(text: str) -> bool:
    if re.match(r"^\s*[-•*]\s+", text) or re.search(r":\s+\S|\b(?:is|are|was|were|has|have|costs?|opens?|closes?)\b", text, re.I):
        return False
    return len(text) < 80 and text[-1:] not in ".!?\"'" and len(text.split()) <= 10


# Answer-type words ("which city", "what year") rarely appear in the evidence itself,
# so they get a low weight instead of blocking sufficiency.
ANSWER_TYPE = {"city", "country", "place", "location", "year", "date", "time", "person", "name", "organisation",
               "organization", "company", "number", "amount", "much", "many", "long", "kind", "type", "percent",
               "percentage", "day", "month", "role", "job", "title", "reason", "purpose", "happen", "position", "hold", "say", "take"}
_ANSWER_STEMS = {stem(a) for a in ANSWER_TYPE}
RELATIONAL_HINT = re.compile(r"\b(who|which|whose|that|where)\b.*\b(who|which|that|whose|of the|by the|used by|led by)\b", re.I)


ANSWER_TYPES = [
    ("quantity", re.compile(r"\bhow (much|many|long|often|far|large|big|old)\b|\bwhat (percentage|percent|number|amount|share)\b|\bby how much\b", re.I)),
    ("date", re.compile(r"^\s*when\b|\b(what|which) (year|date|month|day)\b|\bsince when\b", re.I)),
    ("person", re.compile(r"^\s*who\b|\b(which|what) (person|scientist|engineer|researcher|biologist|employee)\b", re.I)),
    ("place", re.compile(r"^\s*where\b|\b(which|what) (city|country|place|town|location|region)\b|\bin which (city|country|town|region)\b", re.I)),
]
_NUMBER_WORDS = r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twice|half|dozen|hundred|thousand|million|billion)\b"
_MONTHS = r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\b"
TYPE_PATTERNS = {
    "quantity": re.compile(r"\d|" + _NUMBER_WORDS, re.I),
    # "when" is answered by a year/month, but also by a clock time or a weekday ("closes at 5 pm", "every Monday")
    "date": re.compile(r"\b(1[5-9]\d\d|20\d\d)\b|" + _MONTHS + "|" + r"(?i:\b\d{1,2}[:.]\d{2}\b|\b\d{1,2}\s?(?:a\.?m\.?|p\.?m\.?)(?!\w)|"
                       r"\b(?:noon|midnight)\b|\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?\b|"
                       r"\b(?:daily|weekly|monthly|annually|quarterly)\b|"
                       r"\b(?:every|each) (?:day|week|month|year|quarter|morning|evening|night)\b)"),
    "person": re.compile(r"\b(Dr|Prof|Mr|Ms|Mrs)\.?\s+[A-Z]|\b[A-Z][a-z]+\s+[A-Z][a-z]+\b"),
    "place": re.compile(r"\b[A-Z][a-zø-ÿ]+"),
}


# Words that make a capitalised phrase an organisation/product/place rather than a person.
NON_PERSON = {"array", "project", "laboratory", "lab", "foundation", "instruments", "network", "policy", "report",
              "marine", "watch", "sea", "university", "institute", "company", "programme", "program", "grant",
              "fjord", "island", "ocean", "centre", "center", "department", "ministry", "agency", "net", "inc",
              "ltd", "corporation", "system", "phase", "section", "table", "figure", "norway", "india", "australia"}
_NAME = re.compile(r"\b(?:Dr|Prof|Mr|Ms|Mrs)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?|\b[A-Z][a-z]+\s+[A-Z][a-z]+\b")
_PLACE = re.compile(r"\b[A-Z][a-zA-Zø-ÿ]{2,}\b")


def type_found(atype: str | None, text: str, query: str) -> bool:
    """Does `text` contain the kind of thing the question asks for, beyond what the
    question already names? (number, date, person name, place name)"""
    if atype is None:
        return True
    qlow = query.lower()
    if atype == "quantity":
        if re.search(r"\b(money|euros?|rupees?|dollars?|pounds?)\b", query, re.I):
            return bool(re.search(r"[$₹€£]|\b(?:eur|inr|usd|gbp|euros?|dollars?|pounds?|rupees?)\b", text, re.I)
                        and re.search(r"\d|" + _NUMBER_WORDS, text, re.I))
        return any(not n.is_year for n in extract_quantities(text)) or bool(re.search(_NUMBER_WORDS, text, re.I))
    if atype == "date":
        return bool(TYPE_PATTERNS[atype].search(re.sub(r"\b\w+[-_]\d+\b", "", text)))
    if atype == "person":
        for m in _NAME.finditer(text):
            words = [w.lower().strip(".") for w in m.group(0).split()]
            if not any(w in NON_PERSON for w in words) and not all(w in qlow for w in words if w not in ("dr", "prof")):
                return True
        return False
    if atype == "place":
        # A person's capitalised name or an institution alone is not a location.
        return bool(_LOCATION.search(text) or re.search(r"\b(?:city|country|location|address|based|office)\s*:\s*\S+", text, re.I))
    return True


_LOCATION = re.compile(
    r"\b(?i:(?:located|based|situated|headquartered|founded|born|lives?|resides?|offices?|operates?)\s+"
    r"(?:in|at|near|on)|(?:is|are|was|were)\s+(?:in|near)|(?:headquarters|address)\s+(?:is|in|at))\s+\S+"
    r"|\b(?:in|near|from)\s+[A-ZÀ-ÖØ-Þ][^\W\d_]{2,}(?:,\s+[A-ZÀ-ÖØ-Þ]\w+)?")
CONJUNCTIVE = re.compile(r"(,\s*and\b|\band\s+(who|what|which|where|when|how|why|whose)\b|\?.+\?)", re.I)


def answer_type(query: str) -> str | None:
    for name, pat in ANSWER_TYPES:
        if pat.search(query):
            return name
    return None


def _phrases(text: str) -> list[str]:
    pairs = re.findall(r'["“]([^"”\n]+)["”]|(?<!\w)\'([^\'\n]+)\'(?!\w)', text)
    return [" ".join(tokenize(a or b)) for a, b in pairs if tokenize(a or b)]


_FIELD_LOOKUP = re.compile(
    r"^(?:what|which)\s+(?:(?:is|are|was|were)\s+)?(?:the\s+)?"
    r"([\w -]{1,55}?)\s+(?:of|for|under|on|in)\s+\S", re.I)


def _row_supports_field(s: Sentence, wanted: set[str]) -> bool:
    """Table rows omit empty cells. A nearby column or another row cannot answer."""
    if not wanted or not s.text.startswith("Row "):
        return True
    row = parse_row(s.text)
    if not row:
        return False
    for name, value in row[1].items():
        if not value.strip() or value.strip().casefold() in {"n/a", "null", "none", "nan", "-", "—"}:
            continue
        cols = set(content_terms(name))
        if any(term in cols or synonym_stems(term) & cols for term in wanted):
            return True
    return False


def query_profile(query: str, idf=None) -> dict:
    """Weighted query terms. Weight = normalised IDF from the BM25 corpus (rare terms
    matter more); identifiers get a bonus; answer-type words get a small weight."""
    terms = list(dict.fromkeys(content_terms(query)))
    weights: dict[str, float] = {}
    for t in terms:
        w = idf(t) if idf else 1.0
        if any(ch.isdigit() for ch in t) or "-" in t:
            w *= 1.5
        if t in _ANSWER_STEMS:
            w *= 0.25
        weights[t] = max(w, 0.05)
    # Match names in the question without allowing a different row to supply its value.
    names = [m.group() for m in re.finditer(r"\b[A-ZÀ-ÖØ-Þ][^\W_]*(?:\s+[A-ZÀ-ÖØ-Þ][^\W_]*)*", query)
             if m.start() > 0 and m.group().lower() not in STOPWORDS and len(m.group()) > 1]
    anchors = {t for t in content_terms(" ".join(names)) if t in terms}
    return {"terms": terms, "anchors": anchors, "phrases": _phrases(query), "weights": weights, "definition": bool(DEFINITION_Q.search(query)),
            "section_level": bool(SECTION_CUES.search(query)),
            "multi_part": bool(RELATIONAL_HINT.search(query)) or " and " in query.lower(),
            "critical": [t for t in terms if any(ch.isdigit() for ch in t) or "-" in t],
            "alts": {t: synonym_stems(t) for t in terms}, "answer_type": answer_type(query),
            "conjunctive": bool(CONJUNCTIVE.search(query)), "query": query}


def _matched(terms_present: set[str], profile: dict) -> set[str]:
    """Query terms covered by a set of evidence terms (directly or via a listed synonym)."""
    alts = profile.get("alts", {})
    return {t for t in profile["terms"] if t in terms_present or alts.get(t, set()) & terms_present}


def _coverage(matched: set[str], profile: dict) -> float:
    w = profile["weights"]
    total = sum(w.values())
    return 0.0 if not total else sum(v for t, v in w.items() if t in matched) / total


def _location_chain(query: str, sentences: list[Sentence], entities: dict, profile: dict,
                    matched: dict, valid_type: dict, anchored) -> list[Sentence] | None:
    """For 'where is the ... of the person who ...', require an actual path
    from the named person to the location. Unrelated cities in the same
    document must not serve as the last hop. None = not this question form."""
    if profile["answer_type"] != "place" or not re.search(r"\bwho\b", query, re.I):
        return None
    from .decompose import parse_chain
    chain = parse_chain(query)
    if not chain or chain.answer_kind != "person":
        return None
    inner = query_profile(chain.inner)
    # Inverted map makes a two- or three-sentence join inexpensive. Ignore
    # lone title-case sentence starters and generic shared words.
    links = {}
    for s in sentences:
        for ent in sorted(entities[id(s)]):
            if " " in ent or any(c.isdigit() for c in ent):
                links.setdefault(ent, []).append(s)
    paths = []
    for seed in sentences:
        if not anchored(seed) or not type_found("person", seed.text, chain.inner):
            continue
        if _coverage(_matched(seed.all_terms, inner), inner) < 0.7:
            continue
        frontier = [[seed]]
        for _ in range(3):
            new = []
            for path in frontier:
                tail = path[-1]
                if valid_type[id(tail)] and len(path) > 1:
                    cov = _coverage(set().union(*(matched[id(x)] for x in path)), profile)
                    direct = len(tail.terms & set(profile["terms"]))
                    paths.append((cov, direct, -len(path), path))
                    continue
                if len(path) == 3:
                    continue
                for ent in sorted(entities[id(tail)]):
                    if set(content_terms(ent)) <= set(inner["terms"]):
                        continue
                    for other in links.get(ent, ()):
                        if other not in path and len(new) < 64:
                            new.append(path + [other])
            frontier = new
    return max(paths, key=lambda x: x[:3])[3] if paths else []


def select_sentences(profile: dict, assembly: Assembly, entity_fn=None, max_sentences: int | None = None) -> dict:
    """Pick source sentences, favour direct matches and require a local link between
    a named subject and its value. Passage context can resolve a subject but cannot
    provide the requested measurement. Multi-hop questions can cross documents
    through a common named entity or an explicit document heading."""
    all_sents = passage_sentences(assembly)
    sents = [s for s in all_sents if not s.flagged and not _is_heading_like(s.text)]
    q, atype = profile["query"], profile.get("answer_type")
    multi = profile["multi_part"] or bool(re.search(
        r"\b(?:whose|(?:person|scientist|engineer|manager|author|researcher) who|carried by|used by)\b", q, re.I))
    limit = max_sentences or (4 if multi else 3)
    terms = set(profile["terms"])
    anchors = set(profile["critical"]) | profile.get("anchors", set())
    if entity_fn:
        # Resolve known lower-case names with the same checks as title-case names.
        for entity in entity_fn(q):
            name = set(content_terms(entity))
            if len(name) > 1 and name <= terms:
                anchors.update(name)
    direct = {id(s): _matched(s.terms, profile) for s in sents}
    matched = {id(s): _matched(s.all_terms, profile) for s in sents}
    ents = {id(s): (entity_fn(s.text) if entity_fn else set()) for s in sents}
    valid_type = {id(s): type_found(atype, s.text, q) for s in sents}
    # Identify evidence for the requested field, independent of labels like "what".
    fields = terms - anchors - _ANSWER_STEMS
    quoted = profile.get("phrases", [])
    codes = set(profile["critical"])
    focus = re.match(r"(?i)^(?:what|which)\s+(?:is\s+|are\s+)?(?:an?\s+|the\s+)?([\w-]+)", q)
    target = stem(focus.group(1).lower()) if focus else ""
    chosen: list[Sentence] = []
    covered: set[str] = set()

    def matches_phrase(s: Sentence) -> bool:
        if not quoted:
            return True
        hay = " " + " ".join(tokenize(s.text)) + " "
        return all(f" {p} " in hay for p in quoted)

    by_pos = {(s.passage_index, s.index_in_passage): s for s in all_sents}

    def anchored(s: Sentence) -> bool:
        if codes and not codes <= s.terms | set(content_terms(s.section)):
            return False
        if anchors <= s.all_terms and matches_phrase(s):
            return True
        # Resolve an explicit pronoun against its immediate safe predecessor.
        prev = by_pos.get((s.passage_index, s.index_in_passage - 1))
        return bool(prev and id(prev) in matched and ANAPHORA.match(s.text)
                    and s.context == prev.context and anchors <= prev.all_terms
                    and matches_phrase(prev))

    def shared(a: Sentence, b: Sentence) -> bool:
        if ents[id(a)] & ents[id(b)]:
            return True
        if not multi or "whose" not in q.lower():
            return False
        # An entity mentioned in a second source may be the title of the first.
        for left, right in ((a, b), (b, a)):
            for name in ents[id(left)]:
                tokens = set(content_terms(name))
                if len(tokens) >= 2 and tokens <= right.context_terms:
                    return True
        return False

    def linked(s: Sentence) -> bool:
        return any(shared(s, c) or (c.passage_index == s.passage_index and
                   abs(c.index_in_passage - s.index_in_passage) <= 3) for c in chosen)

    def quality(s: Sentence) -> float:
        d = direct[id(s)]
        sc = 0.30 * _coverage(d, profile)
        if codes and codes <= s.terms:
            sc += 0.24
        if anchors and anchors <= s.terms:
            sc += 0.12
        if atype and valid_type[id(s)] and d:
            sc += 0.22
        if atype == "place" and re.search(r"\b(?:located|based|situated|headquartered)\b", s.text, re.I):
            sc += 0.16
        if target in d and re.search(r"\b(?:called|named|known as|refers to|defined as|stands for)\b", s.text, re.I):
            sc += 0.20
        if profile["definition"] and re.search(r"\b(is|are|refers to|defined as|means)\b", s.text):
            sc += 0.05
        if profile["definition"] and d and re.search(r"^(?:The |An? )?[^.]{1,60} (?:is|are|means) ", s.text):
            left = re.split(r" (?:is|are|means) ", s.text, maxsplit=1)[0]
            if terms <= set(content_terms(left)):
                sc += 0.12
        return sc - min(0.03, 0.00003 * len(s.text))

    chain = _location_chain(q, sents, ents, profile, matched, valid_type, anchored)
    if chain is not None:
        chosen = chain
        limit = 0
    scores = {id(s): quality(s) for s in sents}
    attr = _FIELD_LOOKUP.match(q)
    wanted = set(content_terms(attr.group(1))) if attr else set()
    eligible = [s for s in sents if (multi or anchored(s)) and _row_supports_field(s, wanted)]
    for _ in range(limit):
        best, best_score = None, -1.0
        for s in eligible:
            if s in chosen:
                continue
            gain = _coverage(matched[id(s)] - covered, profile)
            link = bool(chosen) and linked(s)
            if gain < (0.02 if not chosen else 0.03 if link else 0.10):
                continue
            if chosen and not multi and not link:
                continue
            if chosen and not multi and target and target in direct[id(chosen[0])] and target not in direct[id(s)] and not atype:
                # A definition is complete when the named object has been identified.
                if re.search(r"\b(called|named|known as|refers to|defined as|stands for)\b", chosen[0].text, re.I):
                    continue
            if not multi and anchors and atype and fields and not (fields & direct[id(s)]):
                continue
            if not direct[id(s)] and fields:
                continue
            value = gain + scores[id(s)] + (0.08 if link else 0)
            if value > best_score:
                best, best_score = s, value
        if best is None:
            break
        chosen.append(best)
        covered |= matched[id(best)]
        if terms <= covered:
            break

    if chosen and atype and not any(valid_type[id(c)] for c in chosen):
        extra = [s for s in eligible if s not in chosen and valid_type[id(s)] and linked(s)
                 and direct[id(s)] and (not fields or direct[id(s)] & fields)]
        if extra:
            chosen.append(max(extra, key=lambda s: scores[id(s)]))

    # Recover an intermediate named entity if the first and last facts are
    # disconnected. The joining sentence must mention entities from BOTH sides.
    if chain is None and multi and len(chosen) > 1:
        for c in list(chosen[1:]):
            if shared(chosen[0], c) or any(shared(chosen[0], x) and shared(c, x) for x in chosen if x not in (chosen[0], c)):
                continue
            joins = [s for s in sents if s not in chosen and shared(chosen[0], s) and shared(c, s)]
            if joins and len(chosen) < limit:
                chosen.append(max(joins, key=lambda x: scores[id(x)]))

    unresolved = False
    for s in list(chosen):
        if ANAPHORA.match(s.text):
            prev = by_pos.get((s.passage_index, s.index_in_passage - 1))
            if prev is None or prev.flagged:
                unresolved = True
            elif prev not in chosen and not _is_heading_like(prev.text) and prev.context == s.context:
                chosen.append(prev)
    # Build the connected component before checking coverage. For simple questions
    # avoid borrowing either a type or an attribute from another named subject.
    comps = _components(chosen, shared)
    keep = comps[:2] if profile.get("conjunctive") else comps[:1]
    dropped = len(chosen) - sum(len(c) for c in keep)
    chosen = [s for group in keep for s in group]
    covered = set().union(*(matched[id(s)] for s in chosen))
    type_ok = any(valid_type[id(s)] for s in chosen) if atype else True
    local = any(anchored(s) and valid_type[id(s)] and (not fields or direct[id(s)] & fields)
                for s in chosen)
    if wanted and not multi and not (wanted & covered):
        local = False
    if multi:
        local = anchors <= covered and all(any(f" {p} " in " " + " ".join(tokenize(s.text)) + " "
                                             for s in chosen) for p in quoted)
    if chain is None:
        chosen.sort(key=lambda s: (s.passage_index, s.index_in_passage))
    return {"sentences": chosen, "coverage": _coverage(covered, profile), "covered": covered,
            "unresolved": unresolved, "connected": len(keep) <= 1 or bool(profile.get("conjunctive")),
            "answer_type": atype, "type_ok": type_ok, "anchored": bool(local),
            "dropped_unlinked": dropped, "candidates": all_sents,
            "flagged": sum(1 for s in all_sents if s.flagged)}


def _components(chosen: list[Sentence], shared) -> list[list[Sentence]]:
    """Group chosen sentences (in selection order) into components linked by being close
    in the same passage or sharing an entity. First component = the best sentence's."""
    parent = list(range(len(chosen)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(chosen)):
        for j in range(i + 1, len(chosen)):
            a, b = chosen[i], chosen[j]
            near = a.passage_index == b.passage_index and abs(a.index_in_passage - b.index_in_passage) <= 3
            if near or shared(a, b):
                parent[find(i)] = find(j)
    comps: dict[int, list[Sentence]] = {}
    for i, sent in enumerate(chosen):
        comps.setdefault(find(i), []).append(sent)
    return list(comps.values())


# ---------------------------------------------------------------- sufficiency

def sufficiency(query: str, assembly: Assembly, evidence: list[EvidenceChunk], query_entities: list[str],
                threshold: float, idf=None, entity_fn=None) -> dict:
    profile = query_profile(query, idf)
    sel = select_sentences(profile, assembly, entity_fn)
    all_terms: set[str] = set()
    for s in sel["candidates"]:
        if not s.flagged:
            all_terms |= s.all_terms
    present = _matched(all_terms, profile)
    term_cov = _coverage(present, profile)
    low_tokens = " " + " ".join(tokenize(" ".join(s.text for s in sel["candidates"] if not s.flagged))) + " "
    ent_found = [e for e in query_entities if (" " + " ".join(tokenize(e)) + " ") in low_tokens]
    ent_cov = len(ent_found) / len(query_entities) if query_entities else term_cov
    sims = [e.vector_sim for e in evidence if e.vector_sim is not None]
    relevance = max(0.0, min(1.0, max(sims))) if sims else (0.5 if term_cov > 0 else 0.0)
    critical_missing = [t for t in profile["critical"] if t not in sel["covered"]]

    score = 0.5 * sel["coverage"] + 0.2 * term_cov + 0.15 * ent_cov + 0.15 * relevance
    checks = {
        "score_above_threshold": score >= threshold,
        "answer_covers_question": sel["coverage"] >= 0.6,
        "sentences_connected": sel["connected"],
        "references_resolved": not sel["unresolved"],
        "identifiers_present": not critical_missing,
        "subject_and_fact_linked": sel["anchored"],
        "answer_type_found": sel["type_ok"],
        "has_terms": bool(profile["terms"]),
    }
    return {
        "score": round(score, 4), "threshold": threshold, "sufficient": all(checks.values()), "checks": checks,
        "answer_coverage": round(sel["coverage"], 4), "term_coverage": round(term_cov, 4),
        "entity_coverage": round(ent_cov, 4), "relevance": round(relevance, 4),
        "missing_terms": [t for t in profile["terms"] if t not in present],
        "uncovered_terms": [t for t in profile["terms"] if t not in sel["covered"]],
        "query_entities": query_entities, "entities_found": ent_found,
        "unresolved_reference": sel["unresolved"], "connected": sel["connected"],
        "selected_sentences": len(sel["sentences"]), "answer_type": sel["answer_type"],
    }


# ---------------------------------------------------------------- extractive answer

def extractive_answer(query: str, assembly: Assembly, idf=None, entity_fn=None, max_sentences: int | None = None) -> dict:
    """Segments (sentence text + cited chunk ids) from the same selection used for sufficiency."""
    profile = query_profile(query, idf)
    sel = select_sentences(profile, assembly, entity_fn, max_sentences=max_sentences)
    return {"segments": [{"text": s.text, "chunk_ids": s.chunk_ids, "passage": s.passage_index}
                         for s in sel["sentences"]],
            "coverage": round(sel["coverage"], 4), "flagged_sentences": sel["flagged"]}
