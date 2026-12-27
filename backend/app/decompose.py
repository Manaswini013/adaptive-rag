"""Break complicated questions into retrievable pieces.

* comparison   "Compare Helios and Coral Watch on budget"  -> "Helios budget", "Coral Watch budget"
* multi-part   "Who leads Helios, and where is the lab?"    -> two independent questions
* chain        "In which city is the lab of the scientist who leads Helios located?"
                 inner  : "Who leads the Helios Project?"            (answered first)
                 outer  : "In which city is the lab of {bridge} located?"  ({bridge} = answer of the inner step)

Chains are what makes multi-hop reasoning work on text that never mentions both facts together: the bridging
entity ("Dr. Okafor") is read from the evidence retrieved for the inner question, never guessed, and then used
to search for the second fact. Everything is rule-based and deterministic; every sub-question and bridge is
reported in the response so the reasoning can be checked.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .graph import extract_entities
from .question_types import QuestionProfile
from .text_utils import STOPWORDS, QUESTION_WORDS, content_terms, split_sentences, looks_like_injection

_CUE_WORDS = {"compare", "comparison", "compares", "comparing", "difference", "differences", "differ", "differs",
              "between", "versus", "vs", "similarities", "similarity", "contrast", "how", "does", "do", "terms"}
_REL = re.compile(r"\b(who|whose|that|which)\b", re.I)
_NON_PERSON_TAIL = {"sea", "ocean", "project", "laboratory", "lab", "institute", "university", "foundation", "array", "network",
                    "programme", "program", "company", "inc", "ltd", "centre", "center", "island", "islands", "bay", "river",
                    "lake", "coast", "strait", "fjord", "report", "policy", "grant", "system", "plan", "department", "agency",
                    "council", "committee", "school", "college", "hospital", "station", "zone", "park", "mountain", "mountains",
                    "instruments", "labs", "technologies", "group", "society", "association", "authority", "ministry"}
_PERSON_CUE = re.compile(r"\b(?:led|headed|directed|managed|run|chaired|founded|supervised|coordinated|overseen)\s+by\b|"
                         r"\b(?:lead|leader|head|director|manager|chair|supervisor|coordinator|principal investigator)\b", re.I)
_MAIN_VERB = re.compile(r"\s+(?:located|based|situated|called|named|born|working|employed|headquartered|found|hold(?=\s*\??$))\b", re.I)


@dataclass
class Chain:
    inner: str
    outer_template: str          # contains "{bridge}"
    noun: str                    # "the scientist"
    answer_kind: str             # person | thing


@dataclass
class Decomposition:
    kind: str = "none"           # none | comparison | multipart | chain
    subqueries: list[str] = field(default_factory=list)
    sides: list[str] = field(default_factory=list)
    chain: Chain | None = None

    def public(self) -> dict:
        d = {"kind": self.kind, "subqueries": self.subqueries, "sides": self.sides}
        if self.chain:
            d["chain"] = {"inner": self.chain.inner, "outer": self.chain.outer_template, "noun": self.chain.noun}
        return d


def comparison_queries(query: str, sides: list[str], aspect: str | None) -> list[str]:
    side_tokens = {t for s in sides for t in re.findall(r"[a-z0-9]+", s.lower())}
    if aspect:
        tail = aspect
    else:
        words = [w for w in re.findall(r"[A-Za-z0-9][\w\-]*", query)
                 if w.lower() not in side_tokens and w.lower() not in STOPWORDS
                 and w.lower() not in QUESTION_WORDS and w.lower() not in _CUE_WORDS]
        tail = " ".join(words)
    return [f"{s} {tail}".strip() for s in sides]


def parse_chain(query: str) -> Chain | None:
    q = query.strip()
    for m in _REL.finditer(q):
        if m.start() < 12:                       # "Which programme is ..." starts a plain question
            continue
        prefix = q[:m.start()].rstrip()
        np_m = re.search(r"((?:the|a|an)\s+)?([A-Za-z][\w\-]*)$", prefix)
        if not np_m or np_m.group(2).lower() in STOPWORDS:
            continue
        rest = q[m.start():]
        end = _MAIN_VERB.search(rest)
        stop = rest.find("?") if rest.find("?") >= 0 else len(rest)
        comma = rest.find(",")
        cut = min([x for x in (end.start() if end else None, stop, comma if comma >= 0 else None) if x is not None])
        clause = rest[:cut].strip()
        if len(clause.split()) < 3:
            continue
        rel = m.group(1).lower()
        body = clause.split(None, 1)[1] if " " in clause else ""
        if rel in ("who", "that", "which") and body:
            noun = np_m.group(0).strip()
            inner_head = "Who" if re.search(r"\b(person|scientist|researcher|engineer|manager|director|leader|"
                                            r"professor|doctor|author|founder|head|chair|employee|member|"
                                            r"student|lead|supervisor|biologist)\b", noun, re.I) or rel == "who" else "What"
            inner = f"{inner_head} {body}".strip().rstrip("?") + "?"
            outer = (q[:np_m.start()] + "{bridge}" + q[m.start() + cut:]).strip()
            if "{bridge}" in outer and len(outer) > 8:
                return Chain(inner, outer, noun, "person" if inner_head == "Who" else "thing")
    return None


def decompose(query: str, profile: QuestionProfile) -> Decomposition:
    if profile.type == "comparative" and len(profile.sides) >= 2:
        return Decomposition("comparison", comparison_queries(query, profile.sides, profile.aspect), profile.sides)
    if profile.multi_hop:
        ch = parse_chain(query)
        if ch:
            return Decomposition("chain", [ch.inner], chain=ch)
    if len(profile.sub_questions) >= 2:
        return Decomposition("multipart", list(profile.sub_questions))
    return Decomposition()


def bridge_candidates(evidence_texts: list[str], inner_query: str, answer_kind: str, limit: int = 2) -> list[str]:
    """Entities mentioned in the best-matching sentences of the inner step, excluding those already named in
    the inner question. These are the possible values of {bridge}."""
    q_terms = set(content_terms(inner_query))
    q_low = inner_query.lower()
    scored: list[tuple[float, str]] = []
    for text in evidence_texts:
        for sent in split_sentences(text):
            if looks_like_injection(sent):
                continue
            st = set(content_terms(sent))
            cov = len(q_terms & st) / (len(q_terms) or 1)
            if cov < 0.34:
                continue
            for norm, surface in extract_entities(sent):
                if norm in q_low or all(w in q_low for w in norm.split()):
                    continue
                titled = bool(re.match(r"^(?:Dr|Prof|Mr|Ms|Mrs)\.?\s", surface))
                words = re.sub(r"^(?:Dr|Prof|Mr|Ms|Mrs)\.?\s+", "", surface).split()
                name_like = (2 <= len(words) <= 3 and all(re.fullmatch(r"[A-Z][a-zA-Z'\-]+", w) for w in words)
                             and words[-1].lower() not in _NON_PERSON_TAIL and words[0].lower() not in ("the", "north", "south"))
                person = titled or name_like
                if answer_kind == "person" and not person:
                    continue
                scored.append((cov + (0.3 if titled else 0) + (0.15 if _PERSON_CUE.search(sent) else 0) + (0.1 if person else 0), surface))
    out: list[str] = []
    for _, surface in sorted(scored, key=lambda x: -x[0]):
        key = re.sub(r"^(?:Dr|Prof|Mr|Ms|Mrs)\.?\s+", "", surface).lower()
        if key not in {re.sub(r"^(?:Dr|Prof|Mr|Ms|Mrs)\.?\s+", "", o).lower() for o in out}:
            out.append(surface)
        if len(out) >= limit:
            break
    return out
