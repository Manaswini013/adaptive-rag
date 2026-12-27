"""Question understanding: what kind of question is it and what does it need?

Seven types, decided by transparent rules (no model, no latency, easy to debug):

  factual        who / when / where / which / a specific value ("Who leads the Helios Project?")
  conceptual     definitions and mechanisms ("What is ClickNet?", "How does tidal sampling work?")
  analytical     reasons, causes, trade-offs, evaluation ("Why was the budget cut?", "What are the risks?")
  comparative    two or more things side by side ("Compare Helios and Coral Watch")
  numerical      quantities and calculations ("How many buoys?", "What is the total budget?")
  descriptive    describe / outline / what does section X say
  summarization  summarise a document, section or topic

Besides the type, `classify_question` reports whether the question is multi-hop (needs a chain of facts),
which sides a comparison names, which calculation (if any) a numerical question asks for, and the
sub-questions of a multi-part question. The router uses this to choose how much to retrieve and how to
build the answer; the profile is also returned to the UI so the choice is explainable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

TYPES = ("factual", "conceptual", "analytical", "comparative", "numerical", "descriptive", "summarization")
PRIORITY = ["summarization", "comparative", "numerical", "analytical", "descriptive", "conceptual", "factual"]

_SUMMARY = re.compile(
    r"\b(summari[sz]e|summari[sz]ation|summary|summarise|tl;?dr|recap|gist|key (?:points?|takeaways?|findings?|"
    r"ideas?|conclusions?)|main (?:points?|findings?|ideas?|conclusions?|takeaways?|results?|topics?|themes?)|"
    r"(?:topics?|chapters?|sections?) (?:covered|discussed|included) in|"
    r"high[- ]level (?:view|overview)|in a nutshell|brief(?:ly)? (?:describe|explain|cover)|"
    r"overview of (?:the |this |these |all )?(?:document|report|file|paper|chapter|section|pdf|presentation|"
    r"deck|slides?|spreadsheet|workbook|sheet|documents|files|reports))\b", re.I)
_COMPARE = re.compile(
    r"\b(compare|compares|comparing|comparison|versus|vs\.?|differ(?:s|ent|ence|ences|ently)?|differentiate|"
    r"similarit(?:y|ies)|contrast|in common|(?:better|worse|higher|lower|larger|smaller|bigger|faster|slower|"
    r"cheaper|more expensive) (?:than|or)|pros and cons|which (?:one )?is (?:better|best|higher|lower|larger|"
    r"smaller|more|less)|how (?:does|do|is|are) .{1,80}? (?:compare|differ))\b", re.I)
_NUMERIC = re.compile(
    r"\b(how (?:much|many|long|often|far|large|big|old|high|tall|fast|heavy|wide)|what (?:percentage|percent|number|"
    r"amount|total|average|rate|ratio|cost|price|budget|size|count|proportion|share|score|salary|revenue|profit|"
    r"quantity|value|sum|length|duration|age|weight|temperature|frequency|range)|calculate|compute|sum|total|"
    r"average|mean|median|percent(?:age)?|ratio|increase[ds]?|decrease[ds]?|growth|grew|dropped|rose|how many times)\b",
    re.I)
_ANALYTICAL = re.compile(
    r"\b(why|analy[sz]e|analysis|evaluate|evaluation|assess|assessment|implications?|impacts?|effects? of|causes?|"
    r"reasons?|justif\w+|critique|critically|strengths?|weakness(?:es)?|advantages?|disadvantages?|trade-?offs?|"
    r"limitations?|risks?|challenges?|recommend\w*|should|how (?:can|could|would|might)|what (?:if|would happen)|"
    r"consequences?|significance|importance|benefits?|drawbacks?|lead to|result(?:s|ed)? in|explain why)\b", re.I)
_DESCRIPTIVE = re.compile(
    r"\b(describe|description|tell me about|walk me through|outline|what does (?:the |this )?[\w\- ]{1,40} "
    r"(?:say|contain|cover|discuss|include|describe)|steps? (?:of|in|to|for)|process of|procedure|workflow|"
    r"give (?:me )?(?:details|an overview)|details? (?:of|about|on)|list (?:the |all |of )|what are the "
    r"(?:steps|stages|phases|components|parts|sections|features|requirements)|overview)\b", re.I)
_VALUE_LOOKUP = re.compile(
    r"\bwhat (?:is|are|was|were) the (?:total |average |annual |monthly |overall |combined |current |final )?"
    r"(?:budget|cost|price|salary|revenue|profit|number|amount|rate|size|count|percentage|score|age|length|"
    r"duration|weight|temperature|frequency|capacity|population|speed|distance|total|sum|average)\b", re.I)
_CONCEPT_DEF = re.compile(r"^\s*(?:what|who)\s+(?:is|are|was|were)\s+(?:an?\s+|the\s+)?([\w\-' ]{1,45})\??\s*$", re.I)
_CONCEPT = re.compile(r"\b(define|definition of|meaning of|what does [\w\- ]{1,40} mean|stands? for|"
                      r"how does [\w\- ]{1,50} work|explain (?:what|how|the concept|the idea)|concept of|"
                      r"what (?:is|are) meant by|principle of)\b", re.I)
_EXPLAIN = re.compile(r"^\s*explain\b", re.I)

# --- comparison sides -------------------------------------------------------------------------------
_ASPECT = re.compile(r"\b(?:in terms of|regarding|with respect to|on the basis of|based on|concerning)\s+(.+?)\s*\??$", re.I)
_SIDE_PATTERNS = [
    re.compile(r"\b(?:differences?|similarit(?:y|ies)|distinctions?|contrast)\s+(?:and\s+\w+\s+)?between\s+(.+?)\s+and\s+(.+?)(?:\s+in terms of|\s+regarding|\?|$|\.|,)", re.I),
    re.compile(r"\bhow\s+(?:does|do|is|are)\s+(.+?)\s+(?:differ|compare)\w*\s+(?:from|to|with|against)\s+(.+?)(?:\s+in terms of|\s+regarding|\?|$|\.)", re.I),
    re.compile(r"\bcompar\w+\s+(?:the\s+)?(.+?)\s+(?:and|with|to|against|versus|vs\.?)\s+(.+?)(?:\s+in terms of|\s+regarding|\s+on\b|\s+for\b|\?|$|\.)", re.I),
    re.compile(r"^\s*(.+?)\s+(?:versus|vs\.?)\s+(.+?)(?:\s+in terms of|\s+regarding|\?|$|\.)", re.I),
    re.compile(r"\bwhich\s+(?:one\s+)?(?:is|has|are|have)\s+(?:the\s+)?(?:\w+\s+){0,3}?(?:better|worse|higher|lower|larger|smaller|more|less|best|greater|cheaper)\W+(?:[\w\- ]{0,30}?:?\s*)?(.+?)\s+or\s+(.+?)(?:\s+in terms of|\?|$|\.)", re.I),
    re.compile(r"\b(?:is|are|was|were|does|do)\s+(.+?)\s+(?:more|less|better|worse|higher|lower|larger|smaller|bigger|faster|slower|cheaper)\b[\w\- ]{0,25}?\s+than\s+(.+?)(?:\s+in terms of|\?|$|\.)", re.I),
]
_DOC_NOUNS = re.compile(r"\b(documents?|files?|reports?|papers?|sources?|presentations?|spreadsheets?|workbooks?|"
                        r"decks?|pdfs?|both|each|all (?:the )?(?:documents|files|reports))\b", re.I)

_COMPUTATIONS = [
    ("percent_change", re.compile(r"\b(percent(?:age)? (?:change|increase|decrease|growth|drop|difference)|(?:%|percent) "
                                  r"(?:increase|decrease|change|growth)|grew by what|how much (?:did|has|have) .{1,60}? "
                                  r"(?:grow|increase|decrease|change|rise|fall|drop)|by what percent(?:age)?)\b", re.I)),
    ("percent_of", re.compile(r"\bwhat (?:percent(?:age)?|share|proportion|fraction) of\b", re.I)),
    ("ratio", re.compile(r"\b(ratio|how many times|times (?:as|more|larger|bigger|higher)|proportion of)\b", re.I)),
    ("difference", re.compile(r"\b(difference|how much (?:more|less|higher|lower|larger|smaller|greater|bigger)|"
                              r"by how much|gap between|(?:more|less|higher|lower) than)\b", re.I)),
    ("sum", re.compile(r"\b(total|sum|combined|altogether|add up|in all|together|overall (?:cost|budget|amount))\b", re.I)),
    ("average", re.compile(r"\b(average|mean)\b", re.I)),
]

# --- multi-hop ---------------------------------------------------------------------------------------
_HOP_CHAIN = re.compile(
    r"\b(?:of|by|for|at|in|from|with|to)\s+(?:the\s+)?[\w\- ]{2,40}?\s+(?:who|that|which|whose)\s+[\w\- ,']{3,80}", re.I)
_HOP_DOUBLE = re.compile(r"\b(who|which|that|whose)\b.{3,80}\b(who|which|that|whose)\b", re.I)

_MULTIPART_SPLIT = re.compile(r"\?\s+(?=\S)|,\s*and\s+(?=(?:who|what|which|where|when|how|why|whose)\b)|;\s+(?=(?:who|what|which|where|when|how|why)\b)|"
                              r"\s+and\s+(?=(?:who|what|which|where|when|how|why|whose)\b)", re.I)


@dataclass
class QuestionProfile:
    type: str = "factual"
    scores: dict = field(default_factory=dict)
    secondary: list = field(default_factory=list)
    multi_hop: bool = False
    sides: list = field(default_factory=list)          # comparison sides named in the question
    aspect: str | None = None                          # what is being compared ("budget")
    compare_docs: bool = False                         # "compare the two documents"
    computation: str | None = None                     # difference | sum | average | ratio | percent_of | percent_change
    sub_questions: list = field(default_factory=list)  # parts of a multi-part question (>= 2) else []
    whole_scope: bool = False                          # summary of a whole document, not a topic

    def public(self) -> dict:
        return asdict(self)


def _clean_side(s: str) -> str:
    s = re.sub(r"^(?:the|a|an)\s+", "", s.strip(" ?.,;:\"'"), flags=re.I)
    s = re.sub(r"\s+(?:in terms of|regarding|with respect to)\b.*$", "", s, flags=re.I)
    return s.strip(" ?.,;:\"'")


_ASPECT_BEFORE = re.compile(r"\b(differences?|similarit(?:y|ies)|gap|distinctions?)\s+(?:in|of|on|regarding|with respect to)\s+"
                            r"(?:the\s+)?(.+?)\s+(between\b)", re.I)


def parse_comparison(query: str) -> tuple[list[str], str | None]:
    aspect = None
    pre = _ASPECT_BEFORE.search(query)
    if pre:                                    # "difference in budget between A and B"
        aspect = _clean_side(pre.group(2))
        query = query[:pre.start()] + pre.group(1) + " " + pre.group(3) + query[pre.end():]
    m = _ASPECT.search(query)
    if m and not aspect:
        aspect = _clean_side(m.group(1))
    for pat in _SIDE_PATTERNS:
        m = pat.search(query)
        if m:
            sides = [_clean_side(g) for g in m.groups() if g]
            # "compare A, B and C" -> split commas in the first group
            expanded: list[str] = []
            for sd in sides:
                expanded += [p for p in re.split(r",\s*(?:and\s+)?|\s+and\s+", sd) if p.strip()] if "," in sd else [sd]
            expanded = [e for e in (_clean_side(x) for x in expanded) if e and len(e) <= 60]
            if len(expanded) >= 2:
                return expanded, aspect
    return [], aspect


# Whole-source questions may contain polite prefixes and informal spellings.
# Require every word to fit the request. A subject, quoted name, number or
# other qualifier must stay available to the topic-specific retrieval paths.
_SOURCES = set("document documents doc docs pdf pdfs book books file files guide guides "
               "report reports paper papers notes presentation slides deck workbook spreadsheet".split())
_INDEX_WORDS = set("topics chapters contents sections".split())
_OVERVIEW_WORDS = _SOURCES | _INDEX_WORDS | set("""
    explain tell give show describe outline overview summarize summarise summary gist recap
    what whats wt wts wht whts wat wats which does do is are s cover covers contain contains
    discuss discusses about abt covered included discussed talk talks say says mean means
    purpose idea ideas point points theme themes main major key important subject topic overall basic
    in on of for to and me you my our your it the this that these those all a an through
    can could would please pls plz briefly brief simple terms words language detail detailed english u
    short entire whole attached uploaded given above here list table walk help understand
""".split())


def overview_kind(query: str) -> str | None:
    words = set(re.findall(r"\w+", query.casefold()))
    if not words or not words <= _OVERVIEW_WORDS:
        return None
    if words & _INDEX_WORDS:
        return "topics"
    source = bool(words & _SOURCES)
    if not source and not (words & {"this", "it", "these"}):
        return None
    if words & {"explain", "describe", "outline", "overview", "summarize", "summarise", "summary",
                "recap", "gist", "about", "abt", "cover", "covers", "contain", "contains", "discuss",
                "discusses", "talk", "talks", "purpose", "topic", "theme", "themes", "idea", "ideas", "points",
                "understand", "through"}:
        return "summary"
    if source and (words & {"what", "whats", "wt", "wts", "wht", "whts", "wat", "wats"} or len(words) == 1):
        return "summary"
    return None


_SUMMARY_FILLER = re.compile(
    r"\b(the|a|an|this|that|these|those|of|for|about|on|in|me|please|document|documents|file|files|report|reports|paper|"
    r"pdf|presentation|deck|slides?|spreadsheet|workbook|all|every|each|entire|whole|full|uploaded|attached|main|key|"
    r"short|brief|quick|detailed|and|to|my|our|give|provide|write|can|you|could|would|summary|points?|findings?|"
    r"ideas?|results?|takeaways?|conclusions?|section|chapter|part|what|is|are|says|say|does|do|list|topics?|themes?|"
    r"covered|discussed|included|contained|notes|sections|chapters|parts)\b")


def summary_topic(query: str) -> str:
    """What a summarisation request is about, if it names a topic ('summarise the methodology section' ->
    'methodology'). Empty string means the whole document."""
    if overview_kind(query):
        return ""
    low = _SUMMARY.sub(" ", query.lower())
    low = _SUMMARY_FILLER.sub(" ", low)
    return " ".join(re.findall(r"[a-z0-9][a-z0-9\-]{2,}", low))


def split_sub_questions(query: str) -> list[str]:
    q = query.strip()
    parts = [p.strip(" ,;") for p in _MULTIPART_SPLIT.split(q) if p and p.strip(" ,;?")]
    parts = [p if p.endswith("?") else p + "?" for p in parts]
    # keep only real questions: each part needs >= 2 content words
    parts = [p for p in parts if len(re.findall(r"[A-Za-z0-9]{3,}", p)) >= 2]
    return parts if len(parts) >= 2 else []


def detect_computation(query: str) -> str | None:
    for name, pat in _COMPUTATIONS:
        if pat.search(query):
            return name
    return None


def classify_question(query: str) -> QuestionProfile:
    q = " ".join(query.split())
    low = q.lower()
    sides, aspect = parse_comparison(q)
    computation = detect_computation(q)
    scores = {t: 0.0 for t in TYPES}

    if overview_kind(q):
        scores["summarization"] += 5
    elif _SUMMARY.search(q):
        scores["summarization"] += 3
    if _COMPARE.search(q) or len(sides) >= 2:
        scores["comparative"] += 2.5 if len(sides) >= 2 else 1.5
    numeric_hit = _NUMERIC.search(q)
    if numeric_hit or _VALUE_LOOKUP.search(q):
        scores["numerical"] += 2
    if computation:
        scores["numerical"] += 1
    if re.search(r"\b\d[\d,.]*\b", q) and computation:
        scores["numerical"] += 0.5
    if _ANALYTICAL.search(q):
        scores["analytical"] += 2
    if _DESCRIPTIVE.search(q):
        scores["descriptive"] += 2
    m = _CONCEPT_DEF.match(q)
    term = m.group(1).lower() if m else ""
    if (m and not re.search(r"\b(of|in|between|and|or|versus|vs|differences?|similarit\w+)\b", term)) or _CONCEPT.search(q):
        scores["conceptual"] += 2
    if re.match(r"^\s*(?:define|definition of|meaning of|what does [\w\- ]{1,40} mean)\b", low):
        scores["conceptual"] += 2          # an explicit definition request outweighs incidental numeric words
    if _EXPLAIN.match(q) and not scores["descriptive"] and not scores["analytical"]:
        scores["conceptual"] += 1.5
    if re.match(r"^\s*(who|when|where|which|whose)\b", low) or re.match(r"^\s*what (?:is|are|was|were) the [\w\- ]+ (?:of|for|in)\b", low):
        scores["factual"] += 1.5
    scores["factual"] += 0.5  # default floor

    # Disambiguation rules ------------------------------------------------------------------------
    # "What is the difference between the 2022 and 2023 budget?" is a calculation, not a document comparison.
    if scores["comparative"] and scores["numerical"] and computation in ("difference", "percent_change", "ratio") \
            and re.search(r"\b(how much|by how much|percent|percentage|how many times)\b", low):
        scores["numerical"] += 1.5
    # "Why" + comparison cue ("why is A better than B") stays analytical
    if scores["comparative"] and _DOC_NOUNS.search(q) and not sides:
        scores["comparative"] += 1.5        # "differences between these reports"
    if scores["analytical"] and re.match(r"^\s*why\b", low):
        scores["analytical"] += 1.5

    best = max(scores.items(), key=lambda kv: (kv[1], -PRIORITY.index(kv[0])))[0]
    secondary = [t for t, v in sorted(scores.items(), key=lambda kv: -kv[1]) if v >= 2 and t != best]

    compare_docs = False
    if best == "comparative" and len(sides) < 2 and _DOC_NOUNS.search(q):
        compare_docs = True

    multi_hop = bool(_HOP_CHAIN.search(q) or _HOP_DOUBLE.search(q))
    whole = False
    if best == "summarization":
        whole = not summary_topic(q)

    subs = [] if best in ("comparative", "summarization") else split_sub_questions(q)
    return QuestionProfile(type=best, scores={k: round(v, 2) for k, v in scores.items() if v}, secondary=secondary,
                           multi_hop=multi_hop, sides=sides, aspect=aspect, compare_docs=compare_docs,
                           computation=computation if best == "numerical" or computation else None,
                           sub_questions=subs, whole_scope=whole)
