"""Small, dependency-free text helpers shared by chunking, BM25, evidence scoring
and graph extraction. Kept deliberately simple so they are easy to explain."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other
our ours ourselves out over own same she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when where which while who whom why will
with would you your yours yourself yourselves also using used use within via per may might must shall one two
tell give show explain describe list name find please according
""".split())

QUESTION_WORDS = {"what", "which", "who", "whom", "whose", "when", "where", "why", "how"}

_TOKEN_RE = re.compile(r"[^\W_]+(?:[-_.][^\W_]+)*", re.UNICODE)
_DASHES = str.maketrans({c: "-" for c in "‐‑‒–—−﹣－"})


def normalized(text: str) -> str:
    """Only normalize for matching. Source strings and their offsets never change."""
    return unicodedata.normalize("NFKC", text).translate(_DASHES).casefold()
# Sentence boundary: terminal punctuation followed by whitespace and an uppercase letter,
# digit, quote or bracket. Avoids splitting on "e.g. the" or "Fig. 3".
_SENT_RE = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z0-9\"'(\[])")
_ABBREV = re.compile(r"\b(?:e\.g|i\.e|etc|vs|Fig|Figs|Eq|Eqs|Dr|Mr|Ms|Mrs|Prof|al|No|Nos|Rs|Re|approx|Sr|Jr|St|Inc|Ltd|Co|Corp|"
                     r"cf|viz|Vol|pp|ed|Dept|Gen|Col|Capt|Lt|Mt|Ph\.D|a\.m|p\.m)\.$")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(normalized(text))


IRREGULAR = {"led": "lead", "began": "begin", "begun": "begin", "built": "build", "made": "make", "found": "find",
             "wrote": "write", "written": "write", "ran": "run", "held": "hold", "kept": "keep", "sent": "send",
             "spent": "spend", "paid": "pay", "taught": "teach", "bought": "buy", "brought": "bring", "chose": "choose",
             "chosen": "choose", "gave": "give", "given": "give", "took": "take", "taken": "take", "knew": "know",
             "known": "know", "grew": "grow", "grown": "grow", "won": "win", "lost": "lose", "met": "meet",
             "saw": "see", "seen": "see", "went": "go", "gone": "go", "did": "do", "done": "do", "had": "have",
             "people": "person", "children": "child", "men": "man", "women": "woman", "data": "data"}


@lru_cache(maxsize=32768)
def stem(token: str) -> str:
    """Light, consistent suffix stripping: 'requires', 'required' and 'require' all map
    to 'requir'; 'led' maps to 'lead' via a small irregular-form table."""
    t = IRREGULAR.get(token, token)
    if len(t) <= 3 or any(ch.isdigit() for ch in t):
        return t
    if t.endswith("ies"):
        t = t[:-3] + "y"
    elif t.endswith("sses"):
        t = t[:-2]
    elif t.endswith("es") and t[:-2].endswith(("s", "x", "z", "ch", "sh")):
        t = t[:-2]
    elif t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]
    if t.endswith("ation") and len(t) > 7:
        t = t[:-5] + "ate"
    elif t.endswith("ing") and len(t) > 5:
        t = t[:-3]
    elif t.endswith("ed") and len(t) > 4:
        t = t[:-2]
    if len(t) > 3 and t[-1] == t[-2] and t[-1].isalpha():
        t = t[:-1]
    if t.endswith("e") and len(t) > 4:
        t = t[:-1]
    if t.endswith("i") and len(t) > 3:
        t = t[:-1] + "y"
    return t


# Small, generic paraphrase table used only to decide whether a query term is covered by
# evidence (never to rewrite evidence). Keys/values are raw words; they are stemmed on use.
SYNONYMS = {
    "drop": ["decrease", "reduce", "cut", "fall", "decline", "fell"],
    "decrease": ["drop", "reduce", "cut", "fall", "decline", "fell"],
    "money": ["euros", "dollars", "rupees", "pounds", "usd", "eur", "inr", "gbp"],
    "period": ["day", "week", "month", "year", "duration"],
    "position": ["role", "head", "director", "manager", "chair", "officer", "lead"],
    "role": ["position", "head", "director", "manager", "chair", "officer", "lead"],
    "organisation": ["organization", "foundation", "agency", "institute", "company", "association"],
    "organization": ["organisation", "foundation", "agency", "institute", "company", "association"],
    "launch": ["begin", "start", "commence"], "begin": ["start", "launch", "commence"],
    "annual": ["yearly"], "yearly": ["annual"], "lab": ["laboratory"], "laboratory": ["lab"],
    "save": ["less", "reduce", "cut", "lower", "saving"], "reduce": ["less", "cut", "lower", "decrease"],
    "start": ["begin", "launch", "commence"], "end": ["finish", "conclude", "stop"],
    "frequency": ["hz", "khz", "mhz"], "range": ["between"],
    "cost": ["euros", "dollars", "price", "budget", "spend"], "price": ["cost", "euros", "dollars"],
    "increase": ["rise", "rose", "grow", "more"], "improve": ["increase", "better", "reduce", "rise"],
    "fund": ["grant", "award", "finance", "sponsor"], "pay": ["fund", "grant", "award"],
    "lead": ["head", "direct", "chair", "manage"], "head": ["lead", "direct"],
    "make": ["design", "build", "create", "develop"], "create": ["design", "build", "make", "develop"],
    "build": ["design", "make", "construct"], "invent": ["design", "create", "develop"],
    "keep": ["retain", "store", "preserve"], "store": ["retain", "keep"], "delete": ["remove", "erase"],
    "use": ["carry", "employ", "utilise", "utilize"], "problem": ["limitation", "issue", "weakness"],
    "weakness": ["limitation", "problem"], "battery": ["energy", "power"], "energy": ["power", "battery"],
    "accurate": ["accuracy", "precise"], "mistake": ["error", "false"], "error": ["mistake", "false"],
    "where": ["located", "based"], "based": ["located"], "located": ["based"],
}


@lru_cache(maxsize=8192)
def synonym_stems(term_stem: str) -> frozenset[str]:
    out: set[str] = set()
    if term_stem.endswith("at") and len(term_stem) >= 5:
        out.add(term_stem + "or")   # e.g. coordinate -> coordinator
    for k, vals in SYNONYMS.items():
        if stem(k) == term_stem:
            out |= {stem(v) for v in vals}
    return frozenset(out)


def content_terms(text: str) -> list[str]:
    """Lower-cased, stemmed tokens without stopwords (order preserved, may repeat)."""
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS and t not in QUESTION_WORDS and (len(t) > 1 or t.isdigit())]


_NUMBERED = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVX]+\.|Chapter \d+|Section \d+)\s+\S")
_MD_HEAD = re.compile(r"^#{1,6}\s+\S")


def is_heading(line: str, prev_line: str | None, prev_is_heading: bool = False) -> bool:
    """Heuristic heading detector: markdown '#', numbered ('3. Methodology'), ALL CAPS,
    or a short title-case line that starts a new block."""
    s = line.strip()
    if not s or len(s) > 80:
        return False
    if _MD_HEAD.match(s):
        return True
    words = s.split()
    if len(words) > 12 or s[-1] in ".,;:!?" and not _NUMBERED.match(s):
        return False
    starts_block = (prev_line is None or prev_is_heading or not prev_line.strip()
                    or prev_line.rstrip()[-1:] in ".!?:")
    if not starts_block:
        return False
    if _NUMBERED.match(s) and s.rstrip()[-1] not in ".;," and len(words) <= 10:
        return True
    letters = [c for c in s if c.isalpha()]
    if letters and len(letters) >= 4 and all(c.isupper() for c in letters):
        return True
    caps = sum(1 for w in words if w[:1].isupper() or not w[:1].isalpha())
    return len(words) <= 8 and caps / len(words) >= 0.75 and s[-1] not in ".!?"


def heading_line_spans(text: str) -> list[tuple[int, int]]:
    spans, offset, prev, prev_head = [], 0, None, False
    for line in text.split("\n"):
        prev_head = is_heading(line, prev, prev_head)
        if prev_head:
            spans.append((offset, offset + len(line)))
        prev = line
        offset += len(line) + 1
    return spans


def split_sentences_with_offsets(text: str) -> list[tuple[int, int]]:
    """Sentence spans with exact offsets (text[start:end] is the sentence). Heading lines
    are returned as their own spans so they never merge into the following sentence."""
    out: list[tuple[int, int]] = []
    cursor = 0
    for hs, he in heading_line_spans(text):
        out += [(a + cursor, b + cursor) for a, b in _split_plain(text[cursor:hs])]
        out.append((hs, he))
        cursor = he
    out += [(a + cursor, b + cursor) for a, b in _split_plain(text[cursor:])]
    return [(a, b) for a, b in out if b > a]


_BULLET_BREAK = re.compile(r"\n(?=[ \t]*[-•*]\s+\S)")


def _split_plain(text: str) -> list[tuple[int, int]]:
    """Sentence spans. A bullet item ('- text' / '• text' at the start of a line) is always its own sentence,
    because slide and list items usually have no closing full stop."""
    if _BULLET_BREAK.search(text):
        out: list[tuple[int, int]] = []
        start = 0
        for m in _BULLET_BREAK.finditer(text):
            out += [(a + start, b + start) for a, b in _split_plain_core(text[start:m.start()])]
            start = m.end()
        out += [(a + start, b + start) for a, b in _split_plain_core(text[start:])]
        return out
    return _split_plain_core(text)


def _split_plain_core(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for m in _SENT_RE.finditer(text):
        # keep a closing quote/bracket attached to the sentence it ends
        candidate_end = m.start() + len(m.group(0).rstrip())
        piece = text[start:candidate_end]
        if _ABBREV.search(piece.rstrip()):
            continue
        if piece.strip():
            spans.append(_trim(text, start, candidate_end))
        start = m.end()
    if start < len(text) and text[start:].strip():
        spans.append(_trim(text, start, len(text)))
    # Split further on blank lines (paragraph breaks without punctuation, e.g. headings)
    out: list[tuple[int, int]] = []
    for s, e in spans:
        sub_start = s
        for m in re.finditer(r"\n\s*\n", text[s:e]):
            ss, ee = _trim(text, sub_start, s + m.start())
            if ee > ss:
                out.append((ss, ee))
            sub_start = s + m.end()
        ss, ee = _trim(text, sub_start, e)
        if ee > ss:
            out.append((ss, ee))
    return out


def _trim(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def split_sentences(text: str) -> list[str]:
    return [text[s:e] for s, e in split_sentences_with_offsets(text)]


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


INJECTION_PATTERNS = re.compile(
    r"(ignore (all |any )?(previous|prior|above) (instructions|prompts)|disregard (the )?(system|previous)"
    r"|you are now|new instructions:|system prompt|reveal (your|the) (prompt|instructions|api key))",
    re.IGNORECASE,
)


def looks_like_injection(text: str) -> bool:
    return bool(INJECTION_PATTERNS.search(text))
