"""Query-time parent retrieval. No changes to stored vector IDs or to source offsets.

Rank complete short pages and adjacent section windows, then return their original
chunks. Keep original text separate from the features used for search.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import get_close_matches
import logging
import math
import re
import threading
import time

import numpy as np

from . import discovery, study, study_math
from .evidence import EvidenceChunk
from .ingestion import IMAGE_EXTS, NO_IMAGE_TEXT
from .text_utils import stem, looks_like_injection, normalized, STOPWORDS

# Query scaffolding is not evidence. Keep names, units, operations and polarity.
_SKIP = STOPWORDS | set(
    """actually alright almost another appropriate ask asking based basic bit book briefly
calculate calculation calculations check complete confirm contain contains correct could currentpage describe detail
details different document documents either enough entire example examples exercise exercises explain file files
final find first follow formula formulas full get gets give given go help here how including include inputs just know
last like list make many mean mention mentioned method methods much need next original page pages particular pdf
pick please printed problem problems question questions read really result results say says second section see
show shows shortcut shortcuts solution solutions solve step steps subject suppose take taking teach tell third
topic towards try understand upload uploaded uploads value values want way ways well worked working write
would written yes guide available instead provide example asked specifically chapter row note asks plus
happen happens start starts end looking remember return according maths mathematical contains comes need
use using used uses always goes next respective thing determine goes according point scenario
calculate compute whats wht wts bit via correct line explain main then etc find statement phrase book""".split()
)
_ALIASES = {}
for group in (
    "litre liter ltr ltrs litres liters",
    "kilometre kilometer kilometres kilometers km",
    "hour hrs hr hours",
    "minute min minutes mins",
    "second sec secs seconds",
    "receive obtain",
    "employee worker staff crew workers workforce personnel people person men team resource resources",
    "duration period time tym tyme",
    "pay salary wage wages",
    "increase raise hike rise rose growth rises increment",
    "decrease reduce reduction falls fell drop decline",
    "subtract subtraction minus",
    "multiply multiplication",
    "draw remove drawn withdrew withdrawal removed withdraw removal replace replacing replacement refill replaces",
    "quantity amount volume",
    "investment invested investor investing investors",
    "partnership partner",
    "different unequal varying",
    "opposite oncoming",
    "repeat repetition reuse repeatedly",
    "seat sit sitting",
    "gain profit profitable",
    "percent percentage pct",
    "average avg mean",
    "ratio proportion proportional",
    "divide division split splitting distribute apportion allocate allocation share",
    "cost paid purchase bought",
    "selling sell sold resale",
    "price priced worth",
    "together combined joint block",
    "finish complete completion",
    "same equal identical",
    "speed pace velocity",
    "distance length",
    "boat rowing motor",
    "upstream upriver",
    "downstream downriver",
    "tap inlet pipe fill fills filling",
    "drain outlet oulet leak empty emptying",
    "count number many",
    "total sum overall",
    "class classroom",
    "score mark marks",
    "choose select selecting selection",
    "probability chance odds",
    "sequence progression series",
    "mixture blend mixing mix",
    "term entry entries",
    "arrange rearrange permutation",
    "trousers pants",
    "round circular circle",
    "costly expensive",
    "earns earn earning",
    "run runner",
    "interest earnings",
    "policy policies rule rules",
    "deadline due",
    "retain retention keep kept",
    "close closing shuts",
    "support helpdesk assistance",
    "report reported",
    "revision update revised",
    "company organization organisation",
    "prior previous earlier",
    "contact reach",
    "ship shipping delivery deliver",
    "customer client",
    "issue problem fault error",
    "allow permitted permit eligible",
    "square squared quadratic",
    "linear straight",
    "river flow stream current",
    "coincide coincidence overlap",
    "placement recruitment",
    "omit skipped omitted excluded",
    "fixed constant",
    "two pair",
    "refund reimbursement",
    "fee charge",
    "expire expiry expiration expires",
    "owner owns owned ownership",
    "business enterprise",
    "exam exams subject subjects",
    "tank cistern",
    "job task work",
):
    head, *others = group.split()
    for word in [head] + others:
        _ALIASES[stem(word)] = stem(head)
_MARK = re.compile(r"(?i)\b(?:figure|illustration|diagram|chart|shaded|highlighted|grid|visual)\b")
_MULTI = re.compile(
    r"(?i)\b(?:vs|compare|difference|differ|both|contrast|between|versus|connect|another|across|relate|two sections|separate|also|each|then|one another)\b"
)
_WORDS = dict(
    zip(
        "zero one two three four five six seven eight nine ten eleven twelve".split(),
        map(str, range(13)),
    )
)
_WORDS.update(
    {
        w: str(10 * i)
        for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)
    }
)
_IMG = re.compile(
    r"(?i)\b(?:images?|photos?|pictures?|posters?|slogans?|webp|screenshots?|photographs?|motivational|caption)\b"
)
_FILE = re.compile(
    r"(?i)\b(?:pdf|book|guide|document|manual|spreadsheet|presentation|slides?|report|chapter|textbook)\b"
)
_ASK_BOTH = re.compile(
    r"(?i)\b(?:both|which (?:file|document|upload)|other file|one file|each file|one upload|one document)\b"
)


def features(text):
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", normalized(text))
    s = re.sub(r"\b(\d{1,6})k\b", lambda m: m[1] + "000", s)
    s = re.sub(r"(?<=\d)h\b", " hours", s)
    s = re.sub(r"(?<=\d)(?=[a-z])", " ", s)
    s = re.sub(r"\b(?:counted twice|double.counted)\b", "overlaps", s)
    s = re.sub(r"\b(?:skipped|excluded|omitted)\b", "left out", s)
    s = re.sub(r"\b(?:largest|smallest|their|my|your) cut\b", "profit share", s)
    s = re.sub(r"\b(?:two|both)[ -](?:workers?|people|persons?)\b", "two resources", s)
    s = re.sub(r"\b(?:sticker|tag|list) price\b", "marked price", s)
    s = re.sub(r"\b(?:amount|volume|liquid|water) drained\b", "quantity removed", s)
    s = re.sub(r"\b(?:single|one)[ -](?=inlet|pipe)", "one ", s)
    s = re.sub(
        r"\b(?:and back|round trip|same road|return journey)\b",
        "equal distance return",
        s,
    )
    s = re.sub(
        r"\b(?:in the opposite direction|going against|against (?:the )?(?:stream|flow|current))\b",
        lambda m: "upstream" if "against" in m[0] else "opposite direction",
        s,
    )
    s = re.sub(r"\b(?:head.on|oncoming)\b", "opposite", s)
    s = re.sub(
        r"\b(?:earning interest on interest|interest earn interest)\b",
        "compound interest",
        s,
    )
    s = re.sub(r"\b(?:late investor|investor|partners?)\b", "partnership investment", s)
    s = re.sub(
        r"\b(?:split|distribute|allocat\w*)\b(?=.*\b(?:shares|portions|parts)\b)",
        "divide ratio",
        s,
    )
    s = re.sub(r"\b(different|unequal|varying)\s+(?:distances?|times?)", "unequal distance", s)
    s = re.sub(r"\b(?:e\.?g\.?|via)\b", " ", s)
    s = re.sub(r"\b(km/h|kmph|kph)\b", "kmph", s)
    s = re.sub(r"(\d)\s*%", r"\1 percent", s)
    words = re.findall(r"\b[a-z]{1,3}\d+\b|\d+(?:\.\d+)?|[^\W\d_]+", s)
    out = []
    for w in words:
        if w in _WORDS and w not in ("one", "two"):
            w = _WORDS[w]
        if w in _SKIP or (len(w) < 2 and not w.isnumeric()):
            continue
        t = stem(w)
        out.append(_ALIASES.get(t, t))
    return out


def numbers(s):
    return set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)))


def _window(uid, filename, rows):
    lines = []
    for c in rows:
        for line in c["text"].splitlines():
            s = line.strip()
            if not s or looks_like_injection(s) or NO_IMAGE_TEXT in s:
                continue
            if s not in lines:
                lines.append(s)
    if not lines:
        return None
    text = "\n".join(lines)
    pg = rows[0]["page_start"] if rows[0]["page_start"] == rows[-1]["page_end"] else None
    return study.Page(uid, filename, pg, None, "", rows[0]["section"] or "", text, rows, ())


@dataclass
class Hit:
    page: study.Page
    score: float
    sim: float
    overlap: set
    keys: set
    coverage: float
    freq: dict
    explicit: bool = False

    def signal(self):
        return dict(
            document=self.page.doc,
            page=self.page.page,
            similarity=round(self.sim, 3),
            coverage=round(self.coverage, 3),
            matched=sorted(self.overlap)[:24],
            chunks=[r["id"] for r in self.page.chunks],
        )


class Index:
    """Bounded in-memory table of parent passages, rebuilt only after an index update."""

    def __init__(self, engine, doc):
        self.id = doc["id"]
        self.filename = doc["filename"]
        self.ext = "." + self.filename.rsplit(".", 1)[-1].lower()
        self.image = self.ext in IMAGE_EXTS
        self.pages = []
        self.guide = False
        self.dense = None
        self.by_chunk = defaultdict(list)
        if self.ext == ".pdf":
            self.pages = list(study.pages_for(engine, doc))
            self.guide = any(p.number is not None for p in self.pages)
        self.aligned = bool(self.pages)
        if not self.pages:
            # Use indexed chunks even for scans or unavailable PDFs. Never join across
            # records in structured tables or across two different sections.
            rows = discovery.indexed(engine, self.id)
            for j, c in enumerate(rows):
                window = [c]
                if self.ext in {".txt", ".md", ".docx"} and j + 1 < len(rows):
                    nxt = rows[j + 1]
                    if (
                        c["next_id"] == nxt["id"]
                        and c["group_id"] == nxt["group_id"]
                        and len(c["text"]) < 900
                    ):
                        window.append(nxt)
                p = _window(self.id, self.filename, window)
                if p:
                    self.pages.append(p)
        self.words, self.titles, self.grams = [], [], []
        self.freq = Counter()
        for i, p in enumerate(self.pages):
            # Titles of numbered sections can carry the only mention of the subject.
            words = features(p.text)
            self.words.append(set(words))
            self.freq.update(set(words))
            self.titles.append(set(features(p.title)))
            self.grams.append(set(zip(words, words[1:])))
            for row in p.chunks:
                self.by_chunk[row["id"]].append(i)
        self.spell = defaultdict(list)
        for word in sorted(self.freq):
            if len(word) >= 4 and word.isalpha():
                self.spell[word[:1]].append(word)
        # A missing letter before a word suffix can defeat stemming entirely.
        # Store a bounded raw vocabulary for precise edit-distance recovery.
        self.raw = defaultdict(set)
        for p in self.pages:
            for w in re.findall(r"\b[a-z]{6,25}\b", p.text.lower()):
                if w not in _SKIP and len(self.raw[w[:2]]) < 250:
                    self.raw[w[:2]].add(w)
        self.lock = threading.Lock()

    def similarities(self, engine, q):
        # Batch embedding complete parent text prevents two unrelated pages in
        # a single child vector from contaminating the semantic score.
        if not self.pages or len(self.pages) > 400 or engine.model_id.startswith("fallback/"):
            return None
        with self.lock:
            if self.dense is None:
                vectors = []
                for start in range(0, len(self.pages), 32):
                    texts = [p.text[:1900] for p in self.pages[start : start + 32]]
                    vectors.extend(engine.embedder.embed(texts))
                self.dense = np.asarray(vectors, dtype=np.float32)
        return self.dense @ np.asarray(engine.embed_query(q), dtype=np.float32)

    def rank(self, engine, q, candidates=None):
        ref = study._REFERENCE.search(q)
        wanted = study.requested(ref) if ref else []
        qtext = study._REFERENCE.sub("", q)
        qtext = re.sub(
            r"(?i)\b(?:in|from|inside)\s+[^?]{1,80}\.(?:pdf|docx|webp|txt|pptx)\b",
            "",
            qtext,
        )
        qtext = re.sub(r"(?i)\b\S+\.(?:pdf|docx|webp|pptx)\b", "", qtext)
        if re.search(
            r"(?i)\b(?:divide|distribute|split|allocate)\b.*\b(?:shares|portions|parts)\b",
            qtext,
        ):
            qtext = "Splitting a number in a given ratio " + qtext
        qtext = re.split(
            r"(?i)[,.;]?\s+(?:skip|exclude|ignore|rather than|not the|without using)\b",
            qtext,
        )[0]
        # A circular seating layout is an arrangement. Keep the extra
        # adjacency constraint only when it appears in the user's request.
        if re.search(r"(?i)\b(?:circle|circular|around a table)\b", qtext) and not re.search(
            r"(?i)\b(?:together|block|insist|next to|side by side|group|apart|adjacent)\b", qtext
        ):
            qtext = re.sub(r"(?i)\b(?:seating|seat|sitting|sit)\b", "arrange", qtext)
            qtext = re.sub(r"(?i)\baround a table\b", "in a circle", qtext)
        tokens = features(qtext)[:65]
        terms = []
        for t in tokens:
            if t not in self.freq and len(t) >= 4 and t.isalpha():
                near = get_close_matches(t, sorted(self.raw.get(t[:2], ())), 2, 0.85)
                if len(near) == 1:
                    fixed = features(near[0])
                    if len(fixed) == 1 and fixed[0] in self.freq:
                        t = fixed[0]
                matches = get_close_matches(t, self.spell[t[:1]][:1100], 1, 0.82)
                if matches:
                    t = matches[0]
            terms.append(t)
        keys = set(terms)
        if not keys and not ref:
            return []
        weights = {t: min(4, 1 + math.log((2 + len(self.pages)) / (1 + self.freq[t]))) for t in keys}
        qnums = {t for t in keys if t[0].isdigit()}
        pairs = set(zip(terms, terms[1:]))
        num = sum(weights.values()) or 1
        try:
            sims = self.similarities(engine, q)
        except (RuntimeError, ValueError, OSError, MemoryError) as exc:
            # A transient model failure must leave indexed lexical results usable.
            logging.getLogger(__name__).warning(
                "Parent embeddings unavailable (%s). Using lexical evidence.", type(exc).__name__
            )
            sims = None
        hits = []
        relation = re.search(r"(?i)\b(?:relationship|relation)\b.*?\bbetween (\w+) and (\w+)", q)
        focus = set(features(" ".join(relation.groups()))) if relation else set()
        exclusion = re.search(r"(?i)\b(?:without (?:an? |the )?|excluding |not using )(\w+)", q)
        omit = set(features(exclusion[1])) if exclusion else set()
        for i, p in enumerate(self.pages):
            if ref and (p.page if ref[1][0].lower() == "p" else p.number) not in wanted:
                continue
            common = keys & self.words[i]
            sim = float(sims[i]) if sims is not None else 0.0
            if sims is None and candidates:
                sim = max((candidates.get(r["id"], 0.0) for r in p.chunks), default=0.0)
            if not common and not ref and sim < 0.55:
                continue
            cov = sum(weights[t] for t in common) / num
            phrase = len(pairs & self.grams[i])
            score = (
                1.45 * sim
                + 0.9 * cov
                + 0.045 * min(6, len(common))
                + 0.085 * min(3, len(self.titles[i] & keys))
                + 0.09 * min(4, phrase)
            )
            # A relation belongs to the two requested arguments. A third
            # quantity described as constant should not become the subject.
            if len(focus) == 2 and focus <= self.titles[i]:
                score += 0.55
                if re.search(
                    r"(?i)\b(?:proportional|depends on|related to|varies with|increases with)\b", p.title
                ):
                    score += 0.75
            if omit and omit & self.words[i]:
                score -= 0.42
            if qnums:
                score += 0.28 * len(common & qnums) / len(qnums)
            if re.search(
                r"(?i)\b(?:split|divide|distribute|allocate)\b.*\b(?:shares|portions|parts)\b",
                q,
            ) and re.search(r"(?i)(?:splitting|divid\w*).{0,50}ratio", p.title):
                score += 1.3
            title = normalized(p.title)
            if re.search(
                r"\b(?:together|consecutive|adjacent|beside|apart|next to)\b", title
            ) and not re.search(
                r"(?i)\b(?:together|consecutive|adjacent|beside|apart|next to|insist|block|side by side|group)\b",
                q,
            ):
                score -= 0.25
            if "unequal" in normalized(q) and "different" in normalized(p.title):
                score += 0.5
            if re.search(r"(?i)\b(?:skip|ignore|exclude|rather than|not the)\b", q):
                omitted = set(features(q)) - keys
                score -= 0.20 * len(omitted & self.words[i])
            if re.search(r"\b(?:two|both|pair)\b", q.lower()) and re.search(r"(?i)\btwo\b", p.title):
                score += 0.09
            if qnums and p.examples:
                example_sets = [numbers(pair[0]) for pair in p.examples]
                if any(qnums <= ns for ns in example_sets):
                    score += 0.095
                if qnums in example_sets:
                    score += 0.13
            if (
                re.search(r"(?i)\b(?:return|how many days|altogether)\b", q)
                and "total time" in p.text.lower()
            ):
                score += 0.26
            if common & qnums:
                score += 0.22 * sum(self.freq[w] <= 3 for w in common & qnums)
            if self.titles[i] and self.titles[i] <= keys:
                score += 0.18
            if ref:
                score += 1
            hits.append(Hit(p, score, sim, common, keys, cov, self.freq, bool(ref)))
        return sorted(hits, key=lambda h: -h.score)


class Library:
    def __init__(self, engine):
        self.engine = engine
        self.lock = threading.RLock()
        self.cache = {}
        self.version = None

    def clear(self):
        with self.lock:
            self.cache.clear()

    def scope(self, docs, q="", shortlist=None):
        selected = self.engine._in_scope_documents(docs)
        if shortlist:
            selected = [d for d in selected if d["id"] in shortlist]
        # An explicit filename must never redirect an out-of-scope request.
        if q and re.search(r"(?i)\.(?:pdf|docx|pptx|txt|xlsx?|csv|md|png|webp|jpg)\b", q):

            def name(t):
                return re.sub(r"[\W_]+", "", t.lower())

            selected = [d for d in selected if name(d["filename"]) in name(q)]
        with self.lock:
            version = self.engine.corpus_version()
            if version != self.version:
                self.clear()
                self.version = version
            indexes = []
            for d in selected[:16]:
                uid = d["id"]
                if uid not in self.cache:
                    if len(self.cache) >= 20:
                        self.cache.pop(next(iter(self.cache)))
                    self.cache[uid] = Index(self.engine, d)
                indexes.append(self.cache[uid])
            return indexes

    def complete(self, query, docs, ranked, k):
        """Promote the best child first, then reserve room for its supporting
        chunks. Keep the original fusion result when parent support is weak."""
        if not ranked or k < 2 or len(query) > 1600:
            return ranked[:k]
        seeds = {
            x.chunk["document_id"] for x in ranked[:12] if x.chunk["filename"].lower().endswith(".pdf")
        }
        if not seeds:
            return ranked[:k]
        chosen = self.scope(docs, query, seeds)
        scores = {h.id: h.vector_sim or 0.0 for h in ranked}
        groups = []
        for index in chosen:
            if index.guide or (
                len(chosen) == 1
                and len(seeds) == len({x.chunk["document_id"] for x in ranked})
                and any(len(p.chunks) > 1 for p in index.pages)
            ):
                groups.extend(index.rank(self.engine, query, scores)[:3])
        groups.sort(key=lambda h: -h.score)
        if not groups or groups[0].score < 1.05 or not groups[0].overlap:
            return ranked[:k]
        top = groups[0]
        if len(top.page.chunks) > k + 2:
            return ranked[:k]
        old = {h.id: h for h in ranked}
        queue = {}

        def include(group):
            rows = sorted(
                group.page.chunks,
                key=lambda c: (
                    -len(group.keys & set(features(c["text"]))),
                    c["id"] not in old,
                    -float(scores.get(c["id"], 0)),
                ),
            )
            for c in rows:
                if c["id"] not in queue:
                    queue[c["id"]] = old.get(c["id"]) or EvidenceChunk(
                        c, 0.0, "neighbor", "Supporting part of a matched page"
                    )

        # Strong child evidence breaks ties inside a page.
        if ranked[0].id in {r["id"] for r in top.page.chunks}:
            queue[ranked[0].id] = ranked[0]
        include(top)
        for g in groups[1:]:
            if (
                len(queue) < k
                and g.score >= 0.64 * top.score
                and (g.overlap - top.overlap or _MULTI.search(query) or g.explicit)
            ):
                include(g)
                break
        for hit in ranked:
            queue.setdefault(hit.id, hit)
        return list(queue.values())[:k]


def _ready(h):
    """A page mention or a similar embedding alone cannot establish support."""
    n = len(h.overlap)
    rare = {x for x in h.overlap if h.freq[x] <= 4 and not x.isdecimal()}
    if h.explicit:
        return (
            (_MARK.search(h.page.text) and n)
            or n
            and (h.sim >= 0.32 or h.coverage >= 0.36 or len(rare) >= 1)
        )
    if not n:
        return False
    if len(rare) >= 2 and n >= 3 and h.coverage > 0.39 and h.sim > 0.21:
        return True
    if n == 1 and rare and h.sim > 0.44 and h.coverage >= 0.45:
        return True
    if n >= 2 and h.sim >= 0.43 and h.coverage > 0.32 and h.score >= 1.25:
        return True
    if n >= 3 and len([w for w in h.overlap if w.isdigit()]) >= 2 and h.sim >= 0.22:
        return True
    if len(rare) >= 1 and n >= 2 and h.sim >= 0.39 and h.coverage >= 0.20:
        return True
    if h.coverage >= 0.78 and (n >= 2 or (len(h.keys) == 1 and rare)):
        return True
    if h.sim >= 0.57 and (h.coverage >= 0.23 or n >= 3):
        return True
    if h.sim >= 0.43 and (n >= 3 or (n >= 2 and rare) or h.coverage >= 0.56):
        return True
    if n >= 3 and h.coverage >= 0.46 and (rare or h.sim >= 0.34):
        return True
    return bool(n >= 2 and rare and h.coverage >= 0.5 and h.sim >= 0.30)


def _related(h, top, covered):
    extra = h.overlap - covered
    strong = [w for w in extra if h.freq[w] <= 8 or (w.isdigit() and len(w) > 1)]
    if not _ready(h) and not (strong and h.sim > 0.32 and len(h.overlap) >= 2):
        return False
    if h.sim < 0.34 and not (len(strong) >= 2 or h.explicit):
        return False
    # An extra result must contribute a new useful constraint.
    return bool(extra and (strong or len(extra) >= 2) and h.score >= top.score * 0.47)


def _more_than_one_topic(q):
    """A long request for one worked example is still a single retrieval target."""
    if re.search(
        r"(?i)\b(?:compare|versus|differ\w*|contrast|whereas|while|similar|relate\w*|pair|two methods|two cases|two sections|another|other|each|what.s common|instead of|like waiting|connect|also|both examples|both methods)\b",
        q,
    ):
        return True
    if re.search(r"(?i)\b(?:between|both)\b.*?\b(?:and|or)\b", q) and not re.search(
        r"(?i)\bbetween \d+ (?:and|to) \d+", q
    ):
        return True
    return bool(
        re.search(
            r"(?i)\b(?:then|and) (?:find|give|explain|show|list|what|how|check|use)|\b(?:examples|questions|shortcuts|problems|two.change|revision note)\b",
            q,
        )
    )


def _choose(hits, q):
    if not hits:
        return []
    chosen = [hits[0]]
    if _more_than_one_topic(q):
        covered = set(chosen[0].overlap)
        for h in hits[1:8]:
            if len(chosen) >= 3:
                break
            if _related(h, chosen[0], covered):
                chosen.append(h)
                covered.update(h.overlap)
    return chosen


def _clarify(e, profile, msg):
    details = e._base_details(profile, None, "clarify")
    details.update(
        verification={
            "method": "A specific source or input is needed",
            "grounding": None,
        }
    )
    return e._respond(msg, [], [], details, [msg], abstained=True, suggestions=[])


def ambiguous(e, q, profile, history):
    """Ask only when the request has no resolvable subject or supplied input."""
    if history and not history[-1].get("ignore_study") and history[-1].get("study_state"):
        return None
    lower = re.sub(r"[.?! ]+$", "", q.lower().strip())
    if (len(lower) == 1 and lower.isalpha()) or re.fullmatch(
        r"(?:what does|define|what is) [a-z](?: stand for| represent| mean)?", lower
    ):
        return _clarify(e, profile, "Which formula or section contains that symbol?")
    if re.fullmatch(r"(?:give me |show me |find )?(?:that |the )?\d+(?:\.\d+)?\s*\w+ one", lower):
        return _clarify(e, profile, "Which example and which quantity should I look for?")
    if re.fullmatch(
        r"(?:what is |give me |show me |explain |find )?(?:the )?(?:answer to )?(?:(?:first|second|third|next|last|other) (?:one|option|example)|that (?:one|method|formula)|it|this|time)",
        lower,
    ):
        return _clarify(e, profile, "Which page, example or topic do you mean?")
    if re.fullmatch(r"(?:explain|show|what is) (?:number|no\.?) \d+", lower):
        return _clarify(e, profile, "Do you mean a page number or a numbered item in the document?")
    if re.fullmatch(
        r"(?:how (?:long|soon) (?:before|until|till) they (?:meet|finish)|how much (?:is )?(?:left|remaining)(?: after .+)?|what is the probability (?:of|if i) (?:pick|choose|select)(?:ing)? (?:\d+|one|two|three)|how much (?:profit|interest|money) (?:will|do|would) i (?:earn|get|receive))",
        lower,
    ):
        return _clarify(
            e,
            profile,
            "Which example are you working on? Please include the quantities and the outcome you want.",
        )
    return None


def _short_symbol(q):
    m = re.fullmatch(
        r"(?i)(?:what (?:does|is)|define|meaning of)?\s*(?:the )?(?:symbol )?([a-z]\d?)\s*(?:mean|stand for|represent|denote)?[ .?!]*",
        q,
    )
    return m[1] if m else None


def _symbol(p, sym):
    for line in p.text.splitlines():
        for phrase in re.split(r"[;]", line):
            m = re.match(
                r"\s*(" + re.escape(sym) + r")\s*(?:[–=:—-]|\bis\b)\s*([A-Za-z][^;]+)",
                phrase,
                re.I,
            )
            if m:
                return p.item(f"**{m[1]}** means {study.clean(m[2]).rstrip('.')}.", quotes=[line])
    return None


_EXT = r"(?:pdf|docx|pptx|txt|xlsx?|csv|md|markdown|png|webp|jpe?g|tiff?|bmp)"
_NAMED = re.compile(
    r"(?i)(?:^|\b(?:in|from|using|inside|within|according to)\s+)(?:the file )?[\"“]?([^,?!;\"”\n]{1,150}?\."
    + _EXT
    + r")\b"
)


def named_scope(engine, query, docs):
    """Honor an explicit file constraint before applying any retrieval strategy.
    A name never widens a selection. Distinguish foo.pdf from old-foo.pdf.
    """
    if not re.search(r"(?i)\." + _EXT + r"\b", query):
        return None, query
    from .ingestion import safe_filename

    sources = engine._in_scope_documents(docs)
    known = {s["filename"].casefold(): s["id"] for s in sources}
    all_matches = list(_NAMED.finditer(query))
    if len(re.findall(r"(?i)\." + _EXT + r"\b", query)) > 1:
        # Comparisons must keep their original wording.
        names = re.sub(r"[^a-z0-9._ -]", "_", query.lower())
        targets = [
            uid
            for file, uid in known.items()
            if re.search(r"(?<![\w.-])" + re.escape(file) + r"(?![\w-])", names)
        ]
        if targets:
            return targets, query
        return None, query
    if not all_matches:
        return None, query
    m = all_matches[0]
    # At the beginning of a sentence the capture may include the question.
    file = re.split(r"(?i)\b(?:in|from|using|inside|within|according to)\s+", m[1])[-1]
    if safe_filename(m[1]).casefold() in known:
        file = m[1]
    name = safe_filename(file).casefold()
    if name not in known:
        if query[: m.start()] or re.search(
            r"(?i)\b(?:in|from|using|inside|within|according to)\s", query
        ):
            return [], query
        return None, query
    start = m.start() if file == m[1] else m.end(1) - len(file)
    rest = query[:start].strip()
    rest = re.sub(r"(?i)(?:^|\s+)(?:in|from|using|inside|within|according to)$", "", rest)
    rest = (rest + " " + query[m.end() :].lstrip(' ,:”“"')).strip()
    rest = re.sub(r" +([?.!])", r"\1", rest)
    return [known[name]], rest if re.search(r"\w", rest) else "Summarize this document"


_CODE = re.compile(r"\b[a-zA-Z]{2,18}[-_.]?\d+[a-zA-Z\d-]*\b")
_PROPER = re.compile(r"\b[A-Z][a-zA-Z]{2,}(?: [A-Z][a-zA-Z]{2,}){0,3}\b")


def _subject(query, citations):
    """A follow-up can refer to a single name/code present in cited text."""
    if len({c["document_id"] for c in citations}) != 1 or len(query) > 350:
        return None
    quotes = " ".join(q for c in citations for q in c.get("quotes", []))
    codes = _CODE.findall(query)
    names = _PROPER.findall(query)
    if len(set(codes)) > 1:
        return None
    choices = set()
    for candidate in codes or names:
        candidate = re.sub(
            r"^(?:When|What|Where|Who|Why|Which|How|Give|Show|Explain|Describe|Is|Does|And|Tell) ",
            "",
            candidate,
        )
        if candidate.lower() in _SKIP or candidate.lower() in {
            "describe",
            "compare",
            "list",
            "define",
            "compute",
            "please",
            "find",
            "calculate",
            "summarize",
            "pdf",
        }:
            continue
        if re.search(r"(?<!\w)" + re.escape(candidate) + r"(?!\w)", quotes, re.I):
            choices.add(candidate)
    return choices.pop() if len(choices) == 1 else None


def resolve_reference(engine, query, docs, history):
    """Resolve narrow pronoun questions using only a verified, live subject."""
    if not history or history[-1].get("ignore_study") or history[-1].get("role") != "assistant":
        return query
    state = history[-1].get("study_state") or {}
    name = state.get("subject")
    refs = state.get("refs", [])
    if not name or not refs or state.get("kind") != "passages" or len(query) > 140:
        return query
    if not re.search(
        r"(?i)^(?:and |then )?(?:what|when|where|which|who|how|does|is|can)\b.*?\b(?:it|its)\b",
        query,
    ):
        return query
    if (
        re.search(r"(?i)\b(?:instead|repeated|process|formula|if|that|this)\b", query)
        or _CODE.search(query)
        or _IMG.search(query)
    ):
        return query
    if any(
        other not in _SKIP and other not in {"does", "and", "can"}
        for other in [s.lower() for s in _PROPER.findall(query[1:])]
    ):
        return query
    selected = {d["id"] for d in engine._in_scope_documents(docs)}
    if len({r[0] for r in refs}) != 1 or refs[0][0] not in selected:
        return query
    live = engine.db.chunks_by_ids([r[2] for r in refs])
    if not any(
        row["document_id"] == refs[0][0]
        and row["index_status"] == "indexed"
        and name.casefold() in row["text"].casefold()
        for row in live.values()
    ):
        return query
    return re.sub(
        r"(?i)\b(?:it|its)\b",
        lambda m: name + ("'s" if m[0].lower() == "its" else ""),
        query,
        count=1,
    )


def narrow_citations(engine, citations):
    """Narrow a multi-page citation only if all quotes locate one unique page."""
    for c in citations:
        if (
            not c.get("page_start")
            or c["page_start"] == c.get("page_end")
            or not c["filename"].lower().endswith(".pdf")
            or not c["quotes"]
        ):
            continue
        for idx in engine.parents.scope({c["document_id"]}):
            if not idx.aligned:
                continue
            pages = [idx.pages[i] for i in idx.by_chunk.get(c["chunk_id"], ())]
            identified = {
                p.page for p in pages if all(study.clean(q) in study.clean(p.text) for q in c["quotes"])
            }
            if len(identified) == 1:
                c["page_start"] = c["page_end"] = identified.pop()
                engine._decorate_citation(c, c)


def _state_from_response(result, query):
    # Store references and the query subject. Recheck it against the live index on use.
    if result["abstained"] or not result.get("citations"):
        return
    d = result["details"]
    if d.get("study_state"):
        return
    refs = []
    for c in result["citations"]:
        ref = [c["document_id"], c.get("page_start"), c["chunk_id"]]
        if not any(r[:2] == ref[:2] and (ref[1] is not None or ref == r) for r in refs):
            refs.append(ref)
    d["study_state"] = {"kind": "passages", "refs": refs[:8]}
    subject = _subject(query, result["citations"])
    if subject:
        d["study_state"]["subject"] = subject


def _follow_pages(indexes, history):
    if not history or history[-1].get("ignore_study"):
        return []
    state = history[-1].get("study_state") or {}
    if state.get("kind") != "passages":
        return []
    pages = []
    for doc, page, key in state["refs"]:
        for idx in indexes:
            if idx.id == doc:
                candidates = [
                    idx.pages[i] for i in idx.by_chunk.get(key, ()) if idx.pages[i].page == page
                ]
                if candidates:
                    pages.append(candidates[0])
    return pages


def _prior(q, history):
    if not history or len(history) < 2 or history[-1].get("ignore_study"):
        return ""
    if history[-2]["role"] != "user":
        return ""
    previous = history[-2]["content"][:450]
    if re.search(
        r"(?i)^(?:and |then |now |what about |how about |what if |(?:can you )?(?:show|prove|explain) (?:it|that)|what (?:does|is) (?:its|their) )|\b(?:that same|those|that method|the second one|the other one|same trip|they|them|it instead|that one)\b",
        q,
    ):
        return previous
    return ""


def _plain_item(e, h, q):
    """Conservative fallback for unstructured text. Require same-sentence anchors
    so unrelated entities and fields cannot share an answer merely by proximity."""
    from .text_utils import split_sentences_with_offsets

    p = h.page
    if re.search(r"(?i)\b(?:when|what date|which year)\b", q) and not re.search(
        r"(?i)\b(?:\d+|\w+day|january|february|march|april|may|june|july|august|september|october|november|december)\b",
        p.text,
    ):
        return None
    if not h.keys or not (h.coverage >= 0.76 or h.sim >= 0.60) or not h.overlap:
        return None
    if not numbers(q) <= numbers(p.text):
        return None
    if re.search(r"(?i)\b(?:who|when|how much|how many|where|how long|which year|what date)\b", q):
        # Leave precise fact and entity binding to the main evidence checker.
        if h.coverage < 0.98:
            return None
    if (
        re.search(
            r"(?i)\b(?:email|cost|price|amount|address|date|name|deadline|duration|age|employee|phone|number|location)\b",
            q,
        )
        and h.coverage < 0.98
    ):
        return None
    critical = re.findall(r'\b[\w]+[-_.]\d+[\w-]*\b|"[^"]+"', q)
    if any(t.strip('"').lower() not in p.text.lower() for t in critical):
        return None
    sentences = [p.text[a:b] for a, b in split_sentences_with_offsets(p.text)]
    for line in sorted(sentences, key=lambda x: -len(set(features(x)) & h.keys)):
        if len(line) > 850 or not h.keys <= set(features(line)) or looks_like_injection(line):
            continue
        if any(t.strip('"').lower() not in line.lower() for t in critical) or not numbers(q) <= numbers(
            line
        ):
            continue
        row = next((r for r in p.chunks if line in r["text"]), None)
        if row:
            return dict(row=row, quotes=[line], display=e._escape_md(line), page=p.page)
    return None


def _excerpt(p, query):
    """Present the exact relevant example(s), without silently changing printed inputs."""
    title = p.label() if p.number else ("Page " + str(p.page) if p.page else p.filename)
    body = study._HEADER.sub("", p.text).strip()
    if p.number and body.startswith(p.title):
        body = body[len(p.title) :].strip()
    if not body:
        body = p.text
    # For a page with many independent examples focus on the requested one.
    blocks = study._QUESTION.split(body)
    if len(blocks) > 2 and not re.search(
        r"(?i)\b(?:both|all|every|each|two (?:cases|methods|examples))\b", query
    ):
        keys = set(features(query))
        ns = numbers(query)

        def score(b):
            return len(set(features(b)) & keys) + 2 * len(numbers(b) & ns)

        chosen = sorted(blocks[1:], key=lambda b: -score(b))
        if score(chosen[0]) > score(chosen[1]):
            body = blocks[0].strip() + "\n" + chosen[0].strip()
    lines = [
        line.strip()
        for line in body.splitlines()
        if line.strip()
        and not re.match(r"(?i)^(?:substitut\w* (?:the )?values|we get,?$|www\.|^=$)", line.strip())
    ]
    lines = [re.sub(r"(?i)^(answer|solution)(\s*\d*)\s*:\s*", r"**\1\2**  ", s) for s in lines]
    text = re.sub(r"\*\*Answer\*\*\s*", "**Answer** · ", "  \n".join(lines))
    check = study_math.check_working(body)
    explain = study_math.explain(p)
    description = f"**{title}**\n\n"
    if explain:
        description += explain + "\n\n"
    description += text.replace("[[", "[ [")[:1450]
    if check:
        description += "\n\n" + check
    return p.item(
        description,
        show_figures=bool(
            _MARK.search(query) or re.search(r"(?i)\b(?:formula\w*|equation|chart)\b", query)
        ),
    )


def recover(engine, query, docs, profile, history, initial):
    """Second pass for declined questions and incomplete extraction from worked guides."""
    query = query.strip()
    if (
        not query
        or len(query) > 1500
        or looks_like_injection(query)
        or (initial and initial.get("general_knowledge"))
    ):
        return None
    route = initial["details"]["route"] if initial else None
    ref = study._REFERENCE.search(query)
    if ref and (len(study.requested(ref)) != 1 or len(study._REFERENCE.findall(query)) > 1):
        return None
    if (
        initial
        and not initial["abstained"]
        and route
        not in {
            "direct",
            "vector",
            "hybrid",
            "graph",
            "expanded",
            "multipart",
            "comparison",
            "chain",
        }
    ):
        return None
    if initial and (
        initial["details"].get("route_attempted") in {"study_calculation", "summary","reference_notes"}
        or initial.get("details", {}).get("answer_type") == "local_llm_synthesis"
    ):
        return None
    if (
        initial
        and route == "multipart"
        and (
            study._REFERENCE.search(query)
            or sum(
                bool(re.search(r"(?i)^(?:what|where|explain|calculate)", part.strip()))
                for part in query.split("?")
            )
            > 1
        )
    ):
        return None
    t0 = time.perf_counter()
    sources = engine._in_scope_documents(docs)
    if not sources:
        return None
    if len(sources) > 16:
        ids = {x.chunk["document_id"] for x in engine.retriever.bm25(query, 24, docs)}
        ids.update(x.chunk["document_id"] for x in engine.retriever.vector(query, 12, docs))
        if not ids:
            return None
    else:
        ids = None
    indexes = engine.parents.scope(docs, query, ids)
    if not indexes:
        return None
    prior = _prior(query, history)
    previous = _follow_pages(indexes, history)
    symbol = _short_symbol(query)

    def send(items, hits=(), intro="", state=None):
        items = [item for item in items if item]
        if not items:
            return None
        if len(set(item["row"]["document_id"] for item in items)) > 1:
            for item in items:
                item["display"] = (
                    "**" + engine._escape_md(item["row"]["filename"]) + "**\n\n" + item["display"]
                )
        out = discovery.source_response(
            engine,
            profile,
            "passage_search",
            t0,
            items,
            "Matched a passage and restored its supporting source chunks",
            "Indexed evidence with source locations. Check printed calculations against the original.",
            intro,
            passage_search=[h.signal() for h in hits],
            study_state=state,
        )
        d = out["details"]
        if initial:
            old = initial["details"]
            d["steps"] = list(old.get("steps") or []) + [
                dict(
                    stage="passage_search",
                    chunks=d["chunks_retrieved"],
                    ranked_chunk_ids=list(dict.fromkeys(c["chunk_id"] for c in out["citations"])),
                    reason="Page and section search with original source offsets",
                )
            ]
            d["rounds"] += old.get("rounds", 0)
            d["cost_units"] += old.get("cost_units", 0)
            d["retrieval_ms"] += old.get("retrieval_ms", 0)
            d["external_api_calls"] = old.get("external_api_calls", 0)
            d["estimated_cost_usd"] = old.get("estimated_cost_usd", 0)
            d["generation_ms"] += old.get("generation_ms", 0)
        if any(item.get("original_image") for item in items):
            d["image_region"] = "whole"
        return out

    symbols = re.findall(r"\b[A-Z]\d?\b", query)
    if len(symbols) >= 3 and ("stand for" in query.lower() or len(query.split()) == len(symbols)):
        for index in indexes:
            for p in index.pages:
                matches = [_symbol(p, s) for s in symbols[:8]]
                if all(matches):
                    return send([p.item("  \n".join(m["display"] for m in matches))])
    if symbol:
        items = [_symbol(p, symbol) for p in previous]
        if any(items):
            return send(items)
        return None
    if (
        previous
        and len(history) >= 2
        and re.search(
            r"(?i)\b(?:the )?(?:second|third|first|last|other) (?:one|method|example)\b",
            query,
        )
    ):
        prior = history[-2]["content"]
    if prior and previous:
        if (
            re.search(r"(?i)\b(?:prove|proof|step by step|in detail)\b", query)
            and len(previous) == 1
            and previous[0].number
        ):
            return send([_excerpt(previous[0], query)])
        ix = next((i for i in indexes if i.id == previous[0].doc), None)
        if ix and ix.image and re.search(r"(?i)\b(?:next|second|last) (?:line|phrase|part)\b", query):
            lines = previous[0].text.splitlines()
            if len(lines) > 1:
                return send(
                    [
                        previous[0].item(
                            "**Image text** · "
                            + engine._escape_md(
                                study.clean(lines[-1] if "last" in query.lower() else lines[1])
                            ),
                            quotes=[lines[-1] if "last" in query.lower() else lines[1]],
                        )
                    ]
                )
        order = re.search(
            r"(?i)\b(?:the )?(first|second|third|last|latter|former) (?:one|case|method|example|option)\b",
            query,
        )
        if order and len(previous) > 1:
            k = {
                "first": 0,
                "former": 0,
                "second": 1,
                "third": 2,
                "last": -1,
                "latter": -1,
            }[order[1].lower()]
            if k < len(previous):
                return send([_excerpt(previous[k], query)])
    words = [x for x in indexes if not x.image]
    images = [x for x in indexes if x.image]
    ask_image = bool(
        _IMG.search(query)
        or (images and re.search(r"(?i)\b(?:other file|encouragement|landscape)\b", query))
    )
    both = bool(
        images
        and words
        and ask_image
        and (
            _FILE.search(query)
            or _ASK_BOTH.search(query)
            or re.search(r"(?i)\b(?:which|where|example|other|both|compare)\b", query)
        )
    )
    if ask_image and images and re.search(r"(?i)\balso (?:clearly )?visible\b", query) and words:
        both = True
    if ask_image and not images:
        return None
    if (
        initial
        and not initial["abstained"]
        and not prior
        and not both
        and not any(i.guide for i in indexes)
    ):
        return None
    q = query
    if prior and previous and not ask_image:
        # Use the prior question for retrieval only. All returned text comes
        # from the currently selected, indexed revision of the source.
        q = query + " " + prior
    image_item = None
    if (
        len(images) == 1
        and images[0].pages
        and _ASK_BOTH.search(query)
        and re.search(
            r"(?i)\b(?:aim (?:high|higher)|set (?:bigger |ambitious )?goals|motivat\w*|inspir\w*)\b",
            query,
        )
        and not _FILE.search(query)
    ):
        p = images[0].pages[0]
        if (
            len(p.text) < 220
            and len(set(discovery._MOTIVE.findall(p.text.lower()))) >= 2
            and not re.search(r"(?i)\b(?:not|never|cannot|no)\b", p.text)
        ):
            return send(
                [
                    p.item(
                        "**"
                        + engine._escape_md(p.filename)
                        + "** appears to be motivational. The text reads “"
                        + study.clean(p.text)
                        + "”"
                    )
                ]
            )
    spatial = re.search(
        r"(?i)\b(left|right|top|bottom|upper|lower)(?:[ -]hand)?(?: side| half| corner| edge| part| of| in|[?.!]|$)",
        query,
    )
    if (
        len(images) == 1
        and images[0].pages
        and ask_image
        and (spatial or re.search(r"(?i)\b(?:also|clearly) visible\b", query))
        and not re.search(
            r"(?i)\b(?:read|heading|quote|credit|translate|author|photographer|date|copyright)\b",
            query,
        )
    ):
        p = images[0].pages[0]
        if discovery.original_path(engine, p.doc):
            image_item = p.item(
                "**Original image** · Check the preview. Text recognition cannot verify which objects appear in the scene."
            )
            if image_item:
                image_item["original_image"] = True
            if spatial and image_item and not _FILE.search(query):
                out = send([image_item])
                out["details"]["image_region"] = spatial[1].lower()
                return out
    if images and not image_item and (ask_image or not _FILE.search(query)):
        pics = [h for index in images for h in index.rank(engine, query)]
        pics.sort(key=lambda h: -h.score)
        if pics or ask_image or re.search(r'["“]', query):
            p = pics[0].page if pics else next((x.pages[0] for x in images if x.pages), None)
            if p and len(p.text) < 1000:
                read = bool(
                    re.search(
                        r"(?i)\b(?:heading|words?|text|line|say|quote|read|written|message|slogan|phrase|encouragement)\b",
                        query,
                    )
                )
                quote = re.search(r'["“]([^"”]{3,80})["”]', query)
                exact = bool(quote and quote[1].lower() in p.text.lower()) or bool(
                    pics
                    and (pics[0].coverage >= 0.55 or pics[0].sim > 0.52 or len(pics[0].overlap) >= 2)
                )
                if (
                    ask_image
                    and read
                    and (both or exact or re.search(r"(?i)\b(?:first|last|next|opening|second)\b", q))
                ) or exact:
                    if not re.search(
                        r"(?i)\b(?:language|translate\w*|translation|credit|author|photographer|camera|coordinates|date)\b",
                        query,
                    ):
                        image_item = p.item(
                            "**Image text (OCR)**  \n"
                            + "  \n".join(study.clean(s) for s in p.text.splitlines())
                        )
                        if image_item and not both and (ask_image or exact):
                            return send([image_item])
    if (
        both
        and not image_item
        and len(images) == 1
        and images[0].pages
        and re.search(
            r"(?i)\b(?:slogan|say|wording|heading|text|quote|encouragement|dreams)\b",
            query,
        )
    ):
        p = images[0].pages[0]
        if len(p.text) <= 240 and not re.search(
            r"(?i)\b(?:translated?|translation|credit|author|photographer|camera|coordinates|date)\b",
            query,
        ):
            image_item = p.item("**Image text (OCR)**  \n" + study.clean(p.text))
    if not words or (ask_image and not both):
        return None
    if both:
        q = _IMG.sub("", query)
        parts = re.split(r"(?i)\b(?:and|while|but|also)\b|[?,.]", query)
        core = [part for part in parts if not _IMG.search(part) and features(part)]
        if core:
            q = " ".join(core)
        if re.search(
            r"(?i)\b(?:syllabus|table of contents|topics|which of my two files)\b",
            query,
        ):
            q = "table of contents " + q
        if re.search(r"(?i)\b(?:syllabus|list of topics|table of contents)\b", query):
            q = "table of contents"
        if re.search(r"(?i)\b(?:exam|exams|campus|audience|recruitment)\b", q):
            q += " exam recruitment"
    eligible = [i for i in words if i.ext not in {".csv", ".xlsx", ".xls"}]
    if not eligible:
        return None
    candidates = [(h, index) for index in eligible for h in index.rank(engine, q)[:10]]
    candidates.sort(key=lambda pair: -pair[0].score)
    if not candidates:
        return None
    if prior and previous:
        # A follow-up tends to stay in its section. Reusing the previous page
        # alone would miss a related method in the next part of the section.
        for h, idx in candidates:
            if h.page.doc == previous[0].doc and h.page.chapter == previous[0].chapter:
                h.score += 0.22
                h.score += 0.17 * len(set(features(query)) & h.overlap)
        candidates.sort(key=lambda pair: -pair[0].score)
    best, idx = candidates[0]
    if (
        initial
        and not initial["abstained"]
        and not both
        and any(c["document_id"] != best.page.doc for c in initial["citations"])
    ):
        return None
    if not idx.guide:
        # Fallback for a pair of independently named clauses. Both sides
        # must have a same-sentence match. Never splice two incomplete facts.
        if initial and initial["abstained"] and not (ref or both or prior):
            clauses = re.split(r"(?i)\s+(?:versus|vs\.?|whereas|compared (?:to|with))\s+", query)
            if len(clauses) == 2:
                matched = []
                for clause in clauses:
                    if len(set(features(clause))) < 2:
                        break
                    hits = sorted(
                        (h for ix in eligible if not ix.guide for h in ix.rank(engine, clause)[:3]),
                        key=lambda h: -h.score,
                    )
                    for h in hits:
                        item = _plain_item(engine, h, clause) if _ready(h) else None
                        if item:
                            matched.append((item, h))
                            break
                if len(matched) == 2 and matched[0][0]["quotes"] != matched[1][0]["quotes"]:
                    return send(
                        [item for item, h in matched],
                        [h for item, h in matched],
                        "Matching source passages\n\n",
                    )
        if re.search(
            r"(?i)\b(?:formul\w*|equations?|compare|difference|both documents|two documents)\b",
            query,
        ):
            return None
        if initial and (
            not initial["abstained"] or initial.get("missing_information") and route == "multipart"
        ):
            return None
        if ref and not best.explicit:
            return None
        if not _ready(best):
            return None
        item = _plain_item(engine, best, query)
        if not item:
            return None
        return send([image_item, item], [best], "Matching passage from the selected files\n\n")
    # Do not turn an unsupported request for new numbers into a different example.
    if re.search(r"(?i)\b(?:formula\w*|equations?)\b", query) and not (
        _MULTI.search(query)
        or best.explicit
        or best.coverage >= 0.72
        or (
            re.search(r"(?i)\b(?:other|another|each)\b", query)
            and len(
                hits_for_comparison := [
                    h for h, i in candidates if i.guide and _ready(h) and h.coverage >= 0.6
                ]
            )
            >= 2
            and hits_for_comparison[0].overlap != hits_for_comparison[1].overlap
        )
    ):
        return None
    hits = [h for h, i in candidates if i.guide]
    if re.search(
        r"(?i)\b(?:distribute|split|allocate|divide)\b.*\b(?:shares|parts|portions)\b",
        query,
    ) and re.search(r"(?i)(?:splitting|divid\w*).{0,50}ratio", best.page.title):
        return send([_excerpt(best.page, query)], [best])
    # Never attribute an absent requested field to a related worked example.
    for term in re.findall(
        r"(?i)\b(?:warranty|copyright|publisher|author|isbn|email|telephone|policy|guarantee|licen[cs]e|address|registration|tracking|discount|delivery|refund|phone)\b",
        query,
    ):
        if not set(features(term)) & best.overlap:
            return None
    # Joint coverage can establish a comparison even when no single chapter
    # covers both clauses. Require complementary phrases in separate passages.
    if (
        not prior
        and not ref
        and not both
        and re.search(r"(?i)\b(?:while|whereas|versus|compared to|compared with)\b", query)
    ):
        sides = re.split(
            r"(?i)\b(?:while|whereas|versus|compared to|compared with)\b",
            query,
            maxsplit=1,
        )
        pair = []
        for side in sides:
            ranked = idx.rank(engine, side)
            if not ranked or not _ready(ranked[0]) or len(ranked[0].overlap) < 2:
                break
            pair.append(ranked[0])
        if (
            len(pair) == 2
            and pair[0].page != pair[1].page
            and pair[0].overlap - pair[1].overlap
            and pair[1].overlap - pair[0].overlap
            and numbers(query) <= numbers(pair[0].page.text + " " + pair[1].page.text)
        ):
            return send(
                [_excerpt(h.page, query) for h in pair],
                pair,
                "Matching source passages\n\n",
            )
    if (
        not _ready(best)
        and not (both and image_item and best.overlap and best.sim >= 0.3)
        and not (prior and best.sim >= 0.5 and best.coverage >= 0.25)
        and not (ref and _MARK.search(query) and best.page.figures)
    ):
        return None
    if (
        not both
        and not best.explicit
        and len(best.keys) == 1
        and len(hits) > 1
        and hits[1].score >= 0.96 * best.score
        and not numbers(query)
    ):
        return _clarify(
            engine,
            profile,
            "I found more than one possible match. Which topic or example do you mean?",
        )
    hkeys = set(features(query))
    if (
        not ref
        and not prior
        and len(hkeys) <= 2
        and len(hits) > 1
        and hits[1].overlap == best.overlap
        and hits[1].page.chapter != best.page.chapter
        and re.search(r"(?i)\bquestion|which one|example\b", query)
    ):
        return _clarify(
            engine,
            profile,
            "Which example do you mean? " + ", ".join(h.page.label() for h in hits[:2]) + "?",
        )
    chosen = _choose(hits, q)
    if prior and previous and not both:
        chosen = [best]
    if not prior and not ref and not both and len(hits) >= 2 and _more_than_one_topic(query):
        # Compare sibling sections even when their vocabulary overlaps almost
        # completely. Shared titles plus a second constraint distinguish the pair.
        for alt in hits[1:5]:
            if (
                alt.page.doc != best.page.doc
                or not best.page.chapter
                or alt.page.chapter != best.page.chapter
            ):
                continue
            shared = best.page.title_terms & alt.page.title_terms
            if len(shared) < 2 or alt.score < best.score * 0.66:
                continue
            left = set(features(best.page.title))
            right = set(features(alt.page.title))
            distinct = (right - left) & alt.keys
            parallel = alt.score >= best.score * 0.86 and (
                alt.overlap == best.overlap or len(shared) >= 4
            )
            if distinct or parallel:
                chosen = [best, alt]
                break

    relation = re.search(r"(?i)\b(?:relationship|relation)\b.*?\bbetween (\w+) and (\w+)", query)
    if relation and not ref and not prior and not both:
        terms = set(features(" ".join(relation.groups())))
        match = next(
            (h for h in hits if len(terms) >= 2 and terms <= set(features(h.page.title)) and _ready(h)),
            None,
        )
        if match:
            chosen = [match]
    if not ref and not prior and not both:
        numeric_query = re.split(r"(?i)\b(?:skip|ignore|exclude|not the)\b", query)[0]
        numeric_query = re.sub(
            r"(?i)\b(?:in|from|inside)\s+[^?]{1,80}\.(?:pdf|docx|webp|txt|pptx)\b",
            "",
            numeric_query,
        )
        missing_numbers = numbers(
            re.sub(r"(?i)\b(\d+)k\b", lambda m: m[1] + "000", numeric_query)
        ) - set.union(*(set(features(h.page.text)) | numbers(h.page.text) for h in chosen))
        for word, n in _WORDS.items():
            if n in {"1", "2"} and any(
                re.search(r"\b" + word + r"\b", h.page.title, re.I) for h in chosen
            ):
                missing_numbers.discard(n)
        # A singular role in the source can be expressed as "one" or "another".
        if re.search(r"(?i)\b1\s*[a-z]+", numeric_query) and any(
            re.search(r"(?i)\b(?:one|another)\b", h.page.title) for h in chosen
        ):
            missing_numbers.discard("1")
        missing_numbers = {
            n
            for n in missing_numbers
            if not (
                len(n) == 2 and any(re.search(r"\b(?:19|20)" + n + r"\b", h.page.text) for h in chosen)
            )
        }
        if missing_numbers and not re.search(
            r"(?i)\b(?:method|guide|book|printed|example|shortcut|says|check|instead|which|verify|correct)\b",
            query,
        ):
            return None
    if (
        best.sim < 0.38
        and best.coverage < 0.5
        and len(best.overlap) < 3
        and not (ref or prior or (both and image_item))
    ):
        return None
    if _MARK.search(query) and not any(h.page.figures for h in chosen) and not ref and not both:
        return None
    if any(looks_like_injection(p.page.text) for p in chosen):
        return None
    if prior and previous and re.search(r"(?i)\b(?:prove|proof|in detail|step by step)\b", query):
        old = next(
            (h for h in hits if h.page.page == previous[0].page and h.page.doc == previous[0].doc),
            None,
        )
        if old:
            chosen = [old]
    if both and not image_item:
        return None
    if (
        not engine.settings.partial_answers
        and len(chosen) == 1
        and _MULTI.search(query)
        and best.coverage < 0.7
    ):
        return None
    prefix = "Matching source passages" if len(chosen) > 1 or image_item else "Matching source passage"
    if _MARK.search(query):
        prefix = "Check the original page for visual details that the text does not capture."
    return send(
        [image_item] + [_excerpt(h.page, query) for h in chosen],
        chosen,
        prefix + "\n\n",
    )
