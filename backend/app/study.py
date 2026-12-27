"""Page-aligned PDF retrieval for worked examples, comparisons and scoped reading.

Use the original text offsets for evidence. Never transfer a solution across a page,
a question boundary or a selected document. Page numbers are physical PDF pages.
"""
from __future__ import annotations

import re
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass

from . import discovery, formulas, study_math
from .shortcuts import _HEADER
from .text_utils import content_terms, looks_like_injection

_REFERENCE = re.compile(
    r"\b(pages?|pgs?\.?|shortcuts?|tricks?)\s*(?:no\.?|number|#)?\s*(\d{1,6})\b"
    r"((?:\s*(?:[-–—,]|to\b|through\b|and\b)\s*(?:(?:pages?|shortcuts?|tricks?)\s*)?#?\d{1,6}\b)*)", re.I)
_COMPARE = re.compile(r"\b(?:compar(?:e|ison|ing)|differences?|differentiate|contrast|vs|versus|distinguish)\b", re.I)
_PRACTICE = re.compile(r"\b(?:quiz|mcqs?|multiple[- ]choice|practi[cs]e|questions|exercises|problems with (?:solutions|answers)|test me)\b", re.I)
_LOCATE = re.compile(r"\b(?:which|what|where|find|give|list|show)\b.*?\b(?:pages?|page numbers?|shortcuts?)\b|\bwhere (?:is|are|can)\b", re.I)
_METHODS = re.compile(r"\b(?:methods|techniques|strategies|types|approaches|ways|rules|concepts)\b", re.I)
_EXAMPLE = re.compile(r"\b(?:examples?|solutions?|solv\w*|step by step|worked|question|answers?|exercises?)\b", re.I)
_QUESTION = re.compile(r"(?im)^\s*(?:question|problem|exercise|q)\s*(?:#?\d+)?\s*[:.]\s*")
_ANSWER = re.compile(r"(?im)^\s*(?:answer|solution|ans)\s*(?:#?\d+)?\s*[:.]\s*")
_SKIP = set(content_terms("""what which where explain explanation how this your given find get give show me please
     key main concept important basic detail detailed summarize summarise summary describe discuss discuss
     teach learn understand simple-terms words terms step steps rules apply example examples solve solving
     answer answers question questions problem practice exercise exercises quiz sample solutions solution
     question solved calculation calculate compute provided technique techniques method
     methods strategies ways types approach approaches using use used page pages number numbers topic topics
     pdf document chapter section guide book shortcut shortcuts trick tricks according based covered
     include includes including comes mentioned refer contains contain explains from relevant covers
     list only difference compare comparison between both also formulas formula formulae equations
     tell briefly short detail please need want help one first second third respectively versus vs
     happen result results total concept concepts test case cases along"""))


def terms(text):
    text = re.sub(r"(?i)\bworked(?= (?:examples?|solutions?|problems?))", " ", text)
    text = re.sub(r"(?i)\b(?:the )?(?:same|equal|identical)\b", "equal", text)
    text = re.sub(r"(?i)\b(?:in simple (?:terms|words|language)|step[- ]by[- ]step|in detail)\b", "", text)
    text = re.sub(r"(?i)\bs\.?i\.?\b", "simple interest", text)
    text = re.sub(r"(?i)\bc\.?i\.?\b", "compound interest", text)
    text = re.sub(r"(?i)\b(?:ages|aged)\b", "age", text)
    text = re.sub(r"(?i)\b(?:distances)\b", "distance", text)
    text = re.sub(r"(?i)\b(?:p\s*&\s*l)\b", "profit loss", text)
    text = re.sub(r"(?i)\b(?:gains?)\b", "profit", text)
    text = re.sub(r"(?i)\b(?:bicycle)\b", "bike", text)
    return set(content_terms(text)) - _SKIP


def requested(match):
    """Parse lists and ranges without expanding unbounded user input."""
    out = [int(match[2])]
    for sep, n in re.findall(r"([-–—,]|to\b|through\b|and\b)\s*(?:(?:pages?|shortcuts?|tricks?)\s*)?#?(\d+)", match[3], re.I):
        end = int(n)
        if sep.lower() in {"to", "through", "-", "–", "—"}:
            if not 0 <= end - out[-1] < 100:
                return []
            out.extend(range(out[-1] + 1, end + 1))
        else:
            out.append(end)
    return list(dict.fromkeys(out)) if len(out) <= 100 and min(out) > 0 else []


def clean(s):
    return " ".join(s.split()).strip().replace("[[", "[ [")


@dataclass
class Page:
    doc: str
    filename: str
    page: int
    number: int | None
    chapter: str
    title: str
    text: str
    chunks: list
    figures: tuple

    def __post_init__(self):
        self.heading_terms = terms(self.chapter)
        self.title_terms = terms(self.title)
        self.body_terms = terms(self.text)
        self.examples = []
        for block in _QUESTION.split(self.text):
            split = _ANSWER.split(block, maxsplit=1)
            if len(split) != 2:
                continue
            prompt, solution = split
            prompt = _HEADER.sub("", prompt).strip()
            if self.title and prompt.startswith(self.title):
                prompt = prompt[len(self.title):].strip()
            answer, *_ = re.split(r"(?im)^\s*(?:note|alternate method)\s*:", solution)
            answer = answer.strip()
            if len(clean(prompt)) > 8 and answer and clean(answer) != "=":
                self.examples.append((prompt.strip(), answer))

    def label(self):
        prefix = f"Shortcut #{self.number} · " if self.number else ""
        return prefix + self.title.rstrip(".") + f" (p. {self.page})"

    def item(self, display, *, quotes=None, show_figures=False):
        """Highlight relevant lines and include all supporting chunks on this page."""
        chosen = defaultdict(list)
        rows = {}
        for part in (quotes or [self.text]):
            for line in part.splitlines():
                line = line.strip()
                if not line:
                    continue
                for r in self.chunks:
                    if line in r["text"]:
                        rows[r["id"]] = r
                        if line not in chosen[r["id"]]:
                            chosen[r["id"]].append(line)
                        break
        if not rows:
            return None
        pairs = [(rows[k], lines) for k, lines in chosen.items()]
        return dict(row=pairs[0][0], quotes=pairs[0][1], support=pairs[1:], page=self.page,
                    display=display, title=self.title, indices=self.figures if show_figures else ())


def pages_for(engine, doc):
    """Only use text that has actually been indexed, with verified original page offsets."""
    text = engine.full_texts([doc["id"]]).get(doc["id"], "")
    rows = discovery.indexed(engine, doc["id"])
    cursor = 0
    for page, start, end, figures in formulas._pages(engine, doc, text):
        if page is None:
            continue
        while cursor < len(rows) and rows[cursor]["char_end"] <= start:
            cursor += 1
        chunks = []
        for i in range(cursor, len(rows)):
            row = rows[i]
            if row["char_start"] >= end:
                break
            chunks.append(row)
        if not chunks:
            continue
        lines = [s.strip() for s in text[start:end].splitlines() if s.strip() and not looks_like_injection(s)
                 and any(s.strip() in c["text"] for c in chunks)]
        if not lines:
            continue
        raw = "\n".join(lines)
        header = _HEADER.search(raw)
        if header:
            number, chapter = int(header[1]), header[2].strip().rstrip(".")
            after = raw[header.end():].strip().splitlines()
            title = after[0] if after else chapter
        else:
            number, chapter, title = None, "", lines[0].strip(" =#")
        yield Page(doc["id"], doc["filename"], page, number, chapter, title[:145], raw, chunks, figures)


def ranked(pages, wanted, *, whole=False):
    hits = []
    if whole and wanted:
        chapter = [p for p in pages if p.heading_terms == wanted]
        if chapter:
            return chapter
    for p in pages:
        if not wanted:
            continue
        title, group = p.title_terms, p.heading_terms
        if wanted <= title:
            score = 12 + len(wanted) / max(1, len(title))
        elif wanted <= title | group and (wanted - title) <= terms(" ".join(p.text.splitlines()[2:6])):
            score = 8
        elif wanted <= group and whole:
            score = 6
        elif wanted <= p.body_terms:
            score = 3 + len(wanted & title)
        else:
            continue
        hits.append((score, p))
    hits.sort(key=lambda x: (-x[0], x[1].page))
    if not hits:
        return []
    cutoff = 12 if hits[0][0] >= 12 else min(6, hits[0][0])
    return [p for score, p in hits if score >= cutoff]


def _section(p, with_example=False, details=False, compact=False):
    title = f"**{p.label()}**"
    if compact:
        return p.item(title, quotes=[_HEADER.search(p.text)[0], p.title] if p.number else [p.title])
    body = [title]
    explanation = study_math.explain(p)
    if explanation:
        body.append(explanation)
    before = _QUESTION.split(p.text, maxsplit=1)[0]
    defs = [line for line in _HEADER.sub("", before).splitlines() if line and line != p.title and
            not re.match(r"(?i)^(?:substitute the values|the formula can be|given in the question)", line)]
    if defs and not p.examples:
        defs = defs[:5]
    if not explanation and defs and len(" ".join(defs)) <= 410 and not any("?" in s for s in defs):
        body.append(clean(" ".join(defs)))
    if with_example:
        for question, solution in p.examples[:2 if details else 1]:
            body.append("**Example**  \n" + clean(question))
            body.append(_solution(solution, details))
    note = re.search(r"(?is)\bnote\s*:\s*(.{5,420})$", p.text)
    if note and not explanation:
        body.append(clean(note[1]))
    if len(body) == 1 and not p.number:
        body.append(clean(p.text[len(p.title):])[:480])
    return p.item("\n\n".join(body), show_figures=not compact and (details or with_example))


def _solution(solution, steps):
    answer = _source_solution(solution, steps)
    check = study_math.check_working(solution)
    return answer + ("\n\n" + check if check else "")


def _source_solution(solution, steps):
    lines = [s.strip() for s in solution.splitlines() if s.strip() and s.strip() != "="
             and not re.match(r"(?i)^(?:substitute the values|we get,?$)", s)]
    if not lines:
        return "The answer is not readable in the text layer."
    # A missing embedded factor sometimes leaves the text layer with "= x value".
    # Preserve the stated outcome without printing a broken multiplication.
    lines = [re.sub(r"=\s*[x×]\s*[^=]+=", "=", s) for s in lines]
    if steps:
        return "**Worked solution**\n\n" + "\n".join(f"- {clean(line)}" for line in lines[:16])
    return "**Answer**  \n" + clean(" ".join(lines[-3:]))[:500]


def _example(p, pair, index, show_answer, steps=False):
    question, solution = pair
    display = f"**{index}.** {clean(question)}"
    if show_answer:
        display += "\n\n" + _solution(solution, steps)
    return p.item(display, quotes=[question, solution] if show_answer else [question], show_figures=steps)


def _best_problem(pages, q):
    """A worked answer is eligible only if the question matches the request, including its numbers."""
    wanted = terms(q)
    numbers = set(re.findall(r"\d+(?:\.\d+)?", q.replace(",", "")))
    best, candidates = 0, []
    for p in pages:
        for pair in p.examples:
            prompt = clean(pair[0])
            if numbers - set(re.findall(r"\d+(?:\.\d+)?", prompt.replace(",", ""))):
                continue
            overlap = (wanted & terms(prompt)) - {x for x in wanted if x.isnumeric()}
            score = len(overlap) / max(1, len(wanted - {x for x in wanted if x.isnumeric()}))
            if not overlap or score < .72 or (len(overlap) < 2 and not _EXAMPLE.search(q)):
                continue
            if score > best:
                best, candidates = score, []
            if score == best:
                candidates.append((p, pair))
    return candidates if len(candidates) <= 4 else []


def _overview(pages):
    groups = {}
    for p in pages:
        if p.number and p.chapter:
            groups.setdefault(p.chapter, p)
    return list(groups.values())


def _comparison(q, pages):
    parts = re.sub(r"(?i)^.*?\b(?:between|compare|contrast|distinguish|comparing)\s+", "", q)
    parts = re.split(r"(?i)\s+(?:with\s+(?:worked\s+)?examples?|in (?:this|the) (?:book|pdf)|using examples?)\b|[?;]", parts)[0]
    parts = re.split(r"(?i)\s+(?:and|vs\.?|versus|with|to)\s+|,\s*", parts)
    if not 2 <= len(parts) <= 5:
        return []
    result, seen = [], set()
    for part in parts:
        keys = terms(part)
        hits = ranked(pages, keys)
        if not hits or not keys <= hits[0].title_terms | hits[0].heading_terms:
            return []
        if (hits[0].doc, hits[0].page) in seen:
            continue
        seen.add((hits[0].doc, hits[0].page))
        result.append(hits[0])
    return result


def _page_answer(engine, p, q, summary, steps):
    if p.number:
        return _section(p, with_example=not summary, details=steps or bool(formulas._QUERY.search(q)))
    if p.examples:
        return _example(p, p.examples[0], 1, True, steps)
    sentences = re.split(r"(?<=[.!?])\s+", clean(p.text))
    if not summary:
        keys = terms(_REFERENCE.sub("", q))
        if keys:
            sentences = sorted(sentences, key=lambda s: -len(terms(s) & keys))
            if not keys & terms(sentences[0]):
                return None
    return p.item(f"**Page {p.page}**  \n" + " ".join(sentences[:3])[:800])


def _resolve(query, history):
    if not history or len(history) < 2 or history[-1]["role"] != "assistant" or history[-2]["role"] != "user":
        return query
    previous = history[-2]["content"]
    if not previous or len(previous) > 600:
        return query
    q = query.lower().strip(" ?.!")
    # Previous user wording can disambiguate a topic, never supply a source or an answer.
    if re.fullmatch(r"(?:and |now )?(?:show |give |explain |solve )?(?:me )?(?:it |that |the )?(?:an? |some )?(?:worked )?(?:examples?|solutions?|formula[s]?|step by step|in detail|with examples?)", q):
        return previous + " " + query
    return query


def lookup(engine, query, docs, profile, broaden, history):
    t0 = time.perf_counter()
    if history and history[-1].get("ignore_study"):
        history = []
    q = _resolve(query, history)
    contrast = re.search(r"(?i)\b(direct|inverse)(?: proportion)?\s+(?:and|versus|vs)\s+(direct|inverse) proportion",q)
    if contrast and contrast[1].lower()!=contrast[2].lower() and re.search(r"(?i)compare|differ|between|contrast|versus|\bvs\b",q):
        q = f"Compare {contrast[1]} proportion and {contrast[2]} proportion with examples"
    ref = _REFERENCE.search(q)
    locate = bool(_LOCATE.search(q) and re.search(r"(?i)\bpages?\b|\bwhere\b", q))
    practice = bool(_PRACTICE.search(q) and not re.search(r"(?i)how many", q))
    compare = bool(_COMPARE.search(q))
    steps = bool(re.search(r"(?i)\bstep[- ]by[- ]step|in detail|worked|explain|break down|derive\b", q))
    overview = bool(re.search(r"(?i)\b(?:main|key|important|major)\s+(?:concepts|topics|ideas|techniques)\b", q))
    totals = bool(re.fullmatch(r"(?i)(?:how many|count|total number of)\s+(?:different |distinct )?(?:chapters|topics|shortcuts|tricks)(?:\s+(?:there|are|this|in|the|document|pdf|guide|book))*[?. ]*", q))
    count = bool(re.search(r"(?i)\b(?:most|fewest|least|highest|largest|maximum|minimum)\b.*\b(?:shortcuts|tricks)\b", q))
    if not any((ref, locate, practice, compare, steps, overview, count, totals, re.search(r"(?i)refill|draws?|replace|instead|repeat", q), _EXAMPLE.search(q), _METHODS.search(q),
                re.search(r"(?i)\b(?:how|why|which|calculate|find|what|interest|percent|ratio|probability|difference|related|relationship)\b|[%₹]", q))):
        return None
    scope = [d for d in engine._in_scope_documents(docs) if d["filename"].lower().endswith(".pdf")]
    if not scope:
        return None
    named = engine._docs_named_in(query, scope)
    if named:
        scope = [d for d in scope if d["id"] in named]
    pages = []
    for doc in scope:
        text = engine.full_texts([doc["id"]]).get(doc["id"], "")
        if ref or locate or _HEADER.search(text):
            for ix in engine.parents.scope({doc["id"]}):
                if ix.aligned:
                    pages.extend(ix.pages)
    if not pages:
        if ref and scope and ref[1].lower().startswith("p"):
            return discovery.unavailable(engine, profile, "page_reading",
                "I couldn't align the selected PDF with its indexed pages. Check the original file and the OCR results.")
        return None
    guide_ids = {p.doc for p in pages if p.number is not None}
    guide = [p for p in pages if p.doc in guide_ids and (p.number is not None or p.examples)]
    route = "study"
    def respond(items, intro="", **meta):
        items = [item for item in items if item]
        if not items:
            return discovery.unavailable(engine, profile, route, "No matching indexed page or complete example was found in the selected PDF.")
        if len({item["row"]["document_id"] for item in items}) > 1:
            for item in items:
                item["display"] = "**" + engine._escape_md(item["row"]["filename"]) + "**\n\n" + item["display"]
        return discovery.source_response(engine, profile, route, t0, items, "Matched PDF section or worked example",
            "Cited PDF passages. Any new calculations are labeled separately.", intro,
            resolved_query=q if q != query else None, **meta)

    if ref:
        is_page = ref[1].lower().startswith("p")
        numbers = requested(ref)
        if not numbers:
            return discovery.unavailable(engine, profile, route, "Use an ascending range of up to 100 pages or shortcuts.")
        if not is_page and not guide:
            return None
        if not is_page and len(numbers) == 1 and not (steps or _EXAMPLE.search(q) or formulas._QUERY.search(q)):
            return None
        route = "page_reading" if is_page else "worked_examples"
        found = [p for p in pages if (p.page if is_page else p.number) in numbers]
        subject = terms(_REFERENCE.sub("", q)) - set(content_terms("differ compare difference contain there written say"))
        if is_page and subject:
            found = [p for p in found if len(subject & p.body_terms) >= max(1, len(subject)*.6)]
        missing = sorted(set(numbers) - {p.page if is_page else p.number for p in found})
        summary = bool(re.search(r"(?i)\b(?:summari[sz]e|overview|summary|brief|list)\b", q))
        limit = 24 if broaden else 12
        intro = ""
        if len(found) > limit:
            intro += f"Showing the first {limit} of {len(found)} matching sections. Ask for the next page range to continue.\n\n"
        if missing:
            intro += "No indexed match for " + ", ".join(map(str, missing)) + ".\n\n"
        return respond([_page_answer(engine, p, q, summary, steps) for p in found[:limit]], intro)
    if locate:
        wanted = terms(q)
        relevant = ranked([p for p in pages if p.number or p.doc not in guide_ids or p.examples], wanted)
        if relevant:
            return respond([_section(p, compact=True) for p in relevant[:10]])
        if re.search(r"(?i)\bpages?\b", q):
            return respond([])
    if not guide:
        return None
    if totals:
        groups = _overview(guide)
        total = sum(p.number is not None for p in guide)
        intro = (f"I found **{total} numbered shortcuts** under **{len(groups)} distinct topic headings**. "
                 "This counts exact heading spellings, so a typo can split a topic.\n\n")
        return respond([p.item(f"- {p.chapter}", quotes=[_HEADER.search(p.text)[0]]) for p in groups], intro)
    if count:
        headings = Counter((p.doc, p.chapter) for p in guide if p.number)
        target = min if re.search(r"(?i)fewest|least|minimum", q) else max
        n = target(headings.values())
        leaders = [k for k in headings if headings[k] == n]
        items = []
        for key in leaders[:8]:
            members = [p for p in guide if (p.doc, p.chapter) == key]
            first = members[0]
            items.append(first.item("**" + first.chapter + "** · " + str(n) + " numbered shortcuts (" +
                                    ", ".join("#" + str(p.number) for p in members) + ")",
                                    quotes=[_HEADER.search(first.text)[0]]))
        return respond(items, "Counting exact chapter headings in the selected PDFs, including ties.\n\n",
                       grouped_counts=[{"chapter": k[1], "count": v} for k, v in headings.items()])
    if overview and _EXAMPLE.search(q):
        groups = _overview(guide)
        limit = 12 if broaden else 6
        selected = [groups[round(i*(len(groups)-1)/max(1,min(len(groups),limit)-1))] for i in range(min(len(groups),limit))]
        return respond([_section(p, with_example=True) for p in selected], "Representative topics and examples from across the guide.\n\n")
    if practice:
        request = re.search(r"\b(\d{1,3})\b", q)
        n = min(20, max(1, int(request[1]))) if request else 5
        mcq = bool(re.search(r"(?i)\b(?:mcqs?|multiple[- ]choice)\b", q))
        keys = terms(re.sub(r"(?i)\b(?:\d+|create|make|generate|multiple[- ]choice|mcqs?|correct|without|hide|hard|easy|difficult|advanced|only|please|based)\b", "", q))
        eligible = ranked(guide, keys, whole=True) if keys else guide
        questions = [(p, pair) for p in eligible for pair in p.examples if pair[1] and not pair[1].endswith("=")]
        show = bool(re.search(r"(?i)\b(?:solutions?|answers?|solved|worked)\b", q)) and not re.search(r"(?i)\b(?:no|without|hide)\b", q)
        if not questions:
            return respond([])
        intro = f"Found {len(questions)} matching exercises. " if len(questions) < n else ""
        if request and int(request[1]) > 20:
            intro += "Showing up to 20 at once. "
        if mcq:
            items, used_titles = [], set()
            rng = random.Random(q)
            for p, pair in sorted(questions, key=lambda x: (x[0].doc, x[0].page)):
                options = sorted({x.title for x in guide if x.doc == p.doc and x.chapter == p.chapter and x.title != p.title})
                if len(options) < 3:
                    options = sorted({x.title for x in guide if x.doc == p.doc and x.title != p.title})
                if not p.number or len(options) < 3 or p.title in used_titles:
                    continue
                used_titles.add(p.title)
                choices = rng.sample(options, 3) + [p.title]
                rng.shuffle(choices)
                display = f"**{len(items)+1}.** {clean(pair[0])}\n\n" + "  \n".join(
                    f"{letter}. {clean(name)}" for letter, name in zip("ABCD", choices))
                if show:
                    display += "\n\n**Answer** · " + "ABCD"[choices.index(p.title)] + ". " + clean(p.title)
                items.append(p.item(display, quotes=[p.title, pair[0]]))
                if len(items) == n:
                    break
            if len(items) < n:
                intro += f"Only {len(items)} distinct question titles were available. "
            return respond(items, intro + "Generated quiz · Which shortcut title does the book use for each exercise?\n\n")
        return respond([_example(p, pair, i, show, steps) for i, (p, pair) in enumerate(questions[:n], 1)], intro + "\n\n" if intro else "")
    if compare or re.search(r"(?i)\b(?:simple|compound) (?:interest )?and (?:simple|compound) interest", q):
        paired = study_math.compare_interest(q, guide)
        if paired:
            route = "study_comparison"
            return respond(*paired)
    if not compare:
        solved = study_math.replacement(q, guide, history) or study_math.calculate(q, guide, history)
        if solved:
            route = "study_calculation"
            return respond([solved[0]], **solved[1])
    if (re.search(r"(?i)\b(?:simple|compound) interest\b", q) and re.search(r"\d", q)
            and not _EXAMPLE.search(q) and not re.search(r"(?i)\b(?:book|example|pdf|passage)\b", q)):
        return discovery.unavailable(engine, profile, "study_calculation",
            "I need one principal, annual rate and term in years. This calculator supports simple interest or annual compounding. "
            "For example, ask for simple interest on Rs 5000 at 6% for 2 years.")
    relation = re.search(r"(?i)\b(?:relationship|related|connect|links?|linked|relate)\b", q)
    if relation:
        stripped = re.sub(r"(?i)\b(?:relationship|related|connect|links?|linked|relate|are|how|between)\b", " ", q)
        sides = _comparison(stripped, guide)
        if len(sides) >= 2:
            route = "study_comparison"
            labels = " ".join(p.title.lower() for p in sides)
            intro = ""
            if "discount" in labels and "profit" in labels and "percentage" in labels:
                intro = ("Both rates describe a change as a percentage. Profit and loss use cost price as the base. "
                         "Discount uses marked price.\\n\\n")
            return respond([_section(p, with_example=True) for p in sides], intro)
    if compare:
        sides = _comparison(q, guide)
        if sides:
            route = "study_comparison"
            return respond([_section(p, with_example=True, details=True) for p in sides])
    if re.search(r"(?i)\bwhy\b", q):
        wanted = terms(q)
        hits = [p for p in guide if len(wanted) >= 2 and len(wanted & p.body_terms)/len(wanted) >= .7
                and study_math.explain(p)]
        if len(hits) == 1:
            return respond([_section(hits[0], with_example=True, details=True)])
    if (not formulas._QUERY.search(q) and not _METHODS.search(q) and not re.search(r"\d", q)
            and re.search(r"(?i)^(?:what (?:is|are)|define|explain|describe|teach|discuss|tell me about)\b", q)):
        keys = terms(re.sub(r"(?i)^(?:define|tell me about)\s+", "", q))
        candidates = ranked(guide, keys, whole=True)
        focused = [p for p in candidates if keys <= p.title_terms | p.heading_terms]
        if focused:
            return respond([_section(p, with_example=True, details=steps) for p in focused[:3]])
    if not formulas._QUERY.search(q) and not _METHODS.search(q):
        matches = _best_problem(guide, q)
        if matches and (len(matches) == 1 or _EXAMPLE.search(q)):
            route = "worked_examples"
            intro = "More than one exercise matches the description.\n\n" if len(matches) > 1 else ""
            return respond([_example(*pair, i, True, True) for i, pair in enumerate(matches, 1)], intro)
    if _METHODS.search(q) or steps or _EXAMPLE.search(q) or re.search(r"(?i)\b(?:how|describe|teach|discuss|summari[sz]e)\b", q):
        keys = terms(q)
        selected = ranked(guide, keys, whole=True)
        selected = [p for p in selected if keys <= p.title_terms | p.heading_terms]
        if selected:
            if _METHODS.search(q) and not re.search(r"(?i)\bexamples?\b", q):
                return respond([_section(p, compact=True) for p in selected[:15]])
            return respond([_section(p, with_example=True, details=True) for p in selected[:3]])
    return None


def multipart(engine, query, docs, profile, broaden):
    """Route explicit, independent PDF questions individually, then remap all references."""
    from .question_types import classify_question
    from .shortcuts import lookup as shortcuts

    parts = re.split(r"(?i)(?<=[?;])\s+(?:and\s+)?(?=(?:what|how|where|why|which|when|who|"
                     r"give|explain|solve|show|compare|find|calculate|summari[sz]e)\b)", query)
    if len(parts) == 2 and re.fullmatch(r"(?i)(?:give|show|explain) (?:me )?(?:both |the )?(?:formulas?|examples?|solutions?)(?: and examples?)?[.? ]*", parts[1]):
        return None
    if len(parts) < 2 or not any(d["filename"].lower().endswith(".pdf") for d in engine._in_scope_documents(docs)):
        return None
    start = time.perf_counter()
    results = []
    for part in parts[:6]:
        sp = classify_question(part)
        r = (lookup(engine, part, docs, sp, broaden, None) or
             formulas.lookup(engine, part, docs, sp, broaden) or
             shortcuts(engine, part, docs, sp))
        results.append((part, r))
    if all(r is None for _, r in results):
        return None
    details = engine._base_details(profile, None, "multipart")
    sections, citations, evidence, context, missing, figures = [], [], [], [], [], []
    for part, result in results:
        if result is None:
            result = engine._answer(part, "documents", list(docs) if docs else None, broaden, None, False, None)
        sub = result["details"]
        details["steps"].append(dict(stage=sub["route"], reason=part, sufficient=not result["abstained"],
                                     chunks=sub.get("chunks_retrieved", 0)))
        details["cost_units"] += sub.get("cost_units", 0)
        details["rounds"] += sub.get("rounds", 0)
        if result["abstained"]:
            missing.append("No supported answer for “" + engine._escape_md(part) + "”")
            continue
        offset = len(citations)
        answer = re.sub(r"\[\[(\d+)\]\]", lambda m: f"[[{offset + int(m[1])}]]", result["answer"])
        sections.append("**" + engine._escape_md(part) + "**\n\n" + answer)
        citations.extend(dict(c, n=c["n"] + offset) for c in result["citations"])
        figures.extend(dict(f, citation=f["citation"] + offset) for f in sub.get("formula_figures", []))
        evidence.extend(result["segments"])
        context.append(result.get("context_text", ""))
        missing.extend(result.get("missing_information", []))
    if len(parts) > 6:
        missing.append("Only the first six parts were checked.")
    details.update(chunks_retrieved=len({c["chunk_id"] for c in citations}),
                   retrieval_ms=round((time.perf_counter() - start)*1000, 1),
                   verification={"method": "Checked each question against its own sources", "grounding": None})
    if not sections or (missing and not engine.settings.partial_answers):
        details.update(route="abstain", route_attempted="multipart")
        return engine._respond("I couldn't support every requested part." + engine._missing_block(missing),
                               [], [], details, missing, abstained=True)
    if figures:
        details["formula_figures"] = figures
    return engine._respond("\n\n".join(sections) + engine._missing_block(missing), citations, evidence,
                           details, missing, context_text="\n".join(context))


def verified_retry(engine, query, docs, profile, result):
    """Optional second pass for open-ended PDF questions when a local generator is configured."""
    from .decompose import decompose
    from .generation import local_llm_available, local_synthesize, GenerationError
    from .verify import verify_answer

    if (not result.get("abstained") or not engine.settings.local_llm_model or _REFERENCE.search(query)
            or profile.type not in {"conceptual", "analytical", "descriptive", "comparative"}):
        return result
    scope = {d["id"] for d in engine._in_scope_documents(docs) if d["filename"].lower().endswith(".pdf")}
    if not scope:
        return result
    start = time.perf_counter()
    decomp = decompose(query, profile)
    probes = decomp.subqueries or [p.strip() for p in re.split(r"(?i)\b(?:and|versus|compared with)\b|[,;?]", query)
                                   if len(terms(p)) >= 2]
    hits = engine.retriever.hybrid(query, 10, scope, subqueries=probes[:4])
    passages, rows = [], []
    budget = min(12000, max(2000, engine.settings.local_llm_num_ctx * 3 - 2500))
    for hit in hits:
        if hit.chunk["document_id"] not in scope:
            continue
        text = engine._clean_passage(hit.chunk["text"])
        if not text or len(text) > budget or not (terms(query) & terms(text)):
            continue
        rows.append(hit.chunk)
        passages.append(text)
        budget -= len(text)
    if (not passages or not terms(query) <= terms(" ".join(passages))
            or not local_llm_available(engine.settings)):
        return result
    try:
        gen = local_synthesize(query, passages, engine.settings, qtype=profile.type)
    except (GenerationError, ValueError, TypeError, AttributeError):
        return result
    verification = verify_answer(gen["text"], passages, max(.7, engine.settings.min_grounding))
    if (not verification.ok or verification.removed or verification.added_citations or
            verification.invalid_citations_removed or not verification.text.strip()):
        return result
    used = list(dict.fromkeys(int(n) for n in re.findall(r"\[\[(\d+)\]\]", verification.text)))
    if not used or not all(1 <= i <= len(rows) for i in used):
        return result
    if not terms(query) <= terms(" ".join(passages[i-1] for i in used)):
        return result
    if not terms(query) & terms(verification.text):
        return result
    evidence = engine._evidence_from_chunks([rows[i-1] for i in used], "hybrid", "Verified PDF synthesis")
    segments = [{"text": rows[i-1]["text"], "chunk_ids": [rows[i-1]["id"]], "passage": i-1} for i in used]
    citations, idx = engine._citations(segments, engine._shim(evidence))
    answer = re.sub(r"\[\[(\d+)\]\]", lambda m: engine._mark([rows[int(m[1])-1]["id"]],idx), verification.text)
    details = result["details"]
    details.update(route="pdf_retry+local_llm", answer_type="local_llm_synthesis",
                   verification=verification.public(), chunks_retrieved=len(rows), generation_ms=gen["latency_ms"])
    details.pop("sufficiency", None)
    details.pop("route_attempted", None)
    details["rounds"] += 1
    details["cost_units"] += 22
    details["retrieval_ms"] += round(max(0,1000*(time.perf_counter()-start) - gen["latency_ms"]),1)
    return engine._respond(answer, citations, segments, details, [], context_text="\n".join(passages))


def previous_ratio(engine, source, profile, history):
    """Recompute using the prior validated inputs, never numbers from an answer."""
    start = time.perf_counter()
    previous = history[-1]["study_state"]
    sources = engine.parents.scope({source})
    if len(sources) != 1:
        return None
    if previous.get("kind")=="passages":
        # Only reuse one live worked example with a single stated ratio.
        if len(history)<2 or history[-2].get("role")!="user":
            return None
        _,number,key=previous["refs"][0]
        idx=sources[0]
        pages=[idx.pages[i] for i in idx.by_chunk.get(key,()) if idx.pages[i].page==number]
        if len(pages)!=1:
            return None
        page=pages[0]
        if len(page.examples)>1 or not (terms(history[-2]["content"]) & page.body_terms):
            return None
        ratios=[line for line in page.text.splitlines()
                if re.search(r"(?i)\bratio\b[^?]*?\d+\s*:\s*\d+",line) and "?" not in line]
        if len(ratios)!=1 or len(re.findall(r"\d+\s*:\s*\d+",page.text))!=1:
            return None
        quote=ratios[0]
        item=page.item(engine._escape_md(quote),quotes=[quote])
        if item:
            return discovery.source_response(engine,profile,"reference_notes",start,[item],
                "One explicit ratio in the previously cited example","Exact line from the previous source.")
        return None
    q = f"Repeat the process {previous['draws']} times and give the ratio."
    result = study_math.replacement(q, sources[0].pages, history)
    if not result or not result[0]:
        return None
    return discovery.source_response(
        engine, profile, "study_calculation", start, [result[0]], "Reused the previous draw parameters",
        "Calculated from the prior inputs and the cited rule.", resolved_query=q, **result[1])


def focused_math(engine, query, docs, profile):
    """Bind the target quantity to the specific equation or definition on its page."""
    if len(query)>500 or looks_like_injection(query):
        return None
    rule = study_math.requested_rule(query)
    if not rule:
        return None
    start=time.perf_counter()
    items=[]
    ref=_REFERENCE.search(query)
    for d in engine._in_scope_documents(docs):
        if not d["filename"].lower().endswith(".pdf"):
            continue
        for idx in engine.parents.scope({d["id"]}):
            if not idx.aligned:
                continue
            for page in idx.pages:
                if ref and (page.page if ref[1][0].lower()=="p" else page.number) not in requested(ref):
                    continue
                value=study_math.rule_from_evidence(page,rule)
                if value:
                    intro,explanation=value
                    entry=page.item(intro+explanation+"\n\n**Source** · "+engine._escape_md(page.label()),
                                    show_figures=True)
                    if entry:
                        items.append(entry)
    if not items:
        return None
    if len(items)>1:
        for item in items:
            item["display"]="**"+engine._escape_md(item['row']['filename'])+"**\n\n"+item["display"]
    return discovery.source_response(
        engine, profile, "formula_lookup" if rule[1]=="equation" else "claim_check",
        start,items[:4],"Matched the requested quantity to a definition and its worked equation",
        "Rule interpreted from indexed definitions and the cited example.")
