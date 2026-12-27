"""Numbers in evidence: extraction, table-row parsing and a conservative calculator.

Principle: never invent a number. The calculator only runs when
  * the question names two (or more) things to combine/compare ("between Q1 and Q2", "Helios and Coral Watch"),
  * each of them maps to exactly one quantity in the retrieved evidence, found right next to the question's
    key noun ("budget", "revenue"), and
  * all quantities share one unit.
Otherwise it returns a reason ("could not find a figure for Q2") which is shown to the user instead of a guess.
Every operand is returned with the sentence and chunk it came from so the calculation can be cited.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_MAG = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "millions": 1e6, "b": 1e9, "bn": 1e9,
        "billion": 1e9, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "crore": 1e7, "crores": 1e7, "trillion": 1e12}
_CUR = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR", "usd": "USD", "eur": "EUR", "gbp": "GBP", "inr": "INR",
        "dollar": "USD", "dollars": "USD", "euro": "EUR", "euros": "EUR", "pound": "GBP", "pounds": "GBP",
        "rupee": "INR", "rupees": "INR", "rs": "INR"}
_WORDNUM = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
_WORDNUM.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
                 "hundred": 100})

_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_UNIT = (r"%|per ?cent|percent|percentage points?|[kKMG]?Hz|km|kg|mg|g|cm|mm|ms|s|min|minutes?|hours?|days?|weeks?|"
         r"months?|years?|metres?|meters?|m|kilomet\w+|litres?|liters?|tonnes?|tons?|GB|MB|TB|KB|mph|km/h|°C|°F|"
         r"buoys?|people|staff|employees|participants|students|items|units|sites|hectares?|ha")
_QTY = re.compile(
    rf"(?P<cur1>[$€£₹]|\b(?:USD|EUR|GBP|INR|Rs\.?)\s?)?(?P<num>{_NUM})"
    rf"(?:\s?(?P<mag>thousand|millions?|billion|trillion|lakhs?|lacs?|crores?|bn|mn)\b|(?P<mag2>(?<=\d)[kKmMbB])(?![A-Za-z]))?"
    rf"(?:\s?(?P<unit>%|(?:{_UNIT})\b))?(?:\s?(?P<cur2>euros?|dollars?|pounds?|rupees?|USD|EUR|GBP|INR)\b)?", re.I)
_WORD_QTY = re.compile(r"\b(" + "|".join(sorted(_WORDNUM, key=len, reverse=True)) + r")\b(?:\s+(percent|per cent|%))?", re.I)
_YEARISH = re.compile(r"^(1[5-9]\d\d|20\d\d)$")


@dataclass
class Quantity:
    value: float          # scaled to base units ("4.5 million" -> 4500000)
    unit: str             # "", "%", "EUR", "kHz", ...
    raw: str
    start: int
    end: int
    is_year: bool = False


def _unit_norm(unit: str | None, cur: str | None) -> str:
    if cur:
        return _CUR.get(cur.lower().strip(". "), cur.upper())
    if not unit:
        return ""
    u = unit.lower().replace(" ", "")
    if u in ("percent", "percentage", "percentpoints", "percentagepoint", "percentagepoints", "percent"):
        return "%"
    if u.startswith("per") and u.endswith("cent"):
        return "%"
    return unit.rstrip("s") if unit.lower() not in ("hz", "khz", "mhz", "ghz", "ms", "s", "kg", "mg", "gb", "mb", "tb") \
        and len(unit) > 3 else unit


def extract_quantities(text: str) -> list[Quantity]:
    out: list[Quantity] = []
    taken: list[tuple[int, int]] = []
    row = re.match(r"\s*Row \d+:", text)
    skip_to = row.end() if row else 0
    for m in _QTY.finditer(text):
        if m.start() < skip_to:
            continue
        num = m.group("num")
        try:
            val = float(num.replace(",", ""))
        except ValueError:
            continue
        mag = (m.group("mag") or m.group("mag2") or "").lower()
        if mag and mag in _MAG:
            val *= _MAG[mag]
        unit = _unit_norm(m.group("unit"), m.group("cur1") or m.group("cur2"))
        # identifiers such as "AF-1870" / "ISO-27001" are not quantities
        pre = text[max(0, m.start() - 1):m.start()]
        if pre == "-" or (pre.isalpha() and m.start() > 0 and not m.group("cur1")):
            continue
        is_year = bool(_YEARISH.match(num)) and not unit and not mag and "," not in num
        out.append(Quantity(val, unit, m.group(0).strip(), m.start(), m.end(), is_year))
        taken.append((m.start(), m.end()))
    for m in _WORD_QTY.finditer(text):
        if m.start() < skip_to or any(s <= m.start() < e for s, e in taken):
            continue
        w = m.group(1).lower()
        unit = "%" if m.group(2) else ""
        out.append(Quantity(float(_WORDNUM[w]), unit, m.group(0), m.start(), m.end()))
    return sorted(out, key=lambda q: q.start)


def number_variants(text: str) -> set[str]:
    """All numbers in `text` as canonical strings, including magnitude-expanded forms ("4.5 million" ->
    "4.5" and "4500000"). Used to check that numbers in a generated sentence appear in the evidence."""
    out: set[str] = set()
    for q in extract_quantities(text):
        out.add(canon(q.value))
    for m in re.finditer(_NUM, text):
        try:
            out.add(canon(float(m.group(0).replace(",", ""))))
        except ValueError:
            pass
    for w in re.findall(r"\b[a-z]+\b", text.lower()):
        if w in _WORDNUM:
            out.add(canon(float(_WORDNUM[w])))
    return out


def canon(v: float) -> str:
    return str(int(v)) if v.is_integer() else repr(v)


# -------------------------------------------------------------------------------- table rows
_ROW = re.compile(r"^Row (\d+): (.*?)\.?$", re.S)


def parse_row(sentence: str) -> tuple[int, dict[str, str]] | None:
    """'Row 3: Project: Helios; Budget: 4500000.' -> (3, {'Project': 'Helios', 'Budget': '4500000'})."""
    m = _ROW.match(sentence.strip())
    if not m:
        return None
    fields: dict[str, str] = {}
    for part in re.split(r";\s+", m.group(2)):
        k, sep, v = part.partition(": ")
        if sep and 0 < len(k) <= 60:
            fields[k.strip()] = v.strip()
        else:
            fields[f"col{len(fields) + 1}"] = part.strip()
    return int(m.group(1)), fields


# -------------------------------------------------------------------------------- formatting
def fmt(v: float, unit: str = "") -> str:
    if unit == "%":
        s = f"{v:,.2f}".rstrip("0").rstrip(".")
        return f"{s}%"
    if abs(v) >= 1000 and abs(v - round(v)) < 1e-9:
        s = f"{int(round(v)):,}"
    else:
        s = f"{v:,.4f}".rstrip("0").rstrip(".")
    if unit in ("EUR", "USD", "GBP", "INR"):
        return f"{s} {unit}"
    return f"{s} {unit}".strip()


# -------------------------------------------------------------------------------- slots
_SLOT_PATTERNS = [
    re.compile(r"\bbetween\s+(.+?)\s+(?:and|to|vs\.?|versus)\s+(.+?)(?:\s+(?:in|for|of|on|regarding)\b|\?|$|\.)", re.I),
    re.compile(r"\bfrom\s+(.+?)\s+to\s+(.+?)(?:\s+(?:in|for|of|on)\b|\?|$|\.)", re.I),
    re.compile(r"\b(?:of|for)\s+(?:both\s+|the\s+)?(.+?)\s+and\s+(.+?)(?:\s+(?:in|for|combined|together)\b|\?|$|\.)", re.I),
    re.compile(r"\bcompared\s+(?:to|with)\s+(.+?)(?:\?|$)", re.I),
    re.compile(r"^(?:.*?\b)?(.+?)\s+(?:vs\.?|versus)\s+(.+?)(?:\?|$)", re.I),
]
_FILLER = re.compile(r"^(?:the|a|an|both|of|in|for)\s+|\s+(?:project|projects|budget|budgets|revenue|cost|total|figures?)$", re.I)


def find_slots(query: str, sides: list[str] | None = None) -> list[str]:
    if sides and len(sides) >= 2:
        return sides[:4]
    for pat in _SLOT_PATTERNS:
        m = pat.search(query)
        if m:
            slots = [re.sub(r"^(?:the|a|an)\s+", "", g.strip(" ?.,;"), flags=re.I) for g in m.groups() if g]
            slots = [s for s in slots if s and len(s) <= 40]
            if len(slots) >= 2:
                return slots
    return []


def _key_terms(query: str, slots: list[str]) -> list[str]:
    from .text_utils import STOPWORDS, QUESTION_WORDS
    slot_tokens = {t for s in slots for t in re.findall(r"[a-z0-9]+", s.lower())}
    skip = STOPWORDS | QUESTION_WORDS | slot_tokens | {"difference", "total", "sum", "average", "mean", "percentage",
                                                       "percent", "ratio", "much", "many", "more", "less", "between",
                                                       "change", "increase", "decrease", "both", "combined", "calculate"}
    return [t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in skip and len(t) > 2]


@dataclass
class Operand:
    slot: str
    quantity: Quantity
    sentence: str
    chunk_ids: list[str]


@dataclass
class Calculation:
    op: str
    operands: list[Operand] = field(default_factory=list)
    value: float | None = None
    unit: str = ""
    expression: str = ""
    reason: str = ""          # why nothing was computed

    @property
    def ok(self) -> bool:
        return self.value is not None


def _best_quantity(slot: str, key_terms: list[str], sentences: list[dict], allow_year: bool):
    slot_l = slot.lower()
    best = None
    for s in sentences:
        low = s["text"].lower()
        if not re.search(r"(?<!\w)" + re.escape(slot_l) + r"(?!\w)", low):
            continue
        qs = [q for q in extract_quantities(s["text"]) if allow_year or not q.is_year]
        if parse_row(s["text"]) and key_terms:
            # Only consider quantities in the requested column. A closer number
            # from a different field is never an acceptable operand.
            from .text_utils import content_terms
            keys = set(content_terms(" ".join(key_terms)))
            qs = [q for q in qs if keys & set(content_terms(low[low.rfind(";", 0, q.start)+1:q.start]))]
        for q in qs:
            if slot_l in low[q.start:q.end]:
                continue
            dist = 10 ** 6
            for kt in key_terms:
                for km in re.finditer(re.escape(kt), low):
                    dist = min(dist, abs(q.start - km.end()) if km.end() <= q.start else abs(km.start() - q.end))
            if key_terms and dist > 70:
                continue
            cand = (dist, s, q)
            if best is None or cand[0] < best[0]:
                best = cand
    return best


def calculate(op: str, query: str, sentences: list[dict], sides: list[str] | None = None) -> Calculation:
    """sentences: [{'text': str, 'chunk_ids': [...]}] taken from the retrieved evidence."""
    calc = Calculation(op=op)
    if op in ("average",) and not find_slots(query, sides):
        calc.reason = "the question does not name which items to average"
        return calc
    slots = find_slots(query, sides)
    if len(slots) < 2 and op not in ("percent_of",):
        calc.reason = "the question does not clearly name the two items to calculate with"
        return calc
    if op == "percent_of" and len(slots) < 2:
        calc.reason = "the question does not clearly name the part and the whole"
        return calc
    keys = _key_terms(query, slots)
    allow_year = bool(re.search(r"\b(year|years|age)\b", query.lower()))
    for sl in slots:
        found = _best_quantity(sl, keys, sentences, allow_year)
        if not found:
            calc.reason = f"no figure for '{sl}' was found next to {', '.join(keys[:2]) or 'the requested measure'} in the retrieved evidence"
            return calc
        _, sent, q = found
        calc.operands.append(Operand(sl, q, sent["text"], list(sent["chunk_ids"])))
    units = {o.quantity.unit for o in calc.operands}
    if len(units) > 1:
        calc.reason = "the figures use different units (" + ", ".join(sorted(u or "no unit" for u in units)) + ")"
        calc.operands = []
        return calc
    unit = units.pop()
    v = [o.quantity.value for o in calc.operands]
    names = [o.slot for o in calc.operands]
    a, b = v[0], v[1]
    if op == "difference":
        calc.value, calc.unit = a - b, unit
        calc.expression = f"{names[0]} {fmt(a, unit)} − {names[1]} {fmt(b, unit)} = {fmt(a - b, unit)}"
    elif op == "sum":
        calc.value, calc.unit = sum(v), unit
        calc.expression = " + ".join(fmt(x, unit) for x in v) + f" = {fmt(sum(v), unit)}"
    elif op == "average":
        calc.value, calc.unit = sum(v) / len(v), unit
        calc.expression = f"({' + '.join(fmt(x, unit) for x in v)}) / {len(v)} = {fmt(calc.value, unit)}"
    elif op == "ratio":
        if b == 0:
            calc.reason, calc.operands = "division by zero", []
            return calc
        calc.value, calc.unit = a / b, ""
        calc.expression = f"{fmt(a, unit)} / {fmt(b, unit)} = {a / b:.3g}"
    elif op == "percent_of":
        if b == 0:
            calc.reason, calc.operands = "division by zero", []
            return calc
        calc.value, calc.unit = a / b * 100, "%"
        calc.expression = f"{fmt(a, unit)} / {fmt(b, unit)} × 100 = {fmt(a / b * 100, '%')}"
    elif op == "percent_change":
        if a == 0:
            calc.reason, calc.operands = "the starting value is zero", []
            return calc
        calc.value, calc.unit = (b - a) / abs(a) * 100, "%"
        calc.expression = f"({fmt(b, unit)} − {fmt(a, unit)}) / {fmt(a, unit)} × 100 = {fmt(calc.value, '%')}"
    else:
        calc.reason = f"unsupported calculation '{op}'"
        calc.operands = []
    return calc


def explicit_change(query: str, segments: list[dict]) -> str | None:
    """Absolute drop/increase only when one source sentence gives a unique,
    ordered 'from ... to ...' pair with the same explicit unit."""
    if not re.search(r"\b(?:by )?how much\b", query, re.I) or re.search(r"percent|%|ratio", query, re.I):
        return None
    down = bool(re.search(r"\b(drop|fall|decrease|reduce|decline|cut)\b", query, re.I))
    up = bool(re.search(r"\b(rise|grow|increase|raise)\b", query, re.I))
    if down == up:
        return None
    candidates = []
    for sg in segments:
        text = sg["text"]
        qs = extract_quantities(text)
        if len(qs) != 2 or not qs[0].unit or qs[0].unit != qs[1].unit:
            continue
        a, b = qs
        if not re.search(r"\bfrom\s+(?:(?:about|roughly|approximately)\s+)?$", text[:a.start], re.I):
            continue
        if not re.fullmatch(r"\s+to\s+(?:(?:about|roughly|approximately)\s+)?", text[a.end:b.start], re.I):
            continue
        hi, lo = (a, b) if down else (b, a)
        if hi.value <= lo.value:
            continue
        eq = "≈" if re.search(r"\b(about|roughly|approximately)\b", text, re.I) else "="
        candidates.append(f"{fmt(hi.value, hi.unit)} − {fmt(lo.value, lo.unit)} {eq} {fmt(hi.value-lo.value, hi.unit)}")
    return candidates[0] if len(candidates) == 1 else None
