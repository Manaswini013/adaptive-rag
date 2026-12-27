"""Bounded arithmetic for explicit inputs, conditional on a matching PDF method.

The source provides the method. User-provided numbers are never treated as facts
from the PDF. Reject gaps, mismatched units and unsupported conventions.
"""
from __future__ import annotations

import re
from decimal import Decimal, localcontext
from fractions import Fraction
from math import comb

_NUM = r"\d{1,12}(?:\.\d{1,6})?"
_MONEY = r"(?:₹|rs\.?|inr|rupees|[$])\s*"
_RATE = r"\s*(?:%|percent\b|per cent\b)"


def fmt(n):
    return format(n, ",.6f").rstrip("0").rstrip(".") if isinstance(n, Decimal) else str(n)


def _method(pages, title, support):
    for p in pages:
        if re.search(title, p.title, re.I) and re.search(support, p.text, re.I | re.S):
            return p
    return None


def _value(pattern, text):
    matches = re.findall(pattern, text, re.I)
    return Decimal(matches[0]) if len(matches) == 1 else None


def _result(p, summary, workings, note="", state=None):
    display = "**Calculated from your inputs**  \n" + summary + "\n\n" + workings
    if note:
        display += "\n\n" + note
    display += "\n\n**Method** · " + p.label()
    meta = {"calculation": {"ok": True, "operation": "apply PDF method", "expression": workings},
            "study_state": state}
    return p.item(display, show_figures=True), meta


def _interest(q, pages, history):
    follow = re.fullmatch(r"(?:and |now |then )?(?:(?:what |how )?(?:if|about) |change |use |make )?"
                          r"(?:the )?(?:rate |interest rate |principal |period |it )?(?:is |were |was |to |goes to |becomes )?"
                          r"(?:at |for |on )?(?:" + _MONEY + r")?" + _NUM +
                          r"\s*(?:%|percent|years?|yrs?|rupees)?(?: instead)?[ ?.]*", q)
    switch = re.search(r"(?i)\b(?:compound (?:it|instead)|interest earn interest|(?:simple|compound) interest instead|(?:use|switch to|try) (?:simple|compound) interest)\b",q) and not re.search(r"\d",q)
    prev = history[-1].get("study_state") if (follow or switch) and history and not history[-1].get("ignore_study") and history[-1]["role"] == "assistant" else None
    if prev and prev.get("kind") not in {"simple","compound"}:
        prev = None
    if not prev and not re.search(r"\b(?:simple|compound) interest\b|\b[sc]\.?i\b", q):
        return None
    if re.search(r"monthly|quarterly|half.year|semi.annual|months?|days?|continuous|every|difference|both|versus|\bvs\b", q):
        return None
    kind = prev["kind"] if prev else ("compound" if re.search(r"\bcompound|\bc\.?i\b", q) else "simple")
    if prev and switch:
        kind = "simple" if "simple interest" in q else "compound"
    if kind == "compound":
        p = _method(pages, r"compound interest", r"(?:amount.*?year.*?interest|compound.*?interest.*?term|\(1\s*\+)")
    else:
        p = _method(pages, r"simple interest", r"(?:s\.?i|interest)\s*=.*?/\s*100")
    if not p or (prev and p.doc != prev["doc"]):
        return None
    rate = _value("(" + _NUM + ")" + _RATE, q)
    years = _value("(" + _NUM + r")\s*(?:years?|yrs?)\b", q)
    principal = _value(_MONEY + "(" + _NUM + ")", q)
    if principal is None:
        principal = _value(r"(?:principal(?:\s+(?:of|is|=))?|invested|on|of)\s*(" + _NUM + r")(?![\d.]|\s*(?:%|percent|years?|yrs?))", q)
    if prev:
        if not switch and principal is None and rate is None and years is None:
            return None
        principal = principal if principal is not None else Decimal(prev["principal"])
        rate = rate if rate is not None else Decimal(prev["rate"])
        years = years if years is not None else Decimal(prev["years"])
    if None in (principal, years, rate) or principal <= 0 or years > 100 or rate > 1000:
        return None
    if not prev and (len(re.findall(_NUM, q)) != 3 or re.search(r"\b(?:how many|find the (?:rate|principal))\b", q)):
        return None
    if kind == "compound":
        if years != int(years):
            return None
        amount = principal * (1 + rate / 100) ** int(years)
        interest = amount - principal
        expression = f"Amount = {fmt(principal)} × (1 + {fmt(rate)} / 100)^{fmt(years)} = {fmt(amount)}"
        expression += f". Interest = {fmt(amount)} − {fmt(principal)} = {fmt(interest)}."
    else:
        interest = principal * rate * years / 100
        amount = principal + interest
        expression = f"Interest = {fmt(principal)} × {fmt(rate)} × {fmt(years)} / 100 = {fmt(interest)}."
    state = dict(kind=kind, doc=p.doc, principal=str(principal), rate=str(rate), years=str(years))
    assumptions = "Using annual compounding." if kind == "compound" else "Using a simple annual rate."
    if prev:
        assumptions += f" Updated inputs are {fmt(principal)} principal, {fmt(rate)}% per year and {fmt(years)} years."
    return _result(p, f"{kind.capitalize()} interest is **{fmt(interest)}**. Total amount is **{fmt(amount)}**.",
                   expression, assumptions, state)


def calculate(query, pages, history):
    q = re.sub(r"(?<=\d),(?=\d{3}\b)", "", query.lower()).strip()
    q = _durations(q)
    if len(q) > 650 or re.search(r"(?<!\w)[−-]\s*\d|\d{13}|\.\d{7}|\b(?:tax|fees?|inflation|commission|vat|gst|lakhs?|crores?|millions?|thousands?|billions?)\b", q):
        return None
    with localcontext() as ctx:
        ctx.prec = 40
        interest = _interest(q, pages, history)
        if interest:
            return interest
        nums = [Decimal(x) for x in re.findall(_NUM, q)]
        if not nums:
            if re.search(r"\b(?:a|one|single) coin\b", q) and re.search(r"\b(?:a|one|getting) (?:head|tail)s?\b", q):
                if not re.search(r"\b(?:biased|twice|thrice|times|loaded|unfair|not)\b", q):
                    p = _method(pages, "probability", r"heads.*coins.*probability\s*=")
                    if p:
                        return _result(p, "The probability is **1/2 (50%)**.", "One favorable outcome out of two equally likely outcomes gives 1 / 2.",
                                       "This assumes one toss of a fair coin. The book illustrates the counting method with multiple coins.")
            return None
        if len(nums) == 2 and re.search(r"\b(?:coins?|tosses)\b", q) and "probability" in q:
            n = _value(r"(\d+)\s*(?:coins?|tosses|times)\b", q)
            k = _value(r"(\d+)\s*(?:heads?|tails?)\b", q)
            p = _method(pages, "probability", r"heads.*coins.*probability\s*=")
            if (p and n and n <= 100 and k is not None and k <= n and
                    not re.search(r"at least|at most|more|fewer|less|biased|loaded|in a row|consecutive", q)):
                ways, total = comb(int(n), int(k)), 2**int(n)
                return _result(p, f"Probability = **{Fraction(ways,total)}**.",
                               f"Choose {k} positions among {n} for the requested face. This gives {ways} favorable outcomes out of 2^{n} = {total}.",
                               "Assumes independent fair tosses and exactly the requested count.")
        if len(nums) == 3 and re.search(r"\b(?:divide|split|share|distribute)\b", q):
            ratio = re.search(r"(\d+)\s*:\s*(\d+)", q)
            p = _method(pages, "ratio", r"(?:total parts|first number).*?second number")
            if p and ratio and nums[1:] == [Decimal(ratio[1]), Decimal(ratio[2])]:
                a, b, c = nums
                if b+c:
                    return _result(p, f"The two shares are **{fmt(a*b/(b+c))}** and **{fmt(a*c/(b+c))}**.",
                                   f"Total parts = {b} + {c} = {b+c}. Multiply {a} by {b}/{b+c} and {c}/{b+c}.")
        if (len(nums) == 2 and min(nums) > 0 and q.count("%") == 1 and re.search(r"\b(?:profit|loss|discount)\b", q)
                and re.search(r"selling price|sell for|sale price|s\.?p\b|final price", q)
                and not re.search(r"margin|change|tax|original cost|find.*cost price|increase|decrease", q)):
            rate = _value("(" + _NUM + ")" + _RATE, q)
            cost = _value(r"(?:cost price|c\.?p\.?|marked price|m\.?p\.?|bought|purchased|worth|costs?)\s*"
                          r"(?:(?:was|is|of|for|at|=)\s*)?(?:" + _MONEY + ")?(" + _NUM + ")", q)
            kinds = set(re.findall(r"\b(?:profit|loss|discount)\b",q))
            if rate and cost and len(kinds) == 1:
                kind = kinds.pop()
                discount = kind == "discount"
                p = _method(pages, "discount" if discount else "profit|loss", r"[pld]%\s*=.*?100")
                marked = re.search(r"marked price|\bm\.?p\b", q)
                change = cost * rate / 100
                total = cost + change if kind == "profit" else cost - change
                if p and bool(marked) == discount and total >= 0:
                    return _result(p, f"Selling price = **{fmt(total)}**.",
                                   f"The {kind} is {fmt(cost)} × {fmt(rate)} / 100 = {fmt(change)}. "
                                   f"{fmt(cost)} {'+' if kind == 'profit' else '−'} {fmt(change)} = {fmt(total)}.")
        if len(nums) == 2 and min(nums) > 0:
            a, b = nums
            if "speed" in q and not re.search(r"relative|faster|slower|upstream|downstream|stop|return", q):
                km = _value("(" + _NUM + r")\s*(?:kilomet(?:er|re)s?|km)\b(?!/)", q)
                hours = _value("(" + _NUM + r")\s*(?:hours?|hrs?)\b", q)
                p = _method(pages, "speed", r"distance[^=\n]*=\s*speed\s*[x×*]\s*time")
                if km and hours and p:
                    return _result(p, f"Speed = **{fmt(km/hours)} km/h**.",
                                   f"Rearrange distance = speed × time to get speed = distance / time. {km} / {hours} = {fmt(km/hours)}.")
            if "average speed" in q and re.search(r"(?:equal|same) (?:times?|duration)",q):
                p = _method(pages, "average speed.*time taken is same", "average of the speeds")
                if p and not re.search(r"mph|m/s|hours?|minutes?", q):
                    return _result(p, f"Average speed = **{fmt((a+b)/2)}** in the supplied speed units.",
                                   f"Equal times give equal weights. ({a} + {b}) / 2 = {fmt((a+b)/2)}.")

            if "average speed" in q and re.search(r"(?:equal|same) distances?|distances? (?:are |is )?(?:equal|same)", q):
                p = _method(pages, r"average speed.*distance.*same", r"(?:sa|average speed)\s*=\s*2\s*\(")
                units = re.findall(r"(?<=\d)\s*(km/h|kmph|kph|mph|m/s)", q)
                units = {"km/h" if u in ("kmph", "kph") else u for u in units}
                if p and len(units) <= 1 and not re.search(r"\b(?:hours?|minutes?|stops?)\b", q):
                    return _result(p, f"Average speed = **{fmt(2*a*b/(a+b))} {next(iter(units), '')}**.",
                                   f"For two equal distances, divide twice the product by the sum of the speeds. 2 × {a} × {b} / ({a} + {b}) = {fmt(2*a*b/(a+b))}.")
            if "together" in q and re.search(r"\b(?:work|job|finish|complete)\b", q) and "days" in q and "hour" not in q:
                p = _method(pages, "two .*working together", r"time taken together\s*=.*?/")
                if p and not re.search(r"remaining|after|leave|joined|more|less|alternat", q):
                    return _result(p, f"Together they need **{fmt(a*b/(a+b))} days**.",
                                   f"Add their daily work rates, 1/{a} + 1/{b}. The time is ({a} × {b}) / ({a} + {b}) days.",
                                   "Assumes independent workers at constant rates on one job.")
            if not re.search(r"\d\s*(?:%|percent)", q) and re.search(r"profit|loss|discount", q):
                buy = _value(r"(?:cost price|c\.?p\.?|bought|buy|purchased|worth|costs?)\s*(?:(?:was|is|of|for|at|=)\s*)?(?:" + _MONEY + ")?(" + _NUM + ")", q)
                sell = _value(r"(?:selling price|s\.?p\.?|sold|sells?)\s*(?:(?:was|is|of|for|at|=)\s*)?(?:" + _MONEY + ")?(" + _NUM + ")", q)
                marked = _value(r"(?:marked(?: price)?|m\.?p\.?)\s*(?:(?:was|is|of|for|at|=)\s*)?(?:" + _MONEY + ")?(" + _NUM + ")", q)
                if marked and sell and "discount" in q and marked >= sell:
                    p = _method(pages, "discount", r"d%\s*=.*?100")
                    if p:
                        return _result(p, f"Discount = **{fmt(marked-sell)}** or **{fmt((marked-sell)*100/marked)}%**.",
                                       f"({marked} − {sell}) / {marked} × 100. The base is the marked price.")
                if buy and sell:
                    p = _method(pages, "profit|loss", r"[pl]%\s*=.*?100")
                    if p:
                        kind = "Profit" if sell > buy else "Loss" if sell < buy else "Break-even"
                        return _result(p, f"{kind} = **{fmt(abs(sell-buy))}** or **{fmt(abs(sell-buy)*100/buy)}%**.",
                                       f"Subtract cost from selling price. {sell} − {buy} = {sell-buy}. Divide the absolute difference by {buy} and multiply by 100.")
        q = re.sub(r"\b(?:goes up|rises?|increases?|increased)(?: by)?\b", "increase", q)
        q = re.sub(r"\b(?:goes down|falls?|drops?|decreases?|decreased)(?: by)?\b", "decrease", q)
        change = r"(profit|gain|loss|increase|decrease)"
        rate = r"(" + _NUM + r")\s*(?:%|percent)"
        changes = [(v or amt, op or word) for v, op, word, amt in
                   re.findall(rate + r"\s*" + change + r"\b|" + change + r"\s+(?:of\s+)?" + rate, q)]
        if (2 <= len(changes) <= 8 and len(nums) in {len(changes), len(changes)+1}
                and re.search(r"then|followed|successive|after|next|finally|multiple", q)
                and not re.search(r"same selling price|different products|two items|each sold|separate", q)):
            sale = any(op in {"profit","loss","gain"} for _,op in changes)
            title = "selling price after multiple changes" if sale else "multiple percentage changes"
            p = _method(pages, title, r"[ab].*?(?:profit|loss|increase|decrease).*?=")
            amounts = re.findall(_MONEY + "(" + _NUM + ")", q)
            if p and (len(nums) == len(changes) or len(amounts) == 1):
                base = Decimal(amounts[0]) if amounts else Decimal(100)
                if base <= 0:
                    return None
                total, lines = base, []
                for n, (v, op) in enumerate(changes, 1):
                    rate = Decimal(v) * (-1 if op in {"loss","decrease"} else 1)
                    if rate < -100:
                        return None
                    new = total * (1+rate/100)
                    lines.append(f"{n}. {v}% {op} on {fmt(total)} gives {fmt(new)}.")
                    total = new
                result = f"Final amount = **{fmt(total)}**. " if amounts else "Using a starting value of 100. "
                return _result(p, result+f"Net change = **{fmt((total/base-1)*100)}%**.", "\n".join(lines))
    return None


def explain(p):
    """Plain-language interpretations only for arithmetic patterns present on the cited page."""
    title, text = p.title.lower(), p.text.lower()
    if "direct proportion" in title and "directly proportional" in text:
        return "Both quantities scale by the same factor. **A₁/A₂ = B₁/B₂**. Tripling one quantity triples the other."
    if "inverse proportion" in title and "inversely proportional" in text:
        message = "One quantity rises as the other falls. Their product stays constant, so **A₁/A₂ = B₂/B₁**."
        if re.search(r"decreases\s+the other one will decrease",text):
            message += " The second clause in the printed definition conflicts with its equation. Use the reversed ratio shown in the worked example."
        return message
    if re.search(r"(?:splitting|divid\w*).{0,50}ratio",title) and "total parts" in text:
        return ("Add the ratio parts. Divide the total amount by that sum, then multiply by each person's parts. "
                "**Individual share = total × individual parts / sum of all parts.**")
    if "simple interest" in title and re.search(r"si\s*=.*?/\s*100", text):
        return "Only the original principal earns interest. **Simple interest = principal × rate per term × number of terms / 100.**"
    if "compound interest" in title and "last term" in text and "interest = amount" in text:
        return "Each term earns interest on the previous balance, including interest already earned. **Interest = final amount − original principal.**"
    if "profit" in title and "p% =" in text and "l% =" in text and "selling price" in text:
        return ("Selling above cost gives a profit. Selling below cost gives a loss. Both rates use the cost price as the base.\n\n"
                "**Profit % = (selling price − cost price) / cost price × 100**  \n"
                "**Loss % = (cost price − selling price) / cost price × 100**")
    if "discount" in title and "d% =" in text and "marked price" in text:
        return "The reduction is measured against the marked price. **Discount % = (marked price − selling price) / marked price × 100.**"
    if "average speed" in title and "distance is same" in title and re.search(r"sa\s*=\s*2\(", text):
        return ("Equal distances take different times at different speeds. For two equal legs, divide total distance by "
                "total time to get **2 × v₁ × v₂ / (v₁ + v₂)**. The slower leg takes longer.")
    if "average speed" in title and "time taken is same" in title and "average of the speeds" in text:
        return "When all legs take equal time, each speed has the same weight. Add the speeds and divide by the number of legs."
    if "relative speed" in title and "opposite direction" in text and "s1 + s2" in text:
        if "same direction" in title and "s1 ~" in text:
            return "For motion in the same direction, use the difference between the speeds. For a chase, divide the initial gap by the closing speed."
        if "opposite direction" in title:
            return "For objects moving toward each other, add their speeds. Divide the initial gap by that combined speed to find when they meet."
    if "percentage calculation" in title and "vc" in text and "vb" in text:
        return "A percentage compares a quantity with a base. Divide the quantity by its base and multiply by 100."
    if "permutation" in title and "arrangement" in title:
        return "A permutation counts arrangements. Changing the order can give a different arrangement."
    if "combination" in title and "select" in text:
        return "A combination counts selections. The order in which you select the same items does not change the group."
    if "two resources" in title and "time taken together =" in text:
        return "Add the amounts each worker can complete per day. For individual times A and B, the combined time is **(A × B) / (A + B)**."
    if "two changes" in title and "net change =" in text and "profit" in title:
        return "The second percentage applies to the changed price. Use a positive rate for profit and a negative rate for loss. The combined rate is **a + b + a × b / 100**."
    if "selling price" in title and "multiple changes" in title and "c.p" in text:
        return "Apply each change to the current price. Multiply by (1 + rate / 100) for a profit or (1 − rate / 100) for a loss."
    if "steady profit" in title and "number of times" in text:
        return "Apply the same percentage to the updated balance each time. After n changes the multiplier is **(1 + signed rate / 100)ⁿ**."
    if "net gain" in title and "same selling price" in text and "both products are equal" in text:
        return "For two items sold at the same price, an equal percentage gain and loss do not cancel because the costs differ. The net loss rate is **a² / 100 percent** for a gain and loss of a% each."
    return ""


def check_working(solution):
    """Check a few common notation patterns without interpreting arbitrary input as code."""
    conv = re.search(r"\b(\d{1,5})\s*\(\s*(\d{1,5})/(\d{1,5})\s*\)\s*hours?\s*=\s*"
                     r"(\d{1,5})\s*hours?\s*(\d{1,3})\s*minutes?\s*(\d{1,3})\s*seconds?", solution, re.I)
    if conv:
        h, num, den, hh, mm, ss = map(int, conv.groups())
        if den and 0 < num < den and (num * 3600) % den == 0:
            mins, secs = divmod(num * 3600 // den, 60)
            if (h, mins, secs) != (hh, mm, ss):
                return (f"**Conversion check** · The PDF gives {hh} h {mm} min {ss} s. "
                        f"But {num}/{den} of an hour is {mins} min {secs} s. "
                        f"The corrected time is **{h} h {mins} min {secs} s**.")
    rate = re.search(r"Time taken together\s*=\s*\((\d{1,6})\s*x\s*(\d{1,6})\s*x\s*(\d{1,6})\)"
                     r"\s*/\s*\(\s*\1\s*\+\s*\2\s*\+\s*\3\s*\)", solution, re.I)
    if rate and min(map(int, rate.groups())) > 0:
        a, b, c = map(int, rate.groups())
        t = Decimal(a*b*c) / (a*b+b*c+a*c)
        return ("**Rate check** · The printed denominator is inconsistent with adding three work rates. "
                f"1 / (1/{a} + 1/{b} + 1/{c}) gives **{fmt(t)} days**.")
    quotient = re.search(r"\bD\s*=\s*(\d{1,6})\s*m\b.*?T\s*=\s*(\d{1,6})\s*/\s*"
                         r"\((\d{1,6})\+(\d{1,6})\)\s*=\s*(\d{1,6})\s*seconds", solution, re.I | re.S)
    if quotient:
        d, printed, a, b, result = map(int, quotient.groups())
        if d != printed and a+b and d == result*(a+b):
            return (f"**Distance check** · Using the stated {d} m gives {d} / ({a} + {b}) = {result} seconds. "
                    f"The substitution line instead shows {printed} m.")
    return ""


def compare_interest(q, pages):
    q = re.sub(r"(?i)\bcompounding\b","compound",q)
    if not (re.search(r"\bsimple\b", q, re.I) and re.search(r"\bcompound\b", q, re.I)
            and re.search(r"\binterest\b", q, re.I) and re.search(r"\d", q)):
        return None
    q = _durations(q)
    clean_q = re.sub(r"(?i)\b(?:simple|compound|both|and|versus|vs|difference|between|interest)\b", "", q)
    clean_q = " ".join(clean_q.lower().split())
    clean_q = re.sub(r"(?<=\d),(?=\d{3}\b)", "", clean_q)
    if re.search(r"[-−]\s*\d|\d{13}|fees?|tax", clean_q):
        return None
    pair = [_interest(kind + " interest " + clean_q, pages, None) for kind in ("simple", "compound")]
    if not all(pair) or pair[0][1]["study_state"]["doc"] != pair[1][1]["study_state"]["doc"]:
        return None
    state = pair[0][1]["study_state"]
    p, r, t = (Decimal(state[key]) for key in ("principal", "rate", "years"))
    with localcontext() as ctx:
        ctx.prec = 40
        extra = p*((1+r/100)**int(t)-1) - p*r*t/100
    return [item[0] for item in pair], f"**Difference in interest** · {fmt(extra)} more with annual compounding.\n\n"


_COUNT = {"once":1,"twice":2,"thrice":3,**{v:i for i,v in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}}


def _durations(q):
    return re.sub(r"(?i)\b("+"|".join(_COUNT)+r")(?=\s+(?:years?|yrs?)\b)",
                  lambda m: str(_COUNT[m[0].lower()]), q)


def replacement(query, pages, history):
    """Constant volume, homogeneous mixing and an equal draw at each step.
    Require the source's rule and the question's quantities, never infer a missing volume.
    """
    q = query.lower()
    if len(q)>550 or re.search(r"(?<!\w)[−-]\s*\d|\d{13}|\.\d{7}|(?:more times|additional|percentage|%|evapora|unequal|varies|varying|different amounts)",q):
        return None
    q = re.sub(r"(?<=\d),(?=\d{3}\b)","",q)
    prior = (history[-1].get("study_state") or {}) if history and not history[-1].get("ignore_study") else {}
    follow = prior.get("kind")=="replacement" and re.search(r"\b(?:it|[irfn]|process|repeat\w*|instead|what if|and|now|draws?|rounds?)\b",q)
    if not follow and not (re.search(r"draw|withdraw|remov|out\b|drain",q) and re.search(r"replace|refill|fill\w* with",q)):
        return None
    source = next((p for p in pages if re.search(r"(?i)removal.*replacement",p.title) and
        re.search(r"(?i)initial quantity",p.text) and re.search(r"(?i)number of (?:processes|draws)",p.text)
        and re.search(r"1\s*[-−]\s*\(",p.text) and (not follow or p.doc==prior["doc"])),None)
    if not source:
        return None
    if follow and re.fullmatch(r"\s*(?:what does |what is |define )?[irfn]\s*(?:mean|represent|stand for)?\s*[?.]*",q):
        name = re.search(r"\b([irfn])\b",q)[1].upper()
        definition = re.search(r"(?im)(?:^|;)\s*"+name+r"\s*[-–=:]\s*([^;\n]+)",source.text)
        if definition:
            extra = " The previous calculation used **"+prior["draws"]+"** draws." if name=="N" else ""
            return source.item("**"+name+"** means "+definition[1].strip().rstrip(".")+"."+extra), {"study_state":prior}
    if re.search(r"(?i)book|explicit|quote|printed|says|line|instead of.*(?:litre|liter)",q):
        return None
    run = re.split(r"\binstead of\b",q)[0].strip()
    pattern = r"(?:\b("+_NUM+r"|"+"|".join(_COUNT)+r")\s*(?:times?|draws?|rounds?|cycles?|repetitions?)\b|\bx\s*(\d{1,4})\b|\b(once|twice|thrice)\b)"
    counts = [next(x for x in match if x) for match in re.findall(pattern,run)]
    if len(counts)!=1:
        return None
    count = counts[0]
    n = _COUNT.get(count)
    if n is None:
        if not count.isdecimal() or len(count)>4:
            return None
        n = int(count)
    if not 0<=n<=1000:
        return None
    vol = re.findall(r"("+_NUM+r")\s*(ml|l|ltrs?|litres?|liters?)\b",run)
    if follow and not vol:
        # Reuse old volumes only when changing the repetition count, never
        # when a new (possibly unrelated) problem merely includes "times".
        if not re.search(r"\b(?:repeat\w*|process|draws?|cycles?|rounds?|instead)\b",run) and not re.fullmatch(
                r"(?:(?:and |now |then )?(?:what (?:if|about) )?)?(?:once|twice|thrice|\w+ times?)[?!. ]*",run):
            return None
        if len(re.findall(_NUM,run))>int(count.isdecimal()):
            return None
        initial,draw,unit = Decimal(prior["initial"]),Decimal(prior["draw"]),prior["unit"]
    elif len(vol)==2:
        if not (re.search(r"draw|withdraw|remov|out\b|drain",q) and re.search(r"replace|refill|fill\w* with",q)):
            return None
        follow=False
        if len(re.findall(_NUM,run))!=2+int(count.isdecimal()):
            return None
        if (vol[0][1]=="ml") != (vol[1][1]=="ml"):
            return None
        initial,draw = (Decimal(v) for v,u in vol)
        unit = "mL" if vol[0][1]=="ml" else "L"
    else:
        return None
    if initial<=0 or draw<=0 or draw>initial:
        return None
    with localcontext() as ctx:
        ctx.prec = 40
        remain = initial if n==0 else initial * (1-draw/initial)**n
        added = initial-remain
        noun = "wine" if re.search(r"\bwine\b",q) or follow and prior.get("noun")=="wine" else "original liquid"
        state=dict(kind="replacement",doc=source.doc,initial=str(initial),draw=str(draw),unit=unit,draws=str(n),noun=noun)
        summary=f"After {n} draws, **{fmt(remain)} {unit} of {noun}** remains. The rest is {fmt(added)} {unit} of replacement liquid."
        if "ratio" in q or ":" in q:
            if remain==remain.to_integral_value() and added==added.to_integral_value() and added>0:
                from math import gcd
                d = gcd(int(remain),int(added))
                summary+=f" The ratio of {noun} to replacement liquid is **{int(remain)//d}:{int(added)//d}**."
            elif added>0:
                summary+=f" The ratio of {noun} to replacement liquid is **{fmt(remain)}:{fmt(added)}**."
            else:
                summary+=" The ratio of original to replacement liquid is **1:0**."
        workings=f"F = I × (1 − R/I)^N = {fmt(initial)} × (1 − {fmt(draw)}/{fmt(initial)})^{n} = {fmt(remain)} {unit}."
        return _result(source,summary,workings,"Assumes complete mixing and replacement of the same volume after each draw.",state)


def requested_rule(query):
    """Recognize a target, as distinct from the inputs of a formula."""
    q = " ".join(query.casefold().split())
    formula = bool(re.search(r"\b(?:formula\w*|equation|calculate|compute)\b",q))
    if re.search(r"\b(?:compare|versus|vs|difference between|proof|prove|derive|author)\b",q):
        return None
    if re.search(r"\b(?:direct|inverse)(?:ly)? proportion(?:al(?:ity)?)?\b",q):
        if re.search(r"\bdirect\w*\b",q) and re.search(r"\binverse\w*\b",q):
            return None
        target="direct" if re.search(r"\bdirect\w*\b",q) else "inverse"
        if re.search(r"\b(?:not|false|isn't|doesn't|never)\b",q):
            return None
        direction = re.findall(r"\b(increase\w*|decrease\w*|rise\w*|fall\w*|goes up|goes down)\b",q)
        if len(direction)==2 and re.search(r"\b(?:means?|says?|claims?|true|correct|other)\b",q):
            up=[v.startswith(("increas","rise","goes up")) for v in direction]
            return target, "same" if up[0]==up[1] else "opposite"
        if formula and re.fullmatch(
            r"(?:[\s,.?!:\-]|\b(?:what|is|the|a|how|can|i|do|you|we|give|me|show|tell|formula\w*|equation|for|of|in|from|find|finding|calculate|compute|write|state|direct|inverse|directly|inversely|proportion|proportional|proportionality|pdf|book|guide|its|please|explain|with|an|example|to|used|and|source|cite)\b)+",q):
            return target,"equation"
    if formula and re.search(r"\b(?:boat|river|stream|current|upstream|downstream)\b",q):
        if re.search(r"\b(?:time|distance|wind|acceleration|power|fuel|tide|height|angle|engine|average|round trip|temperature|cost|train)\b|\d", q):
            return None
        if not re.search(r"\b(?:speeds?|velocity)\b",q):
            return None
        # An upstream speed requested as output is a separate problem.
        lead=re.split(r"\b(?:when|given|knowing|using|based on|from|if|with)\b",q,maxsplit=1)[0]
        if re.search(r"\b(?:upstream|downstream)\b",lead):
            return None
        boat=bool(re.search(r"\b(?:boat|still water)\b",lead))
        current=bool(re.search(r"\b(?:current|river|stream)\b",lead))
        if boat != current:
            return ("boat" if boat else "current"),"equation"
    return None


def rule_from_evidence(p,rule):
    """Require the mathematical relationship on the source page, independent of filename/page number."""
    target,kind=rule
    title=p.title.casefold()
    text=" ".join(p.text.lower().replace("−","-").replace("–","-").split())
    if target in ("direct","inverse"):
        if not re.search(r"\b"+target+r" proportion\b",title):
            return None
        direct=target=="direct"
        pattern = (r"increases? (?:the )?other (?:one )?will (?:also )?increase" if direct else
                   r"increases? (?:the )?other (?:one )?will decrease")
        if not re.search(pattern,text) or not re.search(r"\b"+target+r"ly proportional\b",text):
            return None
        statement=explain(p)
        if not statement:
            return None
        prefix=""
        if kind!="equation":
            if (kind=="same")==direct:
                prefix="**Yes.** The cited definition supports that relationship. "
            else:
                prefix="**No.** That claim contradicts the cited definition. "
        return prefix,target.capitalize()+" proportion. "+statement
    # A target-specific assignment is essential. The boat and stream pages
    # can have identical variable glossaries and the same input numbers.
    boat=target=="boat"
    if not re.search(r"\bspeed of (?:the )?"+("boat" if boat else "(?:current|stream|river)")+r"\b",title):
        return None
    if not (re.search(r"\bsus\s*[-=:]\s*upstream speed",text) and
            re.search(r"\bsds\s*[-=:]\s*downstream speed",text)):
        return None
    match=re.search(r"\b"+("sb" if boat else "sr")+r"\s*=\s*\(\s*(\d+(?:\.\d+)?)\s*([+-])\s*(\d+(?:\.\d+)?)\s*\)\s*/\s*2\s*=\s*(\d+(?:\.\d+)?)",text)
    if not match or match[2]!=("+" if boat else "-"):
        return None
    upstream,downstream=(match[1],match[3]) if boat else (match[3],match[1])
    def assigned(name, speed):
        return re.search(r"\b"+name+r"\s*=\s*(?:[\d.]+\s*/\s*[\d.]+\s*=\s*)?"+re.escape(speed)+r"(?![.\d])", text)
    if not assigned("sus",upstream) or not assigned("sds",downstream):
        return None
    actual=(Decimal(match[1])+(1 if boat else -1)*Decimal(match[3]))/2
    if actual!=Decimal(match[4]) or Decimal(downstream)<Decimal(upstream):
        return None
    equation=("Boat speed in still water = (upstream speed + downstream speed) / 2" if boat
              else "Current speed = (downstream speed − upstream speed) / 2")
    op="+" if boat else "−"
    unit=" km/h" if re.search(r"\b(?:km/h|kmph)\b|\dkmph\b",text) else ""
    return "", f"**{equation}**\n\nFrom the worked example, ({match[1]} {op} {match[3]}) / 2 = **{match[4]}{unit}**."
