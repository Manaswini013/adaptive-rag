"""Hallucination guard for generated answers.

Extractive answers are verbatim sentences from the documents, so they are grounded by construction. A local
LLM rewrites evidence into fluent text, which is where fabrication can enter. Every statement it writes is
therefore checked against the passages it cites:

  * term support    - what share of the statement's content words (and their listed synonyms) occur in the evidence
  * number grounding - every number must appear in the evidence (4.5 million == 4,500,000; "twelve" == 12)
  * entity grounding - every proper name / identifier must appear in the evidence

Statements that fail are removed (and counted in the report), statements without a citation get the
best-supporting passage attached, and if too little survives the caller falls back to the verbatim
extractive answer. "Not mentioned" style statements are allowed: admitting a gap is not a claim.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .graph import extract_entities
from .numeric import number_variants
from .text_utils import content_terms, split_sentences, synonym_stems, tokenize

_CITE = re.compile(r"\[\[(\d+)\]\]")
_GAP = re.compile(r"\b(?:not (?:mentioned|found|stated|specified|provided|available|given|covered|described|reported)|"
                  r"no (?:information|mention|data|details?|figures?|evidence)|does(?:n't| not) (?:mention|say|state|"
                  r"specify|provide|contain|include)|do(?:es)? not (?:mention|say|state|specify|provide|contain|include)|"
                  r"unclear from the documents|cannot be determined|isn't (?:mentioned|stated)|is not (?:mentioned|stated))\b", re.I)
SUPPORT_MIN = 0.6


@dataclass
class StatementCheck:
    text: str
    supported: bool
    support: float
    reason: str = ""
    cited: list[int] = field(default_factory=list)


@dataclass
class Verification:
    text: str                                   # cleaned answer text
    grounding: float                            # share of factual statements that are supported (0..1)
    checked: int
    removed: list[dict] = field(default_factory=list)
    added_citations: int = 0
    invalid_citations_removed: int = 0
    statements: list[StatementCheck] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.checked > 0

    def public(self) -> dict:
        return {"method": "sentence-level grounding check", "grounding": round(self.grounding, 3),
                "statements_checked": self.checked, "statements_removed": len(self.removed),
                "removed": self.removed[:6], "citations_added": self.added_citations,
                "invalid_citations_removed": self.invalid_citations_removed}


def _terms(text: str) -> set[str]:
    """Content words only. Plain numbers are excluded here because they are verified separately (and with
    unit/magnitude awareness) by number_variants."""
    return {t for t in content_terms(text) if not t.replace(".", "").replace(",", "").isdigit()}


def support_score(statement: str, evidence: str) -> tuple[float, str]:
    """Return (term_support, problem). problem is '' when numbers and names are grounded."""
    s_terms, e_terms = _terms(statement), _terms(evidence)
    hit = sum(1 for t in s_terms if t in e_terms or (synonym_stems(t) & e_terms))
    cov = hit / len(s_terms) if s_terms else 1.0
    ev_nums = number_variants(evidence)
    missing_nums = [n for n in number_variants(statement) if n not in ev_nums]
    if missing_nums:
        return cov, "number not in evidence"
    ev_low = " " + " ".join(tokenize(evidence)) + " "
    for norm, surface in extract_entities(statement):
        if (" " + " ".join(tokenize(surface)) + " ") not in ev_low and not all(w in ev_low for w in norm.split()):
            return cov, f"name '{surface}' not in evidence"
    return cov, ""


def verify_answer(text: str, passages: list[str], min_support: float = SUPPORT_MIN) -> Verification:
    """text cites passages as [[n]] (1-based into `passages`)."""
    n_pass = len(passages)
    invalid = 0

    def drop_invalid(m: re.Match) -> str:
        nonlocal invalid
        if 1 <= int(m.group(1)) <= n_pass:
            return m.group(0)
        invalid += 1
        return ""

    text = _CITE.sub(drop_invalid, text)
    # Models often put a marker after the full stop. Bind it to its own
    # statement before sentence splitting so it cannot migrate to the next one.
    text = re.sub(r"([.!?])[ \t]*((?:\[\[\d+\]\][ \t]*)+)", lambda m: " " + m[2].strip() + m[1] + " ", text)
    out_lines: list[str] = []
    checks: list[StatementCheck] = []
    removed: list[dict] = []
    added = 0
    for raw_line in text.split("\n"):
        if not raw_line.strip():
            out_lines.append(raw_line)
            continue
        # table separator rows / headings carry no claims
        if re.fullmatch(r"\s*\|?[\s:\-|]+\|?\s*", raw_line) or raw_line.lstrip().startswith("#"):
            out_lines.append(raw_line)
            continue
        if raw_line.lstrip().startswith("|"):            # table row: check each cell separately, keep whole row or drop it
            cells = [c for c in raw_line.strip().strip("|").split("|")]
            bad = []
            for cell in cells[1:]:
                st = _check(cell, passages, min_support)
                if st is not None:
                    checks.append(st)
                    if not st.supported:
                        bad.append(st)
            if bad:
                removed += [{"text": b.text[:160], "reason": b.reason or f"only {b.support:.0%} supported"} for b in bad]
                out_lines.append(raw_line.replace(bad[0].text, "not stated in the documents") if len(bad) == 1 else "")
                continue
            out_lines.append(raw_line)
            continue
        kept: list[str] = []
        for piece in split_sentences(raw_line):
            if not piece or not piece.strip():
                continue
            st = _check(piece, passages, min_support)
            if st is None:                              # gap statement / no claim
                kept.append(piece)
                continue
            checks.append(st)
            if not st.supported:
                removed.append({"text": re.sub(r"\s+", " ", st.text)[:160], "reason": st.reason or f"only {st.support:.0%} supported"})
                continue
            if not st.cited:
                compatible = [i for i in range(n_pass) if not support_score(st.text, passages[i])[1]]
                best = max(compatible, key=lambda i: support_score(st.text, passages[i])[0], default=None)
                if best is not None:
                    body = piece.rstrip()
                    tail = body[-1] if body and body[-1] in ".!?" else ""
                    piece = (body[:-1] if tail else body) + f" [[{best + 1}]]" + tail
                    added += 1
            kept.append(piece)
        if kept:
            out_lines.append(" ".join(kept))
    cleaned = "\n".join(out_lines)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)           # tidy gaps left by removed citations
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    ok = sum(1 for c in checks if c.supported)
    grounding = ok / len(checks) if checks else 1.0
    return Verification(cleaned, grounding, len(checks), removed, added, invalid, checks)


def _check(piece: str, passages: list[str], min_support: float) -> StatementCheck | None:
    stripped = _CITE.sub("", piece).strip(" \t*-•>#")
    if not re.search(r"\w", stripped):
        return None
    if _GAP.search(stripped):
        return None                                      # admitting a gap is not a factual claim
    if not content_terms(stripped) and not number_variants(stripped):
        return None
    cited = sorted({int(n) for n in _CITE.findall(piece) if 1 <= int(n) <= len(passages)})
    if cited:
        # Reject a wrong citation even if the answer appears somewhere else.
        cov, problem = support_score(stripped, "\n".join(passages[i - 1] for i in cited))
    else:
        # Require one passage that can actually support the uncited claim.
        candidates = [support_score(stripped, p) for p in passages]
        cov, problem = max(candidates, key=lambda x: (not x[1], x[0]), default=(0, "no passages"))
    supported = cov >= min_support and not problem
    return StatementCheck(stripped, supported, cov, problem, cited)
