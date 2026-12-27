"""Second-stage ranking of retrieval candidates.

First-stage retrieval (vector + BM25 fused by RRF) is built for recall. This stage is built for precision:
it re-scores the top candidates against the question and removes near-duplicates.

Two scorers, both usable on a basic laptop:

* Lexical (default, always available, ~1 ms per chunk). Combines
    - IDF-weighted coverage of the question's terms in the chunk (+ its section heading and document title),
    - locality: the best coverage inside any 2-sentence window (answers are usually in one place),
    - phrase adjacency: consecutive question terms that are also adjacent in the chunk,
    - exact identifiers (AF-1870, ISO-27001) and quoted phrases,
    - whether the chunk contains the kind of value asked for (a number, a date, a name, a place).
* Cross-encoder (optional, RAG_RERANKER=cross-encoder). A small model (default
  cross-encoder/ms-marco-MiniLM-L-6-v2, ~90 MB, ~15 ms per pair on CPU) reads question and passage together,
  which catches paraphrases the lexical scorer cannot. Loaded lazily; if it cannot be loaded the lexical
  scorer is used and the reason is reported.

Final order = weighted blend of the scorer, the first-stage RRF rank signal and the embedding similarity,
followed by MMR (maximal marginal relevance) so the top-k does not contain near-duplicates.
"""
from __future__ import annotations

import logging
import math
import re
import threading
import time

from .evidence import EvidenceChunk, _coverage, _matched, query_profile, type_found
from .text_utils import content_terms, split_sentences, tokenize

log = logging.getLogger(__name__)


# ------------------------------------------------------------------ lexical scorer
def _doc_title_terms(chunk: dict) -> set[str]:
    name = re.sub(r"[_\-.]+", " ", (chunk.get("filename") or "").rsplit(".", 1)[0])
    return set(content_terms(name))


def lexical_score(profile: dict, chunk: dict) -> float:
    terms = profile["terms"]
    if not terms:
        return 0.0
    text = chunk["text"]
    seq = content_terms(text)
    tset = set(seq)
    ctx = set(content_terms(chunk.get("section") or "")) | _doc_title_terms(chunk)

    cov_text = _coverage(_matched(tset, profile), profile)
    cov_ctx = _coverage(_matched(tset | ctx, profile), profile)

    sents = split_sentences(text)[:40] or [text]
    sent_terms = [set(content_terms(s)) for s in sents]
    best = 0.0
    for i in range(len(sents)):
        window = sent_terms[i] | (sent_terms[i + 1] if i + 1 < len(sents) else set())
        best = max(best, _coverage(_matched(window | ctx, profile), profile))

    q_seq = list(dict.fromkeys(content_terms(profile["query"])))
    bigrams = list(zip(q_seq, q_seq[1:]))
    adj = {(a, b) for a, b in zip(seq, seq[1:])}
    bigram = sum(1 for bg in bigrams if bg in adj) / len(bigrams) if bigrams else 0.0

    low = text.lower()
    crit = profile["critical"]
    toks = set(tokenize(text))
    ident = 1.0 if not crit else sum(1 for t in crit if t in tset or t in toks) / len(crit)
    quoted = re.findall(r'"([^"]{3,60})"', profile["query"])
    if quoted:
        ident = 0.5 * ident + 0.5 * (sum(1 for q in quoted if q.lower() in low) / len(quoted))

    atype = profile.get("answer_type")
    type_ok = 1.0 if (atype is None or type_found(atype, text, profile["query"])) else 0.0

    return 0.30 * best + 0.25 * cov_text + 0.10 * cov_ctx + 0.15 * bigram + 0.10 * ident + 0.10 * type_ok


# ------------------------------------------------------------------ cross-encoder (optional)
class CrossEncoderScorer:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder
        self.name = model_name
        try:
            self._m = CrossEncoder(model_name, max_length=256, device="cpu")
        except TypeError:                      # constructor arguments differ between sentence-transformers majors
            self._m = CrossEncoder(model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        raw = self._m.predict([(query, t[:1200]) for t in texts], batch_size=16, show_progress_bar=False)
        return [1 / (1 + math.exp(-float(x))) for x in raw]


_ce_lock = threading.Lock()
_ce: CrossEncoderScorer | None = None
_ce_error: str | None = None


def get_cross_encoder(model_name: str):
    global _ce, _ce_error
    with _ce_lock:
        if _ce is not None or _ce_error is not None:
            return _ce
        try:
            _ce = CrossEncoderScorer(model_name)
            log.info("Loaded cross-encoder %s", model_name)
        except Exception as exc:
            _ce_error = f"{type(exc).__name__}: {exc}"[:200]
            log.warning("Cross-encoder unavailable (%s); using the lexical reranker", _ce_error)
        return _ce


def reranker_status() -> dict:
    return {"cross_encoder_loaded": _ce is not None, "cross_encoder_error": _ce_error}


def reset_reranker() -> None:
    global _ce, _ce_error
    with _ce_lock:
        _ce, _ce_error = None, None


# ------------------------------------------------------------------ MMR
def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def mmr_select(cands: list[EvidenceChunk], k: int, lam: float) -> list[EvidenceChunk]:
    """Greedy maximal marginal relevance over content-term sets. Keeps the best chunk first and then
    prefers chunks that are relevant but not near-copies of what is already selected."""
    if len(cands) <= k or lam >= 1.0:
        return cands[:k]
    sets = {c.id: set(content_terms(c.chunk["text"])) for c in cands}
    top = max(c.score for c in cands) or 1.0
    chosen = [cands[0]]
    rest = cands[1:]
    while rest and len(chosen) < k:
        def val(c: EvidenceChunk) -> float:
            sim = max(_jaccard(sets[c.id], sets[s.id]) for s in chosen)
            return lam * (c.score / top) - (1 - lam) * sim
        best = max(rest, key=val)
        chosen.append(best)
        rest.remove(best)
    return chosen


# ------------------------------------------------------------------ public API
class Reranker:
    def __init__(self, settings, idf_fn):
        self.s = settings
        self.idf = idf_fn

    def rerank(self, query: str, cands: list[EvidenceChunk], k: int, subqueries: list[str] | None = None,
               diversify: bool = True) -> tuple[list[EvidenceChunk], dict]:
        """Return the best k candidates plus a report for the UI ('method', timing, what moved)."""
        t0 = time.perf_counter()
        mode = (self.s.reranker or "lexical").lower()
        if mode == "off" or not cands:
            return cands[:k], {"method": "off"}
        cands = cands[: max(k, self.s.rerank_candidates)]
        queries = [query] + [q for q in (subqueries or []) if q and q != query]
        profiles = [query_profile(q, self.idf) for q in queries]
        lex = []
        for c in cands:
            sc = [lexical_score(p, c.chunk) * (1.0 if i == 0 else 0.97) for i, p in enumerate(profiles)]
            lex.append(max(sc))
        top_first = max((c.score for c in cands), default=1.0) or 1.0
        method, ce_scores, note = "lexical", None, None
        if mode == "cross-encoder":
            ce = get_cross_encoder(self.s.reranker_model)
            if ce is not None:
                try:
                    ce_scores = ce.score(query, [self._text(c) for c in cands])   # one batch for all candidates
                    method = "cross-encoder+lexical"
                except Exception as exc:
                    note = f"cross-encoder failed ({type(exc).__name__}); used lexical"
            else:
                note = f"cross-encoder unavailable ({reranker_status()['cross_encoder_error']}); used lexical"
        before = [c.id for c in cands]
        out: list[EvidenceChunk] = []
        for i, c in enumerate(cands):
            first = c.score / top_first
            sim = max(0.0, min(1.0, c.vector_sim)) if c.vector_sim is not None else first
            if ce_scores is not None:
                final = 0.50 * ce_scores[i] + 0.30 * lex[i] + 0.12 * first + 0.08 * sim
            else:
                final = 0.58 * lex[i] + 0.22 * first + 0.20 * sim
            out.append(EvidenceChunk(c.chunk, final, c.source, f"{c.reason}; reranked {final:.2f}",
                                     vector_sim=c.vector_sim, hop=c.hop))
        out.sort(key=lambda e: e.score, reverse=True)
        picked = mmr_select(out, k, self.s.mmr_lambda) if diversify else out[:k]
        report = {"method": method, "candidates": len(cands), "returned": len(picked),
                  "ms": round((time.perf_counter() - t0) * 1000, 1),
                  "moved_into_top_k": len({e.id for e in picked} - set(before[:k])),
                  "top_changed": bool(picked and before and picked[0].id != before[0])}
        if note:
            report["note"] = note
        return picked, report

    @staticmethod
    def _text(c: EvidenceChunk) -> str:
        sec = c.chunk.get("section") or ""
        return f"{sec}. {c.chunk['text']}" if sec else c.chunk["text"]
