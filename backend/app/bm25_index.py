"""In-memory BM25 over indexed chunks, rebuilt lazily from SQLite when the corpus changes.

Uses an inverted index (term -> postings), so a query only touches chunks that contain its terms instead
of looping over the whole corpus like rank_bm25 does. scores() exposes the rank_bm25 reference formula.
Search uses a positive IDF so matches remain available on small corpora.
"""
from __future__ import annotations

import math
import threading

import numpy as np

from .text_utils import tokenize, stem, STOPWORDS


def bm25_tokens(text: str) -> list[str]:
    out: list[str] = []
    for t in tokenize(text):
        if t in STOPWORDS:
            continue
        out.append(stem(t))
        if any(sep in t for sep in "-_."):  # also index parts of identifiers like iso-27001
            out.extend(stem(p) for p in t.replace("_", "-").replace(".", "-").split("-") if p and p not in STOPWORDS)
    return out


class BM25Index:
    K1, B, EPS = 1.5, 0.75, 0.25

    def __init__(self):
        self._lock = threading.Lock()
        self._version = None
        self._ids: list[str] = []
        self._docs: list[str] = []
        self._doc_arr = np.array([], dtype=object)
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._dl = np.array([])
        self._avgdl = 0.0
        self._idf: dict[str, float] = {}
        self._df: dict[str, int] = {}
        self._n = 0

    def ensure(self, version: str, chunks_loader) -> None:
        with self._lock:
            if version == self._version:
                return
            chunks = chunks_loader()
            self._ids = [c["id"] for c in chunks]
            self._docs = [c["document_id"] for c in chunks]
            self._doc_arr = np.array(self._docs, dtype=object)
            corpus = [bm25_tokens((c.get("section") or "") + " " + c["text"]) for c in chunks]
            self._n = len(corpus)
            self._dl = np.array([len(t) for t in corpus], dtype=float)
            self._avgdl = float(self._dl.mean()) if self._n else 0.0
            post: dict[str, tuple[list[int], list[int]]] = {}
            for i, toks in enumerate(corpus):
                counts: dict[str, int] = {}
                for t in toks:
                    counts[t] = counts.get(t, 0) + 1
                for t, f in counts.items():
                    p = post.setdefault(t, ([], []))
                    p[0].append(i)
                    p[1].append(f)
            self._postings = {t: (np.array(a, dtype=np.int64), np.array(b, dtype=float)) for t, (a, b) in post.items()}
            self._df = {t: len(v[0]) for t, v in self._postings.items()}
            # rank_bm25-compatible IDF
            raw = {t: math.log(self._n - df + 0.5) - math.log(df + 0.5) for t, df in self._df.items()}
            avg = sum(raw.values()) / len(raw) if raw else 0.0
            self._idf = {t: (v if v >= 0 else self.EPS * avg) for t, v in raw.items()}
            self._version = version

    def idf(self, term: str) -> float:
        """Normalised IDF in (0, 1]: 1.0 for a term absent from the corpus, small for
        terms that occur in most chunks. Used to weight query terms in sufficiency."""
        n = self._n
        if not n:
            return 1.0
        df = self._df.get(term, 0)
        return max(0.05, math.log((n + 1) / (df + 0.5)) / math.log((n + 1) / 0.5))

    def scores(self, query_tokens: list[str], *, positive_idf: bool = False) -> np.ndarray:
        s = np.zeros(self._n)
        for q in query_tokens:                      # repeated query terms count repeatedly (as in rank_bm25)
            p = self._postings.get(q)
            if p is None:
                continue
            idx, tf = p
            denom = tf + self.K1 * (1 - self.B + self.B * self._dl[idx] / (self._avgdl or 1.0))
            # The reference IDF is zero or negative for common terms on tiny
            # indexes. Positive BM25 IDF keeps exact hits searchable even with one row.
            weight = (math.log1p((self._n - len(idx) + 0.5) / (len(idx) + 0.5))
                      if positive_idf else self._idf[q])
            s[idx] += weight * (tf * (self.K1 + 1) / denom)
        return s

    def search(self, query: str, k: int, document_ids: set[str] | None = None) -> list[tuple[str, float]]:
        with self._lock:
            if not self._n:
                return []
            q = bm25_tokens(query)
            if not q:
                return []
            sc = self.scores(q, positive_idf=True)
            if document_ids:
                sc = np.where(np.isin(self._doc_arr, list(document_ids)), sc, 0.0)
            positive = np.flatnonzero(sc > 0)
            if positive.size == 0:
                return []
            top = positive[np.argsort(-sc[positive], kind="stable")[:k]]
            return [(self._ids[i], float(sc[i])) for i in top]
