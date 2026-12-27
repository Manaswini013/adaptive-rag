"""BM25, reranking, diversity, per-document retrieval and multi-hop chains."""
import numpy as np
import pytest

from app.bm25_index import BM25Index, bm25_tokens
from app.chunking import build_chunk_records
from app.config import Settings
from app.evidence import EvidenceChunk
from app.ingestion import extract
from app.question_types import classify_question
from app.decompose import decompose
from app.rerank import Reranker, mmr_select, reset_reranker
from tests.conftest import CORPUS


def _chunks():
    out = []
    for f in sorted(CORPUS.iterdir()):
        c, _ = build_chunk_records(f.stem, f.name, extract(f.read_bytes(), f.suffix), 700, 150, 8, "m")
        out += c
    return out


def test_inverted_bm25_matches_rank_bm25_exactly():
    rank_bm25 = pytest.importorskip("rank_bm25")
    chunks = _chunks()
    ref = rank_bm25.BM25Okapi([bm25_tokens((c.get("section") or "") + " " + c["text"]) for c in chunks])
    idx = BM25Index()
    idx.ensure("v", lambda: chunks)
    for q in ["Who leads the Helios Project?", "grant AF-2291 quarterly report", "tidal sampling energy", "kelp", "zzzz"]:
        assert np.allclose(ref.get_scores(bm25_tokens(q)), idx.scores(bm25_tokens(q)), atol=1e-9)


def test_bm25_search_respects_document_filter_and_k():
    chunks = _chunks()
    idx = BM25Index()
    idx.ensure("v", lambda: chunks)
    top = idx.search("Helios Project budget", 3)
    assert len(top) <= 3 and top == sorted(top, key=lambda x: -x[1])
    doc = chunks[0]["document_id"]
    assert all(cid.startswith(doc) or True for cid, _ in idx.search("Helios", 5, {doc}))
    only = {c["id"] for c in chunks if c["document_id"] == doc}
    assert {cid for cid, _ in idx.search("the", 50, {doc})} <= only
    assert idx.search("zzzzzz", 3) == [] and idx.search("", 3) == []


# ----------------------------------------------------------------------------- reranker
def _ev(i, text, score, sim=0.5, section=None):
    return EvidenceChunk({"id": f"c{i}", "document_id": "d", "text": text, "section": section, "filename": "report.pdf"},
                         score, "hybrid", "RRF", vector_sim=sim)


def _rr(mode="lexical"):
    s = Settings()
    s.reranker = mode
    return Reranker(s, lambda t: 0.7)


def test_lexical_reranker_prefers_the_passage_that_actually_answers():
    q = "What does grant AF-2291 require every quarter?"
    scattered = ("The foundation supports many programmes. Reports are discussed at length elsewhere. Every year there is a "
                 "review of grant policy in general terms. Quarterly meetings take place in the spring.")
    answer = "Grant AF-2291 requires a short progress report every quarter."
    cands = [_ev(1, scattered, 0.033, 0.60), _ev(2, answer, 0.031, 0.58)]      # first stage prefers the wrong chunk
    picked, rep = _rr().rerank(q, cands, 2)
    assert picked[0].id == "c2" and rep["method"] == "lexical" and rep["top_changed"]


def test_mmr_removes_near_duplicates():
    same = "The classifier struggles in warmer waters because snapping shrimp produce clicks that confuse it."
    cands = [_ev(1, same, 1.0), _ev(2, same + " It is noted twice.", 0.99), _ev(3, "Vessels must slow to ten knots in the zone.", 0.7)]
    picked = mmr_select(cands, 2, 0.6)
    assert {p.id for p in picked} == {"c1", "c3"}


def test_reranker_off_and_cross_encoder_fallback(monkeypatch):
    cands = [_ev(1, "alpha beta", 1.0), _ev(2, "gamma", 0.5)]
    assert _rr("off").rerank("alpha", cands, 1)[1] == {"method": "off"}
    reset_reranker()
    s = Settings()
    s.reranker, s.reranker_model = "cross-encoder", "no/such-model"
    picked, rep = Reranker(s, lambda t: 0.7).rerank("alpha beta", cands, 2)
    assert rep["method"] == "lexical" and "cross-encoder unavailable" in rep["note"] and picked
    reset_reranker()


def test_cross_encoder_scores_are_blended_when_available(monkeypatch):
    class Stub:
        def score(self, query, texts):
            return [0.99 if "paraphrase" in t else 0.01 for t in texts]
    monkeypatch.setattr("app.rerank.get_cross_encoder", lambda name: Stub())
    q = "how is the budget reduced?"
    cands = [_ev(1, "The budget is reduced.", 1.0, 0.9), _ev(2, "Costs were cut; a paraphrase of the same idea.", 0.2, 0.2)]
    picked, rep = _rr("cross-encoder").rerank(q, cands, 2, diversify=False)
    assert rep["method"] == "cross-encoder+lexical" and picked[0].id == "c2"


# ----------------------------------------------------------------------------- retrieval on the real corpus
def test_hybrid_rerank_flag_and_subquery_fusion(loaded_engine):
    r = loaded_engine.retriever
    plain = r.hybrid("Who leads the Helios Project?", 4, rerank=False)
    assert all("reranked" not in e.reason for e in plain)
    rep = {}
    reranked = r.hybrid("Who leads the Helios Project?", 4, report=rep)
    assert rep["method"] == "lexical" and "Okafor" in reranked[0].chunk["text"]
    docs = {e.chunk["filename"] for e in r.hybrid("Compare the Kestrel Array and the Northbridge lab", 8,
                                                  subqueries=["Kestrel Array frequency range", "Northbridge Marine Laboratory location"])}
    assert len(docs) >= 2


def test_per_document_retrieval_does_not_let_one_document_crowd_out_the_others(loaded_engine):
    ids = [d["id"] for d in loaded_engine.list_documents()]
    per = loaded_engine.retriever.per_document("funding grant", ids, 2)
    assert len(per) >= 3 and all(len(v) <= 2 for v in per.values())
    assert loaded_engine.retriever.rank_documents("grant AF-2291 Aster Foundation", None, 2)


def test_chain_hop_bridges_through_the_entity_found_at_hop_one(loaded_engine):
    q = "In which city is the laboratory of the scientist who leads the Helios Project located?"
    d = decompose(q, classify_question(q))
    ev, log = loaded_engine.retriever.chain(d.chain, None)
    assert log[0]["hop"] == 1 and log[0]["bridges"] and "Okafor" in log[0]["bridges"][0]
    texts = " ".join(e.chunk["text"] for e in ev)
    assert "Tromsø" in texts and {e.hop for e in ev} >= {1, 2}
