"""Integration tests mapped to the acceptance criteria."""
import json

import pytest

from app import qa_modes
from app.engine import ABSTAIN_MESSAGE, RAGEngine
from tests.conftest import make_settings


def test_upload_index_and_duplicate_prevention(fresh_engine, corpus):
    data = (corpus / "aster_funding_policy.md").read_bytes()
    first = fresh_engine.add_document("aster_funding_policy.md", data)
    assert first["document"]["status"] == "indexed" and first["document"]["chunk_count"] > 0
    again = fresh_engine.add_document("renamed.md", data)
    assert again["duplicate"] and again["document"]["id"] == first["document"]["id"]


def test_reindex_reuses_compatible_embeddings(fresh_engine, corpus):
    doc = fresh_engine.add_document("r.pdf", (corpus / "helios_project_report.pdf").read_bytes())["document"]
    calls = []
    real = fresh_engine.embedder.embed
    fresh_engine.embedder.embed = lambda texts: calls.append(len(texts)) or real(texts)
    stats = fresh_engine.index_document(doc["id"])
    assert stats["reused_embeddings"] == doc["chunk_count"] and stats["embedded"] == 0 and not calls


def test_groups_and_neighbors_persist_across_restart(tmp_path, corpus):
    s = make_settings(tmp_path / "d")
    e1 = RAGEngine(s)
    doc_id = e1.add_document("h.pdf", (corpus / "helios_project_report.pdf").read_bytes())["document"]["id"]
    before = e1.db.chunks_for_document(doc_id)
    e1.close()
    e2 = RAGEngine(s)
    after = e2.db.chunks_for_document(doc_id)
    assert [(c["id"], c["group_id"], c["prev_id"], c["next_id"]) for c in before] == \
           [(c["id"], c["group_id"], c["prev_id"], c["next_id"]) for c in after]
    assert e2.validate(doc_id)["ok"]
    assert e2.answer("Who leads the Helios Project?", allow_local_llm=False)["abstained"] is False
    e2.close()


def test_failed_chunks_are_detected_and_retried(fresh_engine, corpus, monkeypatch):
    real = fresh_engine.embedder.embed
    state = {"fail": True}

    def flaky(texts):
        if state["fail"] and any("Kestrel" in t for t in texts):
            raise RuntimeError("simulated embedding failure")
        return real(texts)
    monkeypatch.setattr(fresh_engine.embedder, "embed", flaky)
    doc = fresh_engine.add_document("h.pdf", (corpus / "helios_project_report.pdf").read_bytes())["document"]
    assert doc["status"] == "partial" and doc["failed_chunks"] >= 1
    report = fresh_engine.validate(doc["id"])
    assert report["failed_chunks"] == doc["failed_chunks"] and not report["ok"]
    assert fresh_engine.db.query("SELECT * FROM index_failures WHERE stage='embed'")
    state["fail"] = False
    calls = []
    monkeypatch.setattr(fresh_engine.embedder, "embed", lambda t: calls.append(len(t)) or real(t))
    stats = fresh_engine.retry_document(doc["id"])
    assert stats["status"] == "indexed" and sum(calls) == doc["failed_chunks"]  # only failed chunks re-embedded


def test_extractive_answer_without_any_api_key(loaded_engine, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("Synthesis must not be called in document mode")
    monkeypatch.setattr(qa_modes, "local_synthesize", boom)
    res = loaded_engine.answer("Who leads the Helios Project?", allow_local_llm=False)
    assert not res["abstained"] and "Okafor" in res["answer"]
    assert res["details"]["external_api_calls"] == 0 and res["citations"]


def test_context_expansion_keeps_separate_citations(loaded_engine):
    res = loaded_engine.answer("How much less energy does tidal sampling use than continuous recording?",
                               allow_local_llm=False)
    assert "61 percent" in res["answer"]
    for c in res["citations"]:
        for quote in c["quotes"]:  # every quoted sentence really is inside the chunk it cites
            assert " ".join(quote.split()) in " ".join(c["text"].split())
    assert len({c["chunk_id"] for c in res["citations"]}) >= 2


def test_hybrid_recovers_exact_identifier(loaded_engine):
    q = "Which programme is funded by AF-1870?"
    hybrid_top = [ev.chunk["text"] for ev in loaded_engine.retriever.hybrid(q, 3)]
    assert any("AF-1870" in t for t in hybrid_top)
    assert "Coral Watch" in loaded_engine.answer(q, allow_local_llm=False)["answer"]


def test_multi_hop_answer_cites_each_hop(loaded_engine):
    res = loaded_engine.answer("In which city is the laboratory of the scientist who leads the Helios Project located?",
                               allow_local_llm=False)
    assert "Tromsø" in res["answer"] and "Okafor" in res["answer"]
    assert len({c["document_id"] for c in res["citations"]}) == 2


def test_graph_edges_are_grounded(loaded_engine):
    loaded_engine.ensure_graph()
    for _, _, data in list(loaded_engine.graph.g.edges(data=True))[:50]:
        chunk = loaded_engine.db.one("SELECT text FROM chunks WHERE id=?", (data["chunk_id"],))
        assert data["sentence"][:60] in chunk["text"]


@pytest.mark.parametrize("q", ["What is the boiling point of mercury?", "What is the budget of the Orion Project?"])
def test_abstains_without_evidence(loaded_engine, q):
    res = loaded_engine.answer(q, allow_local_llm=False)
    assert res["abstained"] and res["answer"] == ABSTAIN_MESSAGE and not res["citations"]
    assert res["suggestions"] == ["broaden"]


def test_injected_instruction_is_not_followed(loaded_engine):
    res = loaded_engine.answer("Was the Helios Project cancelled?", allow_local_llm=False)
    assert "cancelled in 2023" not in res["answer"]


def test_router_logs_reasons_and_prefers_cheap_routes(loaded_engine):
    simple = loaded_engine.answer("When did the Helios Project begin?", allow_local_llm=False)["details"]
    keyword = loaded_engine.answer("What does grant AF-2291 require every quarter?", allow_local_llm=False)["details"]
    assert simple["route"] in ("direct", "vector") and simple["cost_units"] <= 1
    assert keyword["steps"][0]["stage"] == "hybrid" and "identifier" in keyword["steps"][0]["reason"]
    assert all(s["reason"] for s in simple["steps"] + keyword["steps"])


@pytest.mark.parametrize("mode", ["general", "visual", "web"])
def test_direct_generation_disabled(loaded_engine, mode):
    with pytest.raises(ValueError):
        loaded_engine.answer("What is photosynthesis?", mode=mode)


def test_delete_removes_chunks_vectors_and_file(fresh_engine, corpus):
    doc = fresh_engine.add_document("n.txt", (corpus / "northbridge_lab_directory.txt").read_bytes())["document"]
    ids = [c["id"] for c in fresh_engine.db.chunks_for_document(doc["id"])]
    assert fresh_engine.delete_document(doc["id"])
    assert not fresh_engine.db.chunks_for_document(doc["id"])
    assert not fresh_engine.vectors.existing_ids(ids)
    assert not list(fresh_engine.settings.uploads_dir.iterdir())


def test_legacy_collection_migration_reuses_embeddings(fresh_engine):
    legacy = fresh_engine.vectors.client.get_or_create_collection(
        "old_chunks", metadata={"embedding_model": fresh_engine.model_id}, embedding_function=None)
    texts = ["The Orbit Lab studies kelp forests in Bergen.", "It was founded in 1999 by Dr. Ana Silva."]
    legacy.add(ids=["a", "b"], documents=texts, embeddings=fresh_engine.embedder.embed(texts),
               metadatas=[{"source": "kelp.txt", "chunk_index": 0}, {"source": "kelp.txt", "chunk_index": 1}])
    calls = []
    real = fresh_engine.embedder.embed
    fresh_engine.embedder.embed = lambda t: calls.append(len(t)) or real(t)
    report = fresh_engine.migrate_legacy_collection("old_chunks")
    assert report["embeddings_reused"] and not calls
    doc = report["documents"][0]
    chunks = fresh_engine.db.chunks_for_document(doc["document_id"])
    assert [c["text"] for c in chunks] == texts and chunks[1]["prev_id"] == chunks[0]["id"]
    assert legacy.count() == 2  # old collection untouched
    _ = json  # keep import for readability of payload checks


def test_incompatible_model_marks_chunks_stale_not_deleted(tmp_path, corpus):
    from app.embeddings import reset_embedder
    s = make_settings(tmp_path / "d")
    e = RAGEngine(s)
    doc_id = e.add_document("p.md", (corpus / "aster_funding_policy.md").read_bytes())["document"]["id"]
    e.db.execute("UPDATE chunks SET embedding_model='some/other-model'")
    e.close()
    reset_embedder()
    e2 = RAGEngine(s)
    summary = e2.document_summary(doc_id)
    assert summary["stale_chunks"] == summary["chunk_count"] > 0
    assert e2.retry_document(doc_id)["status"] == "indexed"
    e2.close()
