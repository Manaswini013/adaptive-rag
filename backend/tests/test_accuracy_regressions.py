"""Hard negatives, failure recovery, grounding and repeatable retrieval checks."""
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from app.bm25_index import BM25Index
from app.embeddings import FALLBACK_MODEL_ID, get_embedder
from app.numeric import calculate, explicit_change
from app.text_utils import tokenize
from app.verify import verify_answer
from eval.check_retrieval import check
from eval.run_experiments import EVAL_DIR, evaluate_question, load_dataset


def test_challenge_set_with_distractors(fresh_engine):
    failed = [c for c in check(fresh_engine) if not c["correct"]]
    assert not failed, failed


@pytest.mark.parametrize("item", load_dataset(EVAL_DIR / "dataset.jsonl"), ids=lambda x: x["id"])
def test_adaptive_cited_answers(loaded_engine, item):
    row = evaluate_question(loaded_engine, item, None)
    assert row["correct"] and not row["false_answer"], row
    if item["answerable"]:
        assert row["unsupported_claim_rate"] == 0
        assert row["citation_coverage"] == 1
        assert row["recall_at_k"] == 1


def test_multi_hop_drops_unrelated_city(loaded_engine):
    q = "In which city is the laboratory of the scientist who leads the Helios Project located?"
    r = loaded_engine.answer(q)
    assert "Darwin" not in r["answer"] and "Tromsø" in r["answer"]
    assert "Mira Okafor" in r["answer"] and "Northbridge Marine Laboratory" in r["answer"]


def test_missing_cell_in_exact_row_is_not_inferred(fresh_engine):
    fresh_engine.add_document("log.csv", b"Ticket,Amount,Location\nAX-1,234,Bin-9\nAX-2,,Bin-8\nAX-3,0,Bin-7")
    q = "What is the amount for ticket "
    assert fresh_engine.answer(q + "AX-2?")["abstained"]
    assert "Amount: 0" in fresh_engine.answer(q + "AX-3?")["answer"]
    assert fresh_engine.answer(q + "AX-10?")["abstained"]


def test_unknown_quoted_phrase_and_lower_case_subject(fresh_engine):
    fresh_engine.add_document("office.txt", b"The Juniper Office has 42 employees. The Cedar Office is located in Surat.")
    for q in ['Where is the "Pine Office"?', "how many employees does the cedar office have?"]:
        assert fresh_engine.answer(q)["abstained"]


def test_no_partial_when_disabled(fresh_engine):
    fresh_engine.settings.partial_answers = False
    fresh_engine.add_document("costs.txt", b"The annual budget is 4500 euros.")
    r = fresh_engine.answer("What is the annual budget, and what is the director's email address?")
    assert r["abstained"] and r["missing_information"] and not r["citations"]


def test_no_singleton_bm25_blind_spot():
    idx = BM25Index()
    idx.ensure("1", lambda: [{"id": "one", "document_id": "d", "text": "Claim AC-290 expires on Monday."}])
    assert idx.search("AC-290", 1)[0][0] == "one"
    assert not idx.search("AC-290", 1, {"other"})


def test_unicode_dashes_and_accents():
    assert tokenize("Zürich RX‑21") == tokenize("Zu\u0308rich rx-21")
    assert tokenize("फ़ाइल 東京")[-1] == "東京"


def test_keyword_fallback_survives_vector_outage(fresh_engine, monkeypatch):
    fresh_engine.add_document("claims.txt", b"Claim AC-290 expires on Monday.")
    def offline(*args):
        raise RuntimeError("temporary outage")
    monkeypatch.setattr(fresh_engine.vectors, "query", offline)
    r = fresh_engine.answer("When does claim AC-290 expire?")
    assert "Monday" in r["answer"] and "keyword" in r["details"]["rerank"]["note"]


def test_retry_repairs_a_missing_vector(fresh_engine):
    e = fresh_engine
    doc = e.add_document("ledger.txt", b"The harbor closes at 5 pm.")["document"]
    ids = [c["id"] for c in e.db.chunks_for_document(doc["id"])]
    e.vectors.delete_ids(ids)
    assert e.retry_document(doc["id"])["embedded"] == 1
    assert e.validate(doc["id"])["ok"]


def test_concurrent_uploads_have_one_stored_copy(fresh_engine):
    def put(i):
        return fresh_engine.add_document(f"{i}.txt", b"Identical content across requests.", defer=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(put, range(8)))
    assert sum(not x["duplicate"] for x in rows) == 1
    assert len(fresh_engine.list_documents()) == 1


def test_model_cache_respects_fallback_setting(monkeypatch):
    def unavailable(name):
        raise OSError("model absent")
    monkeypatch.setattr("app.embeddings.SentenceTransformerEmbedder", unavailable)
    assert get_embedder("first", True).model_id == FALLBACK_MODEL_ID
    with pytest.raises(RuntimeError):
        get_embedder("first", False)


def test_citation_binding_and_precise_numbers():
    evidence = ["Revenue was 12345671 euros.", "Revenue was 75 euros."]
    assert not verify_answer("Revenue was 12345672 euros. [[1]]", evidence).text
    assert not verify_answer("Revenue was 75 euros. [[1]]", evidence).text
    assert not verify_answer("999 [[1]]", evidence).text
    assert verify_answer("Revenue was 75 euros. [[2]]", evidence).grounding == 1


def test_change_requires_matching_units_and_direction():
    q = "How much did the fee drop?"
    for text in ["The fee rose from 4 euros to 9 euros.", "The fee fell from 9 euros to 4 dollars.",
                 "The fee changed from 9 to 4."]:
        assert explicit_change(q, [{"text": text}]) is None
    assert "5 EUR" in explicit_change(q, [{"text": "The fee fell from 9 euros to 4 euros."}])


def test_calculation_never_borrows_similar_identifier():
    rows = [{"text": "Revenue was 100 in Q10.", "chunk_ids": ["a"]},
            {"text": "Revenue was 70 in Q2.", "chunk_ids": ["b"]}]
    assert not calculate("difference", "Difference in revenue between Q1 and Q2?", rows).ok


def test_document_mode_is_private_by_default(fresh_engine, monkeypatch):
    requests = []
    monkeypatch.setattr(httpx, "post", lambda *a, **k: requests.append(a))
    fresh_engine.add_document("log.txt", b"The office closes at 17:30 on weekdays.")
    assert "17:30" in fresh_engine.answer("When does the office close?")["answer"]
    assert not requests


@pytest.mark.parametrize("reply", ["The office closes at 14:00 [[1]].", "17:30 [[99]]", "INSUFFICIENT"])
def test_opt_in_model_cannot_replace_unsupported_data(fresh_engine, monkeypatch, reply):
    fresh_engine.settings.local_llm_model = "local:test"
    calls = []
    def respond(url, **kw):
        calls.append(url)
        return httpx.Response(200, json={"response": reply}, request=httpx.Request("POST", url))
    monkeypatch.setattr("app.qa_modes.local_llm_available", lambda s: True)
    monkeypatch.setattr(httpx, "post", respond)
    fresh_engine.add_document("log.txt", b"The office closes at 17:30 on weekdays.")
    r = fresh_engine.answer("When does the office close?")
    assert len(calls) == 1 and r["details"]["external_api_calls"] == 0
    assert "17:30" in r["answer"] and r["details"]["answer_type"] == "extractive"
