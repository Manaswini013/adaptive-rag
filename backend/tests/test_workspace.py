"""v9 local recall, adaptive ratings, evidence conflict and optional explicit tool regressions."""

import json
import sqlite3

import httpx
import pytest
from fastapi.testclient import TestClient

from app import recall, tools
from app.db import Database
from app.main import create_app
from app.schemas import ChatRequest
from tests.conftest import make_settings

ATLAS = b"Atlas is a research station in Norway. Atlas opened in 2018. The office closes at 17:30 on weekdays."


def add(client, name="station.txt", data=ATLAS):
    res = client.post("/api/documents", files={"files": (name, data)}).json()["results"][0]
    assert res["ok"], res
    return res["document"]["id"]


def ask(client, q, **kw):
    res = client.post("/api/chat", json={"message": q, **kw})
    assert res.status_code == 200, res.text
    return res.json()


@pytest.fixture()
def api(tmp_path):
    cfg = make_settings(tmp_path / "db")
    with TestClient(create_app(cfg)) as c:
        yield c


def test_cross_chat_recall_is_opt_in_and_scoped(api):
    one = add(api)
    two = add(api, "other.txt", b"Osprey is an unrelated site in Europe. It opened in 1995.")
    res = ask(api, "What is Atlas?")
    mid = res["message_id"]
    assert not api.post("/api/memory/search", json={}).json()["items"]
    assert api.post(f"/api/messages/{mid}/memory", json={"saved": True}).is_success
    assert api.post("/api/memory/search", json={"query": "Atlas"}).json()["items"][0]["message_id"] == mid
    assert not api.post("/api/memory/search", json={"document_ids": [two]}).json()["items"]
    assert (
        api.post("/api/chat", json={"context_id": mid, "message": "And it?", "document_ids": [two]}).status_code
        == 409
    )
    assert (
        api.post("/api/chat", json={"context_id": mid, "message": "And it?", "mode": "web"}).status_code == 422
    )
    new = ask(api, "When did it open?", context_id=mid)
    assert new["conversation_id"] != res["conversation_id"]
    assert "2018" in new["answer"] and "1995" not in new["answer"]
    assert {c["document_id"] for c in new["citations"]} == {one}
    assert new["details"]["saved_context_id"] == mid
    assert api.delete("/api/conversations/" + res["conversation_id"]).is_success
    assert not api.post("/api/memory/search", json={}).json()["items"]


def test_context_persists_and_needs_no_generation(tmp_path, monkeypatch):
    cfg = make_settings(tmp_path / "db")
    with TestClient(create_app(cfg)) as c:
        did = add(c)
        mid = ask(c, "What is Atlas?")["message_id"]
        assert c.post(f"/api/messages/{mid}/memory", json={"saved": True}).is_success
    monkeypatch.setattr(httpx, "post", lambda *a, **k: pytest.fail("External request during local recall"))
    with TestClient(create_app(cfg)) as c:
        assert "2018" in ask(c, "When did it open?", context_id=mid)["answer"]
        assert "research station" in ask(c, "again", context_id=mid)["answer"]
        assert c.delete("/api/documents/" + did).is_success
        assert not c.post("/api/memory/search", json={}).json()["items"]
        add(c)
        assert c.post("/api/chat", json={"message": "again", "context_id": mid}).status_code == 409


def test_unpin_does_not_remove_chat(api):
    add(api)
    r = ask(api, "What is Atlas?")
    mid = r["message_id"]
    path = f"/api/messages/{mid}/memory"
    assert api.post(path, json={"saved": True}).is_success
    assert api.post(path, json={"saved": False}).is_success
    assert not api.post("/api/memory/search", json={}).json()["items"]
    assert len(api.get("/api/conversations/" + r["conversation_id"]).json()["messages"]) == 2


def test_rating_retrains_then_clear_and_scope_filter(api):
    one = add(api)
    q = "When does the office close?"
    r = ask(api, q)
    assert r["details"]["steps"][0]["stage"] == "vector"
    path = f"/api/messages/{r['message_id']}/feedback"
    assert api.post(path, json={"vote": "missed"}).is_success
    r = ask(api, q)
    assert r["details"]["features"]["feedback"]["widen"]
    assert r["details"]["steps"][0]["stage"] == "hybrid"
    assert "17:30" in r["answer"]
    assert "feedback" not in ask(api, q, document_ids=[one])["details"]["features"]
    assert api.post(path, json={"vote": "helpful"}).is_success
    changed = ask(api, q)
    assert changed["details"]["steps"][0]["stage"] == "vector"
    assert changed["details"]["features"]["feedback"]["neighbours"] == 1
    assert api.delete("/api/feedback").is_success
    assert "feedback" not in ask(api, q)["details"]["features"]


def test_calibration_uses_independent_examples_and_respects_floor(fresh_engine, monkeypatch):
    e = fresh_engine
    e.add_document("station.txt", ATLAS)
    q = "When does the office close?"
    vector = e.embed_query(q)
    monkeypatch.setattr(e, "embed_query", lambda _: vector)
    cid = e.new_conversation()
    for i, score in enumerate([0.63, 0.64, 0.76, 0.83]):
        payload = {
            "question": "office hours " + str(i),
            "question_type": "factual",
            "details": {
                "mode": "documents",
                "route": "direct",
                "sufficiency": {"score": score},
                "steps": [{"stage": "vector"}],
                "index_version": e.corpus_version(),
            },
        }
        mid = e.db.add_message(cid, "assistant", "test", payload)
        recall.rate(e, mid, "missed" if i < 2 else "helpful")
        rule = recall.policy(e, q, None, "factual")
        if i < 3:
            assert rule["threshold"] == e.settings.sufficiency_threshold
    assert rule["threshold"] == 0.65 and e.settings.sufficiency_threshold == 0.6
    assert e.answer(q)["details"]["sufficiency"]["threshold"] == 0.65
    assert not recall.policy(e, q, None, "comparative")
    assert e.answer("7. What is the ratio?")["details"]["route"] == "clarify"
    e.bump_version()
    assert not recall.policy(e, q, None, "factual")


@pytest.mark.parametrize(
    "question,statement,values",
    [
        ("What is the refund period?", "The refund period is ", ("14 days", "30 days")),
        ("Who is the project manager?", "Project manager: ", ("Priya", "Farah")),
        ("Is remote work allowed?", "Remote work is ", ("allowed", "not allowed")),
        ("What is the Orion launch date?", "The Orion launch date is ", ("5 July 2026", "6 July 2026")),
        ("What is the Atlas price?", "The Atlas price is ", ("INR 150", "INR 250")),
    ],
)
def test_both_sides_are_cited_before_generation(fresh_engine, monkeypatch, question, statement, values):
    e = fresh_engine
    monkeypatch.setattr(httpx, "post", lambda *a, **k: pytest.fail("Conflict must stay local"))
    docs = [
        e.add_document(f"v{i}.txt", (statement + v + ".").encode())["document"]["id"]
        for i, v in enumerate(values)
    ]
    result = e.answer(question)
    assert result["details"]["route"] == "source_conflict" and not result["abstained"]
    assert set(docs) == {c["document_id"] for c in result["citations"]}
    assert all(v in result["answer"] for v in values)
    assert "confidence" not in result["details"]
    single = e.answer(question, document_ids=docs[:1], local_only=True)
    assert single["details"]["route"] != "source_conflict"
    assert all(c["document_id"] == docs[0] for c in single["citations"])


@pytest.mark.parametrize(
    "other",
    [
        "The warranty is 12 months.",
        "The premium warranty is 3 years.",
        "The warranty in 2020 was 3 years.",
        "The warranty is 1 year.",
    ],
)
def test_avoid_false_conflicts(fresh_engine, other):
    fresh_engine.add_document("a.txt", b"The warranty is 1 year. The office is open.")
    fresh_engine.add_document("b.txt", other.encode())
    assert fresh_engine.answer("How long is the warranty?")["details"]["route"] != "source_conflict"


@pytest.mark.parametrize(
    "exp,result",
    [
        ("1000*(1-100/1000)^5", "590.49"),
        ("sqrt(169)+5", "18"),
        ("0.1 + 0.2", "0.3"),
        ("(100-20) × 2 ÷ 4", "40"),
    ],
)
def test_calculator(api, exp, result):
    res = ask(api, exp, mode="calculator")
    assert res["answer"] == "= " + result and not res["citations"]


@pytest.mark.parametrize("exp", ["2^10000", "1/0", "sqrt(-4)", "sqrt(4,9)", "x+3", "9^0.5", "2/", "2+" * 400])
def test_invalid_expressions_abstain(api, exp):
    assert ask(api, exp, mode="calculator")["abstained"]


def test_local_deep_search_preserves_gaps_and_citations(fresh_engine, monkeypatch):
    e = fresh_engine
    e.add_document("station.txt", ATLAS)
    monkeypatch.setattr(httpx, "post", lambda *a, **k: pytest.fail("Deep search must remain local"))
    req = ChatRequest(
        mode="research",
        message="When did Atlas open?\nWhen does the office close?\nWho is the mayor of Jupiter?",
    )
    res = tools.answer(e, req)
    assert all(s in res["answer"] for s in ["17:30", "2018", "[[1]]", "[[2]]", "Still unresolved"])
    assert len(res["missing_information"]) == 1 and len(res["citations"]) == 2
    assert len(res["details"]["steps"]) == 4
    limited = tools.answer(e, ChatRequest(mode="research", message="What is Atlas?\n" * 6))
    assert limited["abstained"]


@pytest.mark.parametrize("mode", ["web", "visual", "general"])
def test_retired_modes_do_not_create_a_chat(api, mode):
    before = api.get("/api/conversations").json()
    result = api.post("/api/chat", json={"mode": mode, "message": "Hi", "confirm_external": True})
    assert result.status_code == 422
    assert api.get("/api/conversations").json() == before


def test_context_rejects_changed_chunk(api, tmp_path):
    add(api)
    answer = ask(api, "What is Atlas?")
    mid = answer["message_id"]
    assert api.post(f"/api/messages/{mid}/memory", json={"saved": True}).is_success
    db = Database(make_settings(tmp_path / "db").sqlite_path)
    try:
        db.execute(
            "UPDATE chunks SET text=? WHERE id=?", ("Different passage.", answer["citations"][0]["chunk_id"])
        )
    finally:
        db.close()
    assert api.post("/api/memory/search", json={}).json()["items"] == []
    assert api.post("/api/chat", json={"message": "again", "context_id": mid}).status_code == 409


def test_existing_conversation_survives_upgrade(tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript("""
        CREATE TABLE conversations (id TEXT PRIMARY KEY, title TEXT, created_at REAL, updated_at REAL);
        CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            role TEXT NOT NULL, content TEXT NOT NULL, payload TEXT, created_at REAL);
        INSERT INTO conversations VALUES ('abc', 'My chat', 0, 1);
        INSERT INTO messages VALUES (7, 'abc', 'user', 'What is Atlas?', NULL, 1);
    """)
    old.close()
    db = Database(path)
    try:
        assert db.one("SELECT content FROM messages WHERE id=7")["content"] == "What is Atlas?"
        assert db.add_message("abc", "assistant", "New answer") == 8
        assert not db.query("SELECT * FROM saved_contexts")
        assert not db.query("SELECT * FROM retrieval_votes")
    finally:
        db.close()


def test_no_conflict_between_two_examples_in_one_source(fresh_engine):
    fresh_engine.add_document("cases.txt", b"The warranty is 1 year. The warranty is 2 years.")
    fresh_engine.add_document("standard.txt", b"The warranty is 1 year.")
    assert fresh_engine.answer("How long is the warranty?")["details"]["route"] != "source_conflict"


def test_oversized_message_id_is_invalid(api):
    assert api.post("/api/messages/999999999999999999999/memory", json={"saved": True}).status_code == 422
