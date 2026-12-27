"""Local Ollama contract tests. A loopback server stands in for the user's installed model."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import ollama_fallback
from app.main import create_app
from tests.conftest import make_settings
from tests.test_workspace import add, ask
from tests.test_passages import pdf_bytes

MODEL = "qwen2.5:3b"
QUESTION = "What is the capital of Japan?"
REPLY = "Tokyo is the capital of Japan."


@pytest.fixture()
def stub():
    config = SimpleNamespace(models=[{"name": MODEL}], reply={"response": REPLY, "done": True},
                             status=200, calls=[], tags=0)

    class Handler(BaseHTTPRequestHandler):
        def send(self, data, status=200):
            body = data if isinstance(data, bytes) else json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            assert self.path == "/api/tags"
            config.tags += 1
            self.send({"models": config.models})

        def do_POST(self):
            assert self.path == "/api/generate"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            config.calls.append(body)
            if "system" not in body:
                self.send({"response": "INSUFFICIENT", "done": True})
            else:
                self.send(config.reply, config.status)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        config.url = "http://127.0.0.1:" + str(server.server_port)
        worker = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        try:
            yield config
        finally:
            server.shutdown()
            worker.join(2)


@pytest.fixture()
def local(tmp_path, stub):
    settings = make_settings(tmp_path / "db")
    settings.local_llm_model = MODEL
    settings.local_llm_url = stub.url
    settings.ollama_fallback = True
    with TestClient(create_app(settings)) as client:
        yield client


def decide(client, missed, action, status=200, **overrides):
    choice = {"conversation_id": missed["conversation_id"], "offer_id": missed["details"]["ollama_offer"]["id"],
              "action": action}
    choice.update(overrides)
    response = client.post(f"/api/messages/{missed['message_id']}/fallback", json=choice)
    assert response.status_code == status, response.text
    return response.json()


def confirm(client, question):
    missed = ask(client, question)
    return decide(client, missed, "use_ollama")


def test_local_only_after_pdf_miss(local, stub):
    assert local.get("/api/health").json()["ollama_fallback"]
    uid = add(local, "internal.pdf", pdf_bytes(["Atlas is a research station in Norway. Atlas opened in 2018."]))
    earlier = ask(local, "What is Atlas?", document_ids=[uid])
    assert earlier["citations"] and not earlier["general_knowledge"]
    assert not any("system" in p for p in stub.calls)
    stub.calls.clear()
    missed = ask(local, QUESTION, document_ids=[uid], conversation_id=earlier["conversation_id"])
    assert missed["abstained"] and missed["details"]["ollama_offer"]["model"] == MODEL
    assert not stub.calls and not missed["general_knowledge"]
    res = decide(local, missed, "use_ollama")
    assert res["message_id"] == missed["message_id"] and res["details"]["ollama_confirmed"]
    assert "ollama_offer" not in res["details"]
    decide(local, missed, "use_ollama", status=409)
    assert res["general_knowledge"] and res["answer"] == REPLY and "answer_label" not in res["details"]
    assert not res["abstained"] and not res["citations"] and not res["missing_information"]
    d = res["details"]
    assert d["document_abstained"] and d["route"] == "ollama_fallback" and d["mode"] == "general"
    assert d["external_api_calls"] == 0 and d["model"] == MODEL and d["verification"]["grounding"] is None
    assert "confidence" not in d and "study_state" not in d
    assert len(stub.calls) == 1 and stub.calls[0]["prompt"] == QUESTION
    assert "Atlas" not in str(stub.calls) and "internal.pdf" not in str(stub.calls)
    assert stub.calls[0]["model"] == MODEL and stub.calls[0]["stream"] is False
    last = local.get("/api/conversations/" + res["conversation_id"]).json()["messages"][-1]
    assert last["payload"]["general_knowledge"] and last["content"] == res["answer"]
    assert local.post(f"/api/messages/{res['message_id']}/memory", json={"saved": True}).status_code == 409
    assert local.post(f"/api/messages/{res['message_id']}/feedback", json={"vote": "helpful"}).status_code == 409
    assert local.get("/api/metrics").json()["routes"]["ollama_fallback"]["count"] == 1


def test_empty_library_and_prompt_switch(local, stub):
    strict = ask(local, QUESTION, allow_ollama_fallback=False)
    assert strict["abstained"] and not stub.calls
    assert "ollama_offer" not in strict["details"]
    offered = ask(local, QUESTION)
    assert not offered["general_knowledge"] and stub.tags == 0 and not stub.calls
    assert decide(local, offered, "use_ollama")["general_knowledge"]
    assert ask(local, QUESTION, document_ids=["gone"])["abstained"]
    assert len(stub.calls) == 1


def test_protect_source_only_cases_and_other_modes(local, stub):
    uid = add(local)
    for q in ["What is the ratio?", "7. What is the ratio?", "What does it mean?", "How does this work?",
              "According to the PDF, what is the capital of Japan?", "Explain the solar system on page 52.",
              "Cite the source for the formula for kinetic energy.", "From station.txt, explain photosynthesis.",
              "Based on the uploaded documents only, who invented radio?", "Summarize missing.pdf.",
              "What is on slide 18?", "Which is the second one?", "What is the answer in chapter 2?"]:
        r = ask(local, q, document_ids=[uid])
        assert not r["general_knowledge"] and not r["details"].get("ollama_offer"), q
        if "ratio?" in q:
            assert r["details"]["route"] == "clarify"
    assert not ask(local, QUESTION, mode="research")["general_knowledge"]
    assert not ask(local, "3*12", mode="calculator")["general_knowledge"]
    assert not any("system" in c for c in stub.calls)


def test_contexts_and_document_evaluation_are_strict(fresh_engine, stub):
    e = fresh_engine
    e.settings.local_llm_model = MODEL
    e.settings.local_llm_url = stub.url
    e.settings.ollama_fallback = True
    e.add_document("manual.txt", b"An apple is a fruit. Apples grow on trees.")
    for options in [{"allow_local_llm": False}, {"forced": "hybrid"}, {"return_context": True},
                    {"local_only": True}, {"allow_ollama_fallback": False}]:
        res = e.answer(QUESTION, **options)
        assert res["abstained"] and "ollama_offer" not in res["details"]
    e.settings.ollama_fallback = False
    assert e.answer(QUESTION)["abstained"]
    assert not stub.calls


def test_scope_not_ready(fresh_engine, stub):
    e = fresh_engine
    e.settings.local_llm_model = MODEL
    e.settings.local_llm_url = stub.url
    e.settings.ollama_fallback = True
    doc = e.add_document("file.txt", b"This report is still being processed.", defer=True)
    assert e.answer(QUESTION, document_ids=[doc["document"]["id"]])["abstained"]
    assert not stub.calls


def test_no_false_sources_or_silent_cloud_fallback(local, stub):
    add(local)
    for bad in [{"response": "Tokyo [[1]]"}, {"response": "According to your document, Tokyo."},
                {"response": ""}, {"response": "INSUFFICIENT."}, {"response": "Tokyo", "done_reason": "length"},
                {"response": 9}, {"error": "unavailable"}, b"not-json"]:
        stub.reply = bad
        r = confirm(local, QUESTION)
        assert r["abstained"] and not r["general_knowledge"] and not r["citations"]
        assert r["details"]["ollama_fallback_error"] == "invalid_output"
    stub.status = 503
    assert confirm(local, QUESTION)["details"]["ollama_fallback_error"] == "unavailable"
    before = len(stub.calls)
    for models, error in [([], "missing_model"), ([{"name": MODEL, "remote_host": "remote"}], "remote_model")]:
        stub.models = models
        r = confirm(local, QUESTION)
        assert r["abstained"] and r["details"]["ollama_fallback_error"] == error
    assert len(stub.calls) == before


def test_config_never_enables_remote_or_cloud_models(tmp_path):
    cfg = make_settings(tmp_path)
    cfg.ollama_fallback = True
    cfg.local_llm_url = "http://localhost:11434"
    for model in ("", "example:cloud", "example:5b-cloud"):
        cfg.local_llm_model = model
        assert not ollama_fallback.enabled(cfg)
    cfg.local_llm_model = MODEL
    assert ollama_fallback.enabled(cfg)
    for url in ("http://somewhere.invalid", "http://localhost:bad", "http://localhost@somewhere.invalid"):
        cfg.local_llm_url = url
        assert not ollama_fallback.enabled(cfg)


def test_saved_context_and_disagreement_never_use_general_answer(local, stub):
    add(local)
    mid = ask(local, "What is Atlas?")["message_id"]
    assert local.post(f"/api/messages/{mid}/memory", json={"saved": True}).is_success
    res = ask(local, QUESTION, context_id=mid)
    assert not res["general_knowledge"] and res["details"]["saved_context_id"] == mid
    add(local, "first.txt", b"The refund period is 14 days.")
    add(local, "second.txt", b"The refund period is 30 days.")
    res = ask(local, "What is the refund period?")
    assert res["details"]["route"] == "source_conflict" and len(res["citations"]) == 2
    assert not any("system" in c for c in stub.calls)


def test_local_miss_never_contacts_generation_before_approval(fresh_engine, stub):
    cfg = fresh_engine.settings
    cfg.local_llm_model = MODEL
    cfg.local_llm_url = stub.url
    cfg.ollama_fallback = True
    fresh_engine.add_document("apple.txt", b"Apple trees grow fruit in autumn.")
    r = fresh_engine.answer(QUESTION)
    assert r["details"]["ollama_offer"] and r["abstained"] and not stub.calls
    assert r["details"]["external_api_calls"] == 0

    assert not stub.calls


def test_timeout_keeps_original_abstention(local, monkeypatch):
    import httpx

    def timeout(*args):
        raise httpx.ReadTimeout("simulation")

    monkeypatch.setattr(ollama_fallback, "_generate", timeout)
    first = ask(local, QUESTION, allow_ollama_fallback=False)
    result = confirm(local, QUESTION)
    assert result["answer"] == first["answer"] and result["abstained"]
    assert result["details"]["ollama_fallback_error"] == "timeout"
    assert result["details"]["external_api_calls"] == 0


def test_cancel_closes_one_offer_without_loading_a_model(local, stub):
    add(local)
    pending = ask(local, QUESTION)
    result = decide(local, pending, "cancel")
    assert result["answer"] == pending["answer"] and result["abstained"]
    assert "ollama_offer" not in result["details"]
    decide(local, pending, "use_ollama", status=409)
    stored = local.get("/api/conversations/" + pending["conversation_id"]).json()["messages"]
    assert len(stored) == 2 and "ollama_offer" not in stored[-1]["payload"]["details"]
    assert local.get("/api/metrics").json()["queries"] == 1
    next_turn = ask(local, QUESTION, conversation_id=pending["conversation_id"])
    assert next_turn["details"]["ollama_offer"] != pending["details"]["ollama_offer"]
    assert not stub.calls and not stub.tags


def test_search_again_never_generates_and_preserves_scope(local, stub, monkeypatch):
    from app.engine import RAGEngine
    uid = add(local)
    add(local, "excluded.txt", b"Tokyo is the capital of Japan.")
    missed = ask(local, QUESTION, document_ids=[uid])
    original = RAGEngine.answer
    calls = []
    def track(self, question, **kw):
        calls.append((question, kw))
        return original(self, question, **kw)
    monkeypatch.setattr(RAGEngine, "answer", track)
    result = decide(local, missed, "search_again")
    assert calls == [(QUESTION, dict(document_ids=[uid], broaden=True, local_only=True,
                                    allow_local_llm=False, allow_ollama_fallback=False))]
    assert result["details"]["broadened"] and result["abstained"] and not result["citations"]
    assert result["details"]["ollama_offer"] != missed["details"]["ollama_offer"]
    assert not stub.calls and stub.tags == 0
    decide(local, missed, "use_ollama", status=409)
    assert decide(local, result, "use_ollama")["general_knowledge"] and len(stub.calls) == 1
    assert local.get("/api/metrics").json()["queries"] == 1


def test_reject_stale_unconfirmed_or_substituted_questions(local, stub):
    pending = ask(local, QUESTION)
    decide(local, pending, "use_ollama", status=422, question="different question")
    decide(local, pending, "yes", status=422)
    decide(local, pending, "use_ollama", status=409, offer_id="wrong")
    decide(local, pending, "use_ollama", status=409, conversation_id="wrong")
    assert local.post(f"/api/messages/{pending['message_id']}/fallback", json={}).status_code == 422
    add(local, "updated.txt", b"Tokyo is the capital of Japan.")
    decide(local, pending, "use_ollama", status=409)
    later = ask(local, "How do volcanoes work?")
    ask(local, "What is the ratio?", conversation_id=later["conversation_id"])
    decide(local, later, "use_ollama", status=409)
    assert not stub.calls


def test_duplicate_confirmation_is_not_generated_twice(local, stub, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    started, release = threading.Event(), threading.Event()
    original = ollama_fallback._generate
    def wait(*args):
        started.set()
        assert release.wait(5)
        return original(*args)
    monkeypatch.setattr(ollama_fallback, "_generate", wait)
    missed = ask(local, QUESTION)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(decide, local, missed, "use_ollama")
        try:
            assert started.wait(5)
            decide(local, missed, "use_ollama", status=409)
        finally:
            release.set()
        assert first.result()["general_knowledge"]
    assert len(stub.calls) == 1


def test_every_general_answer_needs_its_own_choice(local, stub):
    first = confirm(local, QUESTION)
    second = ask(local, "What is photosynthesis?", conversation_id=first["conversation_id"])
    assert second["abstained"] and second["details"]["ollama_offer"]
    assert not second["general_knowledge"] and len(stub.calls) == 1
    assert len(local.get("/api/conversations/" + first["conversation_id"]).json()["messages"]) == 4


@pytest.mark.parametrize("url, model", [("https://example.org", MODEL), ("http://localhost:11434", "qwen:cloud")])
def test_document_synthesis_blocks_remote_config(tmp_path, url, model):
    from app.generation import local_llm_available, local_synthesize, GenerationError
    cfg = make_settings(tmp_path)
    cfg.local_llm_url = url
    cfg.local_llm_model = model
    assert not local_llm_available(cfg)
    with pytest.raises(GenerationError, match="local Ollama"):
        local_synthesize("What is Atlas?", ["Atlas is a station."], cfg)


def test_remote_alias_cannot_receive_document_excerpts(tmp_path, stub):
    from app.generation import local_llm_available
    cfg = make_settings(tmp_path)
    cfg.local_llm_url = stub.url
    cfg.local_llm_model = MODEL
    stub.models = [{"name": MODEL, "remote_host": "remote"}]
    assert not local_llm_available(cfg)
    assert stub.tags == 1 and not stub.calls
