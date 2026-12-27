"""Exercise the live API and independent, small PDF fixtures."""
import io
import re

from fastapi.testclient import TestClient
import pytest

from app import study, study_math
from app.main import create_app
from app.question_types import classify_question
from tests.conftest import make_settings
from tests.test_source_questions import mixed_pdf


def notes():
    from reportlab.pdfgen.canvas import Canvas
    data = io.BytesIO()
    pdf = Canvas(data)
    for line in ["A reservoir stores rainwater for the orchard during summer.",
                 "The library opens on Saturdays for volunteers and hosts book drives."]:
        pdf.drawString(20, 720, line)
        pdf.showPage()
    pdf.save()
    return data.getvalue()


def test_page_scope_plain_pdf(fresh_engine):
    e = fresh_engine
    doc = e.add_document("notes.pdf", notes())["document"]
    r = e.answer("Summarize page 2")
    assert "library" in r["answer"] and "rainwater" not in r["answer"]
    assert {c["page_start"] for c in r["citations"]} == {2}
    assert all(c["document_id"] == doc["id"] for c in r["citations"])
    assert e.answer("Explain page 123")["abstained"]
    assert e.answer("Explain astronomy on page 2")["abstained"]


@pytest.mark.parametrize("text,expected", [
    ("pages 1–3", [1,2,3]), ("shortcuts #7 and #9", [7,9]), ("page 2 through 4", [2,3,4]),
    ("pages 4 to 2", []), ("shortcuts 1-999999", []), ("page 0", []),
])
def test_ranges(text, expected):
    assert study.requested(study._REFERENCE.search(text)) == expected


def test_study_ranges_and_comparison(fresh_engine):
    fresh_engine.add_document("manual.pdf", mixed_pdf())
    r = fresh_engine.answer("Explain shortcuts 7 through 9 with examples")
    assert {c["page_start"] for c in r["citations"]} == {1,2,3}
    assert all(c["page_start"] == c["page_end"] for c in r["citations"])
    r = fresh_engine.answer("Compare simple and compound interest")
    assert {c["page_start"] for c in r["citations"]} == {2,3}
    assert all(q in c["text"] for c in r["citations"] for q in c["quotes"])


def test_variable_inputs_and_no_unrelated_formula(fresh_engine):
    e = fresh_engine
    pdf = e.add_document("manual.pdf", mixed_pdf())["document"]["id"]
    other = e.add_document("extra.pdf", notes())["document"]["id"]
    q = "Compute simple interest on Rs 7200 at 5% for 3 years"
    r = e.answer(q, document_ids=[pdf])
    assert "1,080" in r["answer"] and "8,280" in r["answer"] and r["details"]["calculation"]["ok"]
    assert all(c["page_start"] == 2 and c["document_id"] == pdf for c in r["citations"])
    assert e.answer(q, document_ids=[other])["abstained"]
    assert e.answer("Calculate simple interest on Rs 3000")["abstained"]


def test_conversation_scope_and_followup(tmp_path):
    with TestClient(create_app(make_settings(tmp_path / "study"))) as client:
        first = client.post("/api/documents", files={"files": ("commands.pdf", mixed_pdf(), "application/pdf")})
        doc_id = first.json()["results"][0]["document"]["id"]
        other = client.post("/api/documents", files={"files": ("notes.pdf", notes(), "application/pdf")})
        other_id = other.json()["results"][0]["document"]["id"]
        r = client.post("/api/chat", json={"message":"Simple interest on Rs 3000 at 5% for 4 years?",
                                            "document_ids":[doc_id]}).json()
        assert "600" in r["answer"]
        payload = {"conversation_id":r["conversation_id"], "message":"And what if the rate is 7%?", "document_ids":[doc_id]}
        r = client.post("/api/chat", json=payload).json()
        assert "**840**" in r["answer"] and r["details"]["study_state"]["rate"] == "7"
        payload.update(document_ids=[other_id])
        r = client.post("/api/chat", json=payload).json()
        assert r["abstained"] and not r["citations"]


def test_multipart_citations(fresh_engine):
    fresh_engine.add_document("manual.pdf", mixed_pdf())
    r = fresh_engine.answer("Explain shortcut 7? What is simple interest on 4000 at 4% for 2 years?")
    assert "**320**" in r["answer"] and "Profit" in r["answer"]
    assert {int(n) for n in re.findall(r"\[\[(\d+)\]\]", r["answer"])} == {c["n"] for c in r["citations"]}
    assert {c["page_start"] for c in r["citations"]} == {1,2}
    r = fresh_engine.answer("Explain shortcut 7? Explain page 500?")
    assert r["missing_information"] and "500" in r["answer"]


def test_arithmetic_checks_do_not_rely_on_page_numbers():
    assert "2 h 15 min 0 s" in study_math.check_working("2(1/4) hours = 2 hours 25 minutes 0 seconds")
    assert not study_math.check_working("2(1/4) hours = 2 hours 15 minutes 0 seconds")
    assert not study_math.check_working("3(1/0) hours = 3 hours 10 minutes 0 seconds")
    assert "12 seconds" in study_math.check_working("D = 60m\nT = 600/(2+3) = 12 seconds")


@pytest.mark.parametrize("bogus", [False, True])
def test_local_pdf_retry_checks_numbers(fresh_engine, monkeypatch, bogus):
    e = fresh_engine
    e.add_document("notes.pdf", notes())
    e.settings.local_llm_model = "test"
    monkeypatch.setattr("app.generation.local_llm_available", lambda s: True)
    def synth(q, passages, *args, **kwargs):
        i = next(i for i, p in enumerate(passages, 1) if "rainwater" in p)
        response = "The reservoir stores " + ("900 " if bogus else "") + f"rainwater for the orchard [[{i}]]."
        return {"text": response, "latency_ms": 1}
    monkeypatch.setattr("app.generation.local_synthesize", synth)
    q = "Explain the reservoir"
    profile = classify_question(q)
    before = {"abstained":True, "details":e._base_details(profile, None, "abstain")}
    r = study.verified_retry(e, q, None, profile, before)
    assert r["abstained"] == bogus
    if not bogus:
        assert r["citations"][0]["filename"] == "notes.pdf" and "rainwater" in r["answer"]
