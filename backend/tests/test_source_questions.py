"""Regressions for short labels, visual uploads, mixed PDFs and wrong-topic answers."""
import io

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.formulas import _symbolic
from app.main import create_app
from app.ocr import OcrResult
from tests.conftest import make_settings
from tests.make_files import png_bytes, text_image


def mixed_pdf():
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen.canvas import Canvas

    buf = io.BytesIO()
    doc = Canvas(buf)
    pages = [
        ("Shortcut # 7 - Cost and Profit", "Profit Percentage.",
         "S.P - Selling price.", "C.P - Cost price.", "S.P = 345; C.P = 300",
         "P% = [(345-300)/300]x100 = 15% profit"),
        ("Shortcut # 8 - Interest - Simple and Compound", "Simple Interest",
         "P = 5500; T = 6; R = 7", "SI = 5500 x 6 x 7/100"),
        ("Shortcut # 9 - Interest - Simple and Compound", "Compound Interest",
         "Find the compound interest for three terms.", "Amount = Principal + Interest"),
    ]
    for i, lines in enumerate(pages):
        for j, line in enumerate(lines):
            doc.drawString(40, 800 - 25 * j, line)
        picture = text_image([["P% = (SP - CP) / CP x 100", "I = PTR/100", "A = P(1+r)^n"][i]], (600, 120))
        doc.drawImage(ImageReader(picture), 40, 450, 300, 60)
        doc.showPage()
    doc.save()
    return buf.getvalue()


def mock_image(engine, monkeypatch, text="Keep going.\nBelieve in yourself."):
    monkeypatch.setattr("app.ocr.ocr_image", lambda *args: OcrResult(text, .94, 2))
    return engine.add_document("poster.png", png_bytes(["Test poster"]))["document"]["id"]


@pytest.mark.parametrize("query", ["whats the image about", "What's in this pic?", "describe the attached photo",
                                   "read the text from this screenshot", "wht does this image say"])
def test_image_scope_and_ocr(fresh_engine, monkeypatch, query):
    monkeypatch.setattr("app.vision.caption", lambda *a, **kw: None)
    doc_id = mock_image(fresh_engine, monkeypatch)
    other = fresh_engine.add_document("notes.txt", b"This image shows an unrelated diagram.")["document"]["id"]
    r = fresh_engine.answer(query)
    assert not r["abstained"] and "Keep going" in r["answer"] and "Believe in yourself." in r["answer"]
    assert {c["document_id"] for c in r["citations"]} == {doc_id}
    assert r["citations"][0]["ocr"] and not r["details"]["external_api_calls"]
    assert fresh_engine.answer(query, document_ids=[other])["abstained"]


def test_no_ocr_is_not_evidence(fresh_engine, monkeypatch):
    doc_id = mock_image(fresh_engine, monkeypatch, "")
    monkeypatch.setattr("app.vision.caption", lambda *a, **kw: "a bridge over a river")
    r = fresh_engine.answer("describe this image")
    assert "Estimated scene" in r["answer"] and "bridge" in r["answer"]
    assert r["citations"][0]["document_id"] == doc_id and not r["citations"][0]["ocr"]
    assert r["details"]["verification"]["grounding"] is None
    assert fresh_engine.answer("Read the words on this image")["abstained"]


def test_unavailable_model_preserves_ocr(fresh_engine, monkeypatch):
    def fail(*args, **kw):
        raise OSError("model offline")
    monkeypatch.setattr("app.vision.caption", fail)
    mock_image(fresh_engine, monkeypatch, "Open on Saturday")
    r = fresh_engine.answer("whats the image about")
    assert "Open on Saturday" in r["answer"] and "motivational" not in r["answer"]
    assert "Estimated scene" not in r["answer"]


def test_mixed_pdf_api_and_page_links(tmp_path):
    with TestClient(create_app(make_settings(tmp_path / "source"))) as client:
        m = client.post("/api/documents", files={"files": ("lesson.pdf", mixed_pdf(), "application/pdf")})
        doc = m.json()["results"][0]["document"]
        assert doc["status"] == "indexed"
        r = client.post("/api/chat", json={"message": "give me profit formulas"}).json()
        assert not r["abstained"] and "P% = [(S.P − C.P) / C.P] × 100" in r["answer"]
        assert all(c["page_start"] == c["page_end"] == 1 for c in r["citations"])
        assert all(q in c["text"] for c in r["citations"] for q in c["quotes"])
        image = r["details"]["formula_figures"][0]
        url = f"/api/documents/{doc['id']}/figures/1/{image['index']}"
        res = client.get(url)
        assert res.headers["content-type"] == "image/png" and Image.open(io.BytesIO(res.content)).size == (600, 120)
        for invalid in ("-1/0", "0/0", "1/99", "40/0"):
            assert client.get(f"/api/documents/{doc['id']}/figures/{invalid}").status_code == 404
        client.delete(f"/api/documents/{doc['id']}")
        assert client.get(url).status_code == 404


def test_topic_specificity_and_scope(fresh_engine):
    doc = fresh_engine.add_document("math.pdf", mixed_pdf())["document"]
    distractor = fresh_engine.add_document("other.txt", b"The profit formula can be expanded or reduced.")["document"]
    for q, page in (("give me profit formulas", 1), ("simple interest formula", 2), ("compound interest formula", 3)):
        r = fresh_engine.answer(q)
        assert not r["abstained"] and {c["page_start"] for c in r["citations"]} == {page}
        assert {c["document_id"] for c in r["citations"]} == {doc["id"]}
    r = fresh_engine.answer("give me mathematical formula")
    assert "S.P" in r["answer"] and "SI = P × T × R / 100" in r["answer"]
    assert fresh_engine.answer("profit formula", document_ids=[distractor["id"]])["abstained"]
    assert fresh_engine.answer("velocity formula")["abstained"]


def test_plain_equations_and_keyword_only_hit(fresh_engine):
    fresh_engine.add_document("math.md", b"Profit = Revenue - Expenses\nArea = width * height\nThe speed formula is useful.")
    r = fresh_engine.answer("give me profit formulas")
    assert "Revenue - Expenses" in r["answer"] and "height" not in r["answer"]
    assert fresh_engine.answer("give me a speed formula")["abstained"]
    assert "Area =" in fresh_engine.answer("give me mathematical formula")["answer"]


def test_no_guessing_constants():
    assert _symbolic("I", "10 x 2 / 100", {"10": "P", "2": "R"}) == "I = P × R / 100"
    assert _symbolic("I", "10 x 2 / 100", {"10": "P", "100": "R"}) is None
    assert _symbolic("I", "10 x 2 / 100", {"10": "P", "2": None}) is None
    assert _symbolic("I", "10 x 2 / 100", {"10": "P"}) is None


def test_numbered_guide(fresh_engine):
    fresh_engine.add_document("guide.pdf", mixed_pdf())
    assert "Shortcut #7" in fresh_engine.answer("what is the 7th shortcut?")["answer"]
    assert "Simple Interest" in fresh_engine.answer("give me shortcuts on simple interest")["answer"]
    assert "Compound Interest" not in fresh_engine.answer("give me shortcuts on simple interest")["answer"]
    for query in ["list topics", "what's this pdf about?", "which topics are covered in this PDF?"]:
        r = fresh_engine.answer(query)
        assert not r["abstained"] and "Profit" in r["answer"] and "Interest" in r["answer"]
    assert fresh_engine.answer("shortcut 70")["abstained"]


def test_real_refusal_is_not_verified(loaded_engine):
    r = loaded_engine.answer("Who discovered the planet Neptune?")
    assert r["abstained"] and not r["citations"]
    assert r["details"]["verification"]["grounding"] is None
    assert r["details"].get("route_attempted") != "abstain"


def test_short_field_and_scope(fresh_engine):
    doc = fresh_engine.add_document("team.txt", b"Team code - ZX81\nRegion: South")["document"]
    other = fresh_engine.add_document("appendix.txt", b"Team size: 45")["document"]
    r = fresh_engine.answer("whats the team code?", document_ids=[doc["id"]])
    assert "ZX81" in r["answer"]
    assert fresh_engine.answer("whats the team code?", document_ids=[other["id"]])["abstained"]


def test_how_to_calculate(fresh_engine):
    fresh_engine.add_document("notes.txt", b"Distance = Speed * Time\nProfit = Revenue - Cost")
    assert "Speed * Time" in fresh_engine.answer("how do I calculate distance?")["answer"]


def test_overview_plain_document(fresh_engine):
    fresh_engine.add_document("policy.txt", b"The city library collects rare books and local maps. "
                              b"The library also publishes a newsletter on conservation methods.")
    r = fresh_engine.answer("what's this document about?")
    assert not r["abstained"] and "library" in r["answer"]
    assert fresh_engine.answer("what is this pdf about?")["abstained"]


@pytest.mark.parametrize("q", [
    "explain wts the document about", "explain what's the document about",
    "explain whts this doc abt in simple words", "tell me what the attached file is about",
    "can u explain the main idea of this book?", "What does the report cover?",
    "What’s the topic of this document?", "please explain this PDF briefly",
])
def test_overview_intent(q):
    from app.discovery import normalize
    from app.question_types import classify_question, summary_topic
    cleaned = normalize(q)
    profile = classify_question(cleaned)
    assert profile.type == "summarization" and profile.whole_scope and not summary_topic(cleaned)


def test_explain_document_mixed_with_image(fresh_engine, monkeypatch):
    image = mock_image(fresh_engine, monkeypatch)
    pdf = fresh_engine.add_document("math.pdf", mixed_pdf())["document"]["id"]
    q = "explain wts the document about"
    r = fresh_engine.answer(q)
    assert not r["abstained"] and r["question_type"] == "summarization"
    assert "Profit" in r["answer"] and "Interest" in r["answer"] and "shortcut" in r["answer"]
    assert "numbered shortcuts" not in r["answer"] and "Keep going" not in r["answer"]
    assert {c["document_id"] for c in r["citations"]} == {pdf}
    assert all(s in c["text"] for c in r["citations"] for s in c["quotes"])
    assert fresh_engine.answer("list topics")["details"]["route"] == "document_overview"
    assert fresh_engine.answer("explain wts the pdf about", document_ids=[image])["abstained"]


def test_guide_examples_come_from_selected_source(fresh_engine):
    fresh_engine.add_document("guide.md", b"Campus Tests\nShortcut #1 - Shapes\nArea of a square.\n"
                              b"Find the area of a square with side 7.\nSolution:\nA = 49\n"
                              b"Shortcut #2 - Graphs\nInterpreting a bar chart.")
    other = fresh_engine.add_document("notes.txt", b"Zebra habitat.\nGrassland surveys.")["document"]
    q = "explain wts the document about"
    r = fresh_engine.answer(q)
    assert "side 7" in r["answer"] and "Graphs" in r["answer"] and "Zebra" in r["answer"]
    assert "quantitative aptitude" not in r["answer"]
    r = fresh_engine.answer(q, document_ids=[other["id"]])
    assert not r["abstained"] and "Zebra" in r["answer"] and "side 7" not in r["answer"]
    assert {c["document_id"] for c in r["citations"]} == {other["id"]}


def test_explain_does_not_drop_a_specific_subject(fresh_engine):
    from app.question_types import overview_kind
    for q in ["explain what the document says about interest", "what is the budget in this file?",
              "explain chapter 4", "what does this PDF say about kelp?", "explain wts simple interest"]:
        assert overview_kind(q) is None
    fresh_engine.add_document("math.pdf", mixed_pdf())
    assert fresh_engine.answer("summarize the section about glaciers")["abstained"]
    r = fresh_engine.answer("what is the simple interest formula?")
    assert r["details"]["route"] == "formula_lookup"
