"""New sources and numbers, independent of the question set and the example book."""

import io

from fastapi.testclient import TestClient
import pytest

from app.main import create_app
from app import study_math
from tests.conftest import make_settings
from tests.test_source_questions import mixed_pdf


def pdf_bytes(*pages):
    from reportlab.pdfgen.canvas import Canvas

    out = io.BytesIO()
    pdf = Canvas(out)
    for lines in pages:
        for i, line in enumerate(lines):
            pdf.drawString(25, 760 - i * 25, line)
        pdf.showPage()
    pdf.save()
    return out.getvalue()


def reference():
    return pdf_bytes(
        [
            "Shortcut # 24 - Mixtures",
            "Successive removal and replacement",
            "I - Initial quantity; R - Removal quantity; F - Final quantity;",
            "N - Number of processes.",
            "F = I [1-(R/I)]^N",
        ]
    )


def history(q, r):
    return [
        dict(role="user", content=q),
        dict(
            role="assistant",
            content=r["answer"],
            study_state=r["details"].get("study_state"),
        ),
    ]


def test_history_after_mixture_calculation(tmp_path):
    with TestClient(create_app(make_settings(tmp_path / "tmp"))) as client:
        doc = client.post(
            "/api/documents",
            files={"files": ("rules.pdf", reference(), "application/pdf")},
        ).json()["results"][0]["document"]["id"]
        other = client.post(
            "/api/documents",
            files={"files": ("readme.txt", b"Oak trees are deciduous.", "text/plain")},
        ).json()["results"][0]["document"]["id"]
        payload = dict(document_ids=[doc, other])
        for query, answer in [
            (
                "A tank starts with 500 ml of dye. Remove 100 ml and replace with water twice. How much is left?",
                "320 mL",
            ),
            ("What does N represent?", "Number of processes"),
            ("Repeat the process three times instead of two.", "256 mL"),
        ]:
            resp = client.post("/api/chat", json=dict(message=query, **payload))
            assert resp.status_code == 200
            r = resp.json()
            assert answer in r["answer"], r["answer"]
            assert all(
                c["document_id"] == doc and all(q in c["text"] for q in c["quotes"])
                for c in r["citations"]
            )
            assert r["citations"] and r["details"]["study_state"]["kind"] == "replacement"
            payload["conversation_id"] = r["conversation_id"]
        payload["document_ids"] = [other]
        last = client.post("/api/chat", json=dict(message="What does N represent?", **payload)).json()
        assert last["abstained"] and not last["citations"]


@pytest.mark.parametrize(
    "q",
    [
        "From 30 ml draw 5 L and replace with water twice",
        "From 30 L draw 35 L and replace with water twice",
        "From 30 L draw -5 L and replace with water thrice",
        "From 30 L draw 5 L and replace with water three more times",
        "From 30 L draw 5 L and replace with 2 L of water twice",
        "From 30 L draw 5 L and replace with water 100000 times",
        "From 30 L draw 5 L and replace with water 2.5 times",
    ],
)
def test_unusable_inputs(fresh_engine, q):
    fresh_engine.add_document("manual.pdf", reference())
    pages = fresh_engine.parents.scope(None)[0].pages
    assert study_math.replacement(q, pages, None) is None


def test_interest_updates_and_topic_changes(fresh_engine):
    e = fresh_engine
    e.add_document("income.pdf", mixed_pdf())
    q = "Simple interest on Rs 1200 at 4% for two years?"
    r = e.answer(q)
    assert "**96**" in r["answer"]
    second = "And if it goes to 8% instead?"
    nr = e.answer(second, history=history(q, r))
    assert "**192**" in nr["answer"]
    cr = e.answer(
        "Keep those numbers but let the interest earn interest each year.",
        history=history(second, nr),
    )
    assert "**199.68**" in cr["answer"]
    assert (
        e.answer("What is compound interest?", history=history(q, r))["details"]["route"]
        != "study_calculation"
    )


def test_reference_to_named_item_and_invalidation(fresh_engine):
    e = fresh_engine
    first = e.add_document(
        "terms.txt",
        b"Permit AX-53 covers the central depot. Permit AX-53 expires on 18 October 2031.",
    )["document"]["id"]
    second = e.add_document(
        "other.md",
        b"Permit JK-21 covers the riverside depot. Permit JK-21 expires on 24 January 2030.",
    )["document"]["id"]
    q = "What does permit AX-53 cover?"
    r = e.answer(q)
    assert "central depot" in r["answer"], r["answer"]
    h = history(q, r)
    nr = e.answer("When does it expire?", history=h)
    assert "AX-53" in nr["details"]["resolved_query"]
    assert "18 October" in nr["answer"] and "24 January" not in nr["answer"]
    assert not e.answer("When does it expire?", document_ids=[second], history=h)["details"].get(
        "resolved_query"
    )
    e.delete_document(first)
    assert not e.answer("When does it expire?", history=h)["details"].get("resolved_query")
    assert all(i.id != first for i in e.parents.scope(None))


def test_policy_language_and_scope(fresh_engine):
    e = fresh_engine
    d = e.add_document(
        "charter.pdf",
        pdf_bytes(
            ["The museum keeps visitor notebooks for six months."],
            ["The museum retains the shipping receipts for nine years."],
        ),
    )["document"]["id"]
    e.add_document("other.md", b"The company retains its delivery receipts for two years.")
    for q in [
        "museum shipping receipts retention",
        "How long does the museum keep shipping receipts?",
        "museum shippng receipts retention",
    ]:
        r = e.answer(q, document_ids=[d])
        assert "nine years" in r["answer"], (q, r["answer"])
        assert r["citations"] and all(
            c["document_id"] == d and c["page_start"] == 2 for c in r["citations"]
        )
    assert e.answer("What is the museum's warranty for the shipping receipts?", document_ids=[d])[
        "abstained"
    ]


def test_no_math_without_reference(fresh_engine):
    fresh_engine.add_document(
        "kitchen.txt",
        b"The instructions say to remove the water and refill with juice.",
    )
    r = fresh_engine.answer(
        "A tank has 400 L. Remove 60 L and replace with water three times. What remains?"
    )
    assert r["abstained"] and not r["citations"]


def test_symbol_without_context(fresh_engine):
    fresh_engine.add_document("symbols.pdf", reference())
    assert fresh_engine.answer("What does N represent?")["details"]["route"] == "clarify"


def test_filename_limits_all_search_stages(fresh_engine):
    e = fresh_engine
    a = e.add_document("blue.txt", b"The central depot opens at 8 AM.")["document"]["id"]
    b = e.add_document("dark-blue.txt", b"The central depot opens at 10 AM.")["document"]["id"]
    r = e.answer("In blue.txt, when does the central depot open?")
    assert "8 AM" in r["answer"] and {c["document_id"] for c in r["citations"]} == {a}
    for query in (
        "In blue.txt, when does the central depot open?",
        "When does the central depot open in blue.txt?",
    ):
        r = e.answer(query, document_ids=[b])
        assert r["abstained"] and not r["citations"]


def test_exact_unavailable_identifiers_are_not_repaired(fresh_engine):
    e = fresh_engine
    e.add_document(
        "visits.txt",
        b"The visitor pass XT-63 expires in April. The visitor pass XT-72 expires in May.",
    )
    r = e.answer("When does visitor pass XT-73 expire?")
    assert r["abstained"] and not r["citations"]


def test_comparison_preserves_separate_evidence(fresh_engine):
    e = fresh_engine
    e.add_document("onsite.txt", b"Warehouse notebook retention is eight years.")
    e.add_document("offsite.md", b"Gallery notebook retention is four months.")
    r = e.answer("warehouse notebook retention vs gallery notebook retention")
    assert "eight years" in r["answer"] and "four months" in r["answer"], r["answer"]
    assert {c["filename"] for c in r["citations"]} == {"onsite.txt", "offsite.md"}


def test_different_source_names_do_not_reuse_a_rule(fresh_engine):
    e = fresh_engine
    e.add_document("instructions.pdf", reference())
    e.add_document("notes.pdf", pdf_bytes(["The water is stored in large sealed vessels."]))
    r = e.answer(
        "In notes.pdf, 400 L in tank. Remove 40 L and replace with water twice. How much is left?"
    )
    assert not r["details"].get("calculation") and not r["citations"]


def test_optional_dense_failure_retains_local_matches(fresh_engine, monkeypatch):
    e = fresh_engine
    e.add_document("manual.txt", b"The gallery keeps signed delivery receipts for four months.")
    ix = e.parents.scope(None)[0]

    def offline(*args):
        raise RuntimeError("local model unavailable")

    monkeypatch.setattr(ix, "similarities", offline)
    ranked = ix.rank(e, "gallery shipping receipts retention")
    assert ranked and ranked[0].coverage == pytest.approx(1)
    assert "four months" in ranked[0].page.text
