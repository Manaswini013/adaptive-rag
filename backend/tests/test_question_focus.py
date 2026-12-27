"""Regressions for numbered questions, uncertainty and source-specific lookups."""

import pytest
from fastapi.testclient import TestClient
from app import discovery
from app.main import create_app
from tests.conftest import make_settings
from tests.test_passages import pdf_bytes, reference, history


def handbook():
    # Independent page positions, prices, speeds, and labels.
    return pdf_bytes(
        [
            "Shortcut # 29 - Mixtures",
            "Tea blending",
            "Question: Which blend costs 20 per kg?",
            "Answer: The tea must be mixed in the ratio 1 : 4.",
        ],
        [
            "Shortcut # 31 - Travel",
            "Finding speed of the river when upstream and downstream speeds are known.",
            "Sus - Upstream speed.",
            "Sds - Downstream speed.",
            "Sus = 24/3 = 8kmph",
            "Sds = 48/3 = 16kmph",
            "Sr = (16 - 8)/2 = 4kmph",
        ],
        [
            "Shortcut # 38 - Travel",
            "Finding speed of the boat when upstream and downstream speeds are known.",
            "Sus - Upstream speed.",
            "Sds - Downstream speed.",
            "Sus = 24/3 = 8kmph",
            "Sds = 48/3 = 16kmph",
            "Sb = (8 + 16)/2 = 12kmph",
        ],
        [
            "Shortcut # 43 - Proportion",
            "Direct Proportion.",
            "If one parameter increases the other one will also increase.",
            "Cost is directly proportional to weight.",
        ],
    )


def lessons():
    return pdf_bytes(
        [
            "Zephyr is a programming language used for automation, data analysis,",
            "simulation, and artificial intelligence.",
        ],
        [
            "Reading text",
            "The input() function captures text typed by a visitor.",
            "The print() function displays the output.",
        ],
        [
            "Lists",
            "append() adds an element to the end of a list.",
            "insert() adds an element at a specified index in a list.",
            "remove() removes an element from a list.",
        ],
    )


@pytest.mark.parametrize("prefix", ["", "7. ", "7) ", "(7) ", "Q7: ", "Question 7. "])
def test_bare_ratio_preempts_all_generators(fresh_engine, prefix, monkeypatch):
    e = fresh_engine
    e.add_document("manual.pdf", handbook())
    e.settings.local_llm_model = "unavailable"

    def fail(*args, **kwargs):
        pytest.fail("An unresolved quantity must not reach answer generation")

    monkeypatch.setattr(e, "_answer", fail)
    q = prefix + "What is the ratio?"
    r = e.answer(q, broaden=True)
    assert r["abstained"] and r["details"]["route"] == "clarify"
    assert "quantities" in r["answer"] and not r["citations"] and not r["suggestions"]
    assert "confidence" not in r["details"] and r["details"]["external_api_calls"] == 0
    assert e.retriever.hybrid(q, 5) == []


@pytest.mark.parametrize(
    "q",
    [
        "7.5 litres divided by 2",
        "Divide 720 in the ratio 2:3",
        "Explain shortcut 7",
        "On page 7, what is the formula?",
        "3:4 is the ratio of x and y",
        "What is the purpose of input()?",
    ],
)
def test_numeric_input_and_identifiers_survive(q):
    assert discovery.normalize(q) == q


def test_followup_only_if_specific_and_same_scope(tmp_path):
    with TestClient(create_app(make_settings(tmp_path / "test"))) as client:

        def upload(name, data):
            return client.post(
                "/api/documents", files={"files": (name, data, "application/pdf")}
            ).json()["results"][0]["document"]["id"]

        one = upload("method.pdf", reference())
        other = upload("other.pdf", handbook())
        for q, scope, expected in [
            ("What is the ratio?", [one], "16:9"),
            ("7. What is the ratio?", [one], None),
            ("What is the ratio?", [other], None),
        ]:
            r = client.post(
                "/api/chat",
                json={
                    "message": "From 500 ml remove 100 ml and replace with water twice.",
                    "document_ids": [one],
                },
            ).json()
            ans = client.post(
                "/api/chat",
                json={"message": q, "document_ids": scope, "conversation_id": r["conversation_id"]},
            ).json()
            if expected:
                assert expected in ans["answer"] and {c["document_id"] for c in ans["citations"]} == {
                    one
                }
            else:
                assert ans["details"]["route"] == "clarify" and not ans["citations"]


def test_unrelated_context_is_not_a_ratio(fresh_engine):
    e = fresh_engine
    e.add_document("handbook.pdf", handbook())
    prev = "Show page 3"
    r = e.answer(prev)
    assert r["citations"]
    nr = e.answer("What is the ratio?", history=history(prev, r))
    assert nr["details"]["route"] == "clarify" and not nr["citations"]


@pytest.mark.parametrize(
    "q,page,fragment",
    [
        (
            "6. Give the formula for finding boat speed using upstream and downstream speeds.",
            3,
            "12 km/h",
        ),
        (
            "12. What is the formula for speed of the current using upstream and downstream speeds?",
            2,
            "4 km/h",
        ),
        ("1. Give the formula for direct proportion and cite its source.", 4, "A₁/A₂ = B₁/B₂"),
        (
            "The PDF says direct proportion means one quantity increases while the other decreases. Explain why this is true.",
            4,
            "contradicts",
        ),
        ("Direct proportion means if one increases the other increases. Is this true?", 4, "Yes."),
    ],
)
def test_formula_and_claim_binding(fresh_engine, q, page, fragment):
    e = fresh_engine
    e.add_document("methods.pdf", handbook())
    r = e.answer(q)
    assert fragment in r["answer"], r["answer"]
    assert {c["page_start"] for c in r["citations"]} == {page}
    assert all(t in c["text"] for c in r["citations"] for t in c["quotes"])


@pytest.mark.parametrize(
    "q,page,needed,bad",
    [
        ("What is the purpose of input()?", 2, "captures text", "print()"),
        (
            "Which programming language is commonly used for AI, automation and data analysis?",
            1,
            "Zephyr",
            "Python",
        ),
        ("How can I insert another element into an existing list?", 3, "insert()", "remove()"),
        ("How can I add an element at the end of a list?", 3, "append()", "insert()"),
        ("How can I add an element to a list at a specific position?", 3, "insert()", "append()"),
        ("What does print() do?", 2, "displays the output", "input()"),
    ],
)
def test_source_text_determines_result(fresh_engine, q, page, needed, bad):
    e = fresh_engine
    e.add_document("other.pdf", handbook())
    doc = e.add_document("course.pdf", lessons())["document"]["id"]
    r = e.answer(q)
    assert needed in r["answer"] and bad not in r["answer"], r["answer"]
    assert {c["document_id"] for c in r["citations"]} == {doc}
    assert {c["page_start"] for c in r["citations"]} == {page}
    assert e.retriever.hybrid(q, 1)[0].chunk["document_id"] == doc
    assert all(s in c["text"] for c in r["citations"] for s in c["quotes"])


def test_no_insert_method_in_source(fresh_engine):
    fresh_engine.add_document(
        "tutorial.txt", b"Lists\nThe append() method adds one value to the end of a list."
    )
    r = fresh_engine.answer("How can I insert another element into an existing list?")
    assert "append()" in r["answer"] and "insert()" not in r["answer"]


def test_unsupported_function_and_missing_code(fresh_engine):
    e = fresh_engine
    e.add_document("course.pdf", lessons())
    for q in [
        "What does this code do?",
        "What is the purpose of output()?",
        "What is the purpose of puts()?",
    ]:
        r = e.answer(q)
        assert r["abstained"] and not r["citations"], r["answer"]


def test_method_requires_matching_definition(fresh_engine):
    fresh_engine.add_document("other.txt", b"Revenue = Price * Units")
    r = fresh_engine.answer("1. Give the formula for direct proportion and cite its source.")
    assert r["abstained"] and not r["citations"]


def test_page_reply_to_clarification(tmp_path):
    with TestClient(create_app(make_settings(tmp_path / "clarify"))) as client:
        client.post("/api/documents", files={"files": ("reading.pdf", handbook(), "application/pdf")})
        r = client.post("/api/chat", json={"message": "7. What is the ratio?"}).json()
        assert r["details"]["route"] == "clarify"
        reply = client.post(
            "/api/chat", json={"message": "page 1", "conversation_id": r["conversation_id"]}
        ).json()
        assert "1 : 4" in reply["answer"] and "ratio" in reply["details"]["resolved_query"]
        assert {c["page_start"] for c in reply["citations"]} == {1}


def test_wrapped_technical_statement(fresh_engine):
    fresh_engine.add_document(
        "overview.pdf",
        pdf_bytes(
            [
                "Tamarind is a programming language designed for",
                "automation, scientific data analysis,",
                "and artificial intelligence.",
            ]
        ),
    )
    r = fresh_engine.answer(
        "Which programming language is commonly used for AI, automation and data analysis?"
    )
    assert "Tamarind" in r["answer"] and "artificial intelligence" in r["answer"]
    assert all(s in c["text"] for c in r["citations"] for s in c["quotes"])
