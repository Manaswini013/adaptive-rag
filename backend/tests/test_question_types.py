"""Question classification, comparison parsing, decomposition and the numeric / verification helpers."""
import pytest

from app.decompose import bridge_candidates, decompose, parse_chain
from app.numeric import calculate, extract_quantities, number_variants, parse_row
from app.question_types import classify_question, parse_comparison, summary_topic
from app.verify import verify_answer

CASES = [
    ("Who leads the Helios Project?", "factual"),
    ("When did the Helios Project begin?", "factual"),
    ("Where is the Northbridge lab located?", "factual"),
    ("What is the boiling point of mercury?", "factual"),
    ("What is ClickNet?", "conceptual"),
    ("How does tidal sampling work?", "conceptual"),
    ("Define signal-to-noise ratio", "conceptual"),
    ("Why was the grant reduced?", "analytical"),
    ("What are the risks and limitations of the project?", "analytical"),
    ("Evaluate the strengths and weaknesses of the methodology", "analytical"),
    ("Compare the Helios Project and Coral Watch", "comparative"),
    ("Helios vs Coral Watch", "comparative"),
    ("How does the Kestrel Array differ from ClickNet?", "comparative"),
    ("What are the differences between these reports?", "comparative"),
    ("How many buoys upload data to the shared archive?", "numerical"),
    ("What is the total budget of both projects?", "numerical"),
    ("What percentage of the budget is spent on staff?", "numerical"),
    ("What is the budget of the Orion Project?", "numerical"),
    ("Describe the methodology section", "descriptive"),
    ("Tell me about the Kestrel Array", "descriptive"),
    ("Outline the steps of the sampling process", "descriptive"),
    ("Summarise the main findings", "summarization"),
    ("Give me a summary of the document", "summarization"),
    ("tl;dr", "summarization"),
]


@pytest.mark.parametrize("question,expected", CASES)
def test_question_type(question, expected):
    assert classify_question(question).type == expected


def test_comparison_sides_and_aspect():
    assert parse_comparison("Compare the Helios Project and Coral Watch in terms of budget") == (["Helios Project", "Coral Watch"], "budget")
    assert parse_comparison("What is the difference between Helios and Coral Watch?")[0] == ["Helios", "Coral Watch"]
    assert parse_comparison("Is Helios more expensive than Coral Watch?")[0] == ["Helios", "Coral Watch"]
    assert parse_comparison("What is the difference in budget between Helios and Coral Watch?") == (["Helios", "Coral Watch"], "budget")
    assert parse_comparison("Who leads Helios?") == ([], None)


def test_difference_between_numbers_is_numerical_but_between_things_is_comparative():
    p = classify_question("By how much did revenue increase from Q1 to Q2?")
    assert p.type == "numerical" and p.computation in ("percent_change", "difference")
    assert classify_question("What is the difference between Helios and Coral Watch in terms of budget?").type == "comparative"


def test_summary_scope():
    assert classify_question("Summarise the document").whole_scope
    p = classify_question("Summarise the methodology section")
    assert p.type == "summarization" and not p.whole_scope and summary_topic("Summarise the methodology section") == "methodology"


def test_multi_part_and_multi_hop_detection():
    p = classify_question("Who leads the Helios Project, and where is the lab located?")
    assert p.sub_questions == ["Who leads the Helios Project?", "where is the lab located?"]
    assert classify_question("Who leads Helios?").sub_questions == []
    q = "In which city is the laboratory of the scientist who leads the Helios Project located?"
    assert classify_question(q).multi_hop


def test_chain_decomposition_and_bridge_extraction():
    q = "In which city is the laboratory of the scientist who leads the Helios Project located?"
    ch = parse_chain(q)
    assert ch.inner == "Who leads the Helios Project?"
    assert ch.outer_template == "In which city is the laboratory of {bridge} located?"
    d = decompose(q, classify_question(q))
    assert d.kind == "chain" and d.subqueries == [ch.inner]
    ev = ["The Helios Project is led by Dr. Amara Okafor, who joined in 2020. Its sensors were built by Kestrel Labs."]
    assert bridge_candidates(ev, ch.inner, "person") == ["Amara Okafor"]     # a person, not the lab or the project


def test_comparison_decomposition_builds_one_query_per_side():
    q = "Compare the Helios Project and Coral Watch in terms of budget"
    d = decompose(q, classify_question(q))
    assert d.kind == "comparison" and d.subqueries == ["Helios Project budget", "Coral Watch budget"]


# ----------------------------------------------------------------------------- numeric
def test_quantity_extraction():
    qs = {q.raw: (q.value, q.unit) for q in extract_quantities("Revenue grew 12.5% to $3,200,000; the pole is 5 m tall; 4.5 million euros.")}
    assert qs["12.5%"] == (12.5, "%") and qs["$3,200,000"] == (3200000.0, "USD")
    assert qs["5 m"] == (5.0, "m")                                  # metres, not millions
    assert qs["4.5 million euros"] == (4500000.0, "EUR")
    assert [q.value for q in extract_quantities("Row 3: Project: Helios; Budget: 4500000.")] == [4500000.0]  # row label ignored
    assert extract_quantities("grant AF-1870 pays 61 percent")[0].value == 61.0                              # id is not a number


def test_number_variants_match_across_notations():
    assert number_variants("4,500,000 euros") & number_variants("4.5 million euros")
    assert "12" in number_variants("twelve buoys")


def test_parse_row():
    assert parse_row("Row 3: Project: Helios; Budget: 4500000; Lead: Okafor.") == (
        3, {"Project": "Helios", "Budget": "4500000", "Lead": "Okafor"})
    assert parse_row("The Helios Project began in 2021.") is None


ROWS = [{"text": "Row 2: Project: Helios; Budget: 4500000; Lead: Okafor.", "chunk_ids": ["c1"]},
        {"text": "Row 3: Project: Coral Watch; Budget: 1200000; Lead: Silva.", "chunk_ids": ["c2"]}]


def test_calculator_computes_only_with_every_operand_in_the_evidence():
    c = calculate("difference", "What is the difference in budget between Helios and Coral Watch?", ROWS)
    assert c.ok and c.value == 3300000 and [o.chunk_ids for o in c.operands] == [["c1"], ["c2"]]
    c = calculate("sum", "What is the total budget of Helios and Coral Watch?", ROWS)
    assert c.ok and c.value == 5700000
    q = [{"text": "Revenue was 120 in Q1.", "chunk_ids": ["a"]}, {"text": "Revenue reached 150 in Q2.", "chunk_ids": ["b"]}]
    c = calculate("percent_change", "By how much did revenue increase from Q1 to Q2?", q)
    assert c.ok and round(c.value, 6) == 25.0


def test_calculator_refuses_instead_of_guessing():
    q = [{"text": "Revenue was 120 in Q1.", "chunk_ids": ["a"]}]
    c = calculate("difference", "What is the difference in revenue between Q1 and Q3?", q)
    assert not c.ok and "Q3" in c.reason
    mixed = [{"text": "Helios had a budget of 4.5 million euros.", "chunk_ids": ["a"]},
             {"text": "Coral Watch had a budget of 300 staff.", "chunk_ids": ["b"]}]
    c = calculate("difference", "difference in budget between Helios and Coral Watch", mixed)
    assert not c.ok and "different units" in c.reason
    assert not calculate("difference", "how much more is it?", ROWS).ok          # no items named


# ----------------------------------------------------------------------------- verification
PASSAGES = ["The Helios Project began in March 2021 and is led by Dr. Amara Okafor.",
            "The total budget was 4.5 million euros, funded by grant AF-1870."]


def test_grounded_text_passes_and_notations_match():
    v = verify_answer("The Helios Project began in March 2021 [[1]]. The budget was 4,500,000 euros [[2]].", PASSAGES)
    assert v.grounding == 1.0 and not v.removed


@pytest.mark.parametrize("text,reason", [
    ("The Helios Project began in March 2019 [[1]].", "number"),
    ("The project is led by Dr. John Smith [[1]].", "John Smith"),
    ("The project was cancelled after an incident in Oslo [[1]].", "Oslo"),
])
def test_fabrications_are_removed(text, reason):
    v = verify_answer(text, PASSAGES)
    assert v.text == "" and v.grounding == 0.0 and reason in v.removed[0]["reason"]


def test_missing_citations_are_attached_and_invalid_ones_dropped_and_gaps_allowed():
    v = verify_answer("The budget was 4.5 million euros.", PASSAGES)
    assert v.text == "The budget was 4.5 million euros [[2]]." and v.added_citations == 1
    v = verify_answer("The Helios Project began in March 2021 [[9]].", PASSAGES)
    assert v.invalid_citations_removed == 1 and v.text.endswith("[[1]].")
    v = verify_answer("The documents do not mention who funded phase two.", PASSAGES)
    assert v.text and not v.removed                                  # admitting a gap is not a claim


def test_table_cells_are_checked():
    ok = "| | Helios |\n|---|---|\n| Budget | 4.5 million euros [[2]] |"
    assert verify_answer(ok, PASSAGES).grounding == 1.0
    bad = "| | Helios |\n|---|---|\n| Budget | 9 million euros [[2]] |"
    v = verify_answer(bad, PASSAGES)
    assert v.removed and "9 million" not in v.text
