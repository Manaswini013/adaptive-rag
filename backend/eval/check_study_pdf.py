"""Run the aptitude PDF regression set against a local copy. No original book included."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import tempfile

from app.config import Settings
from app.engine import RAGEngine

# Expected page sets are for the supplied 102-page edition, not for other PDFs.
# None for the pages means that the answer must be withheld.
CASES = [
    ("explain wts the document about", ["quantitative aptitude", "720"], {1, 19, 25, 36, 50, 89}),
    ("Compare simple and compound interest with worked examples from the PDF", ["1200", "979.328", "previous balance"], {65,66}),
    ("What is the difference between profit and discount? Give both formulas and examples.", ["15%", "26.67%", "marked price"], {26,31}),
    ("What is the simple interest on Rs 5000 at 6% for 2 years?", ["600", "5,600"], {65}),
    ("And what if the rate is 8%?", ["800", "5,800"], {65}),
    ("Compare simple and compound interest on Rs 10000 at 10% for 2 years", ["100 more", "2,100", "2,000"], {65,66}),
    ("What is the compound interest on ₹20,000 at 5% for 2 years?", ["2,050","22,050"], {66}),
    ("If a watch costs Rs 5000 and is sold at a loss of 10%, then 30% loss and 40% profit what is the final selling price?", ["4,410", "-11.8%"], {28}),
    ("What happens when a price goes up 20% then falls 20%?", ["-4%", "96"], {23}),
    ("Calculate the profit percentage when CP = 800 and SP = 1000", ["25%", "200"], {26}),
    ("What is the selling price if the cost price is 500 and profit is 10%?", ["550"], {26}),
    ("Explain shortcut 24 step by step with the example.", ["15%", "9.09%"], {26}),
    ("Explain shortcuts 24 to 28 with examples", ["#24", "#25", "#26", "#27", "#28"], set(range(26,31))),
    ("Summarize pages 26 to 31", ["profit", "discount", "selling price"], set(range(26,32))),
    ("Which page explains relative speed in opposite directions?", ["opposite direction"], {37}),
    ("How do I calculate average speed when distances are equal?", ["slower", "54.54"], {39}),
    ("Compare the average speed formulas for equal distances and equal time", ["54.54", "50 kmph", "same weight"], {39,40}),
    ("Give me 5 practice questions with answers from time and work", ["200 days", "240 trees", "5 h 37 min 30 s"], set(range(52,57))),
    ("Explain the toy example on page 56", ["Conversion check", "5 h 37 min 30 s"], {56}),
    ("Two workers can finish a job in 12 and 18 days. How long together?", ["7.2 days"], {57}),
    ("What is the answer to the bike question?", ["53.33 km", "15%"], {5,26}),
    ("Which topic has the most shortcuts?", ["Time and Work", "Permutation", "10 numbered"], {52,90}),
    ("Which techniques are used to solve age problems?", ["linear", "quadratic", "Simultaneous", "common factor"], set(range(32,36))),
    ("Give me all the formulas for time speed and distance", ["Relative Speed", "Average Speed", "Circular race"], set(range(36,42))),
    ("How are percentages, profit and discount related?", ["base", "discount", "percentage"], {20,26,31}),
    ("Divide 900 in the ratio 2:3", ["360", "540"], {3}),
    ("What is on page 100?", ["35/128"], {100}),
    ("What is the probability of 3 heads in 5 tosses?", ["5/16", "32"], {100}),
    ("What is the probability of getting a head when a coin is tossed?", ["1/2", "fair coin"], {100}),
    ("Explain shortcut 24? What is the simple interest on Rs 2000 at 5% for 3 years?", ["15%", "300", "2,300"], {26,65}),
    ("Calculate speed for 180 km in 3 hours", ["60 km/h"], {36}),
    ("What is the average speed for 40 and 60 kmph over equal distances?", ["48 km/h"], {39}),
    ("Explain shortcut 35 step by step", ["Distance check", "60 seconds"], {37}),
    ("Explain shortcut 56 with an example", ["Rate check", "16.216216"], {58}),
    ("Create 3 MCQs on profit and loss with answers", ["Generated quiz", "**3.**", "**Answer**"], {26,27,29}),
    ("What is compound interest on 20000 at 5% compounded quarterly for 2 years?", [], None),
    ("What is simple interest at 4%?", [], None),
    ("Explain quantum mechanics on page 26", [], None),
    ("Explain page 900", [], None),
    ("Which page discusses hydroelectric turbines?", [], None),
    ("What is the document's explanation for the blockchain consensus algorithm?", [], None),
]


def check(engine, doc_id, verbose=False):
    history, passed = [], 0
    for q, expected, pages in CASES:
        result = engine.answer(q, document_ids=[doc_id], history=history, allow_local_llm=False)
        text = result["answer"]
        details = result["details"]
        history = [dict(role="user", content=q),
                   dict(role="assistant", content=text, study_state=details.get("study_state"))]
        refs = result["citations"]
        found = {c["page_start"] for c in refs}
        markers = {int(i) for i in re.findall(r"\[\[(\d+)\]\]", text)}
        ok = (result["abstained"] and not refs) if pages is None else (
            not result["abstained"] and found == pages and bool(markers) and markers == {c["n"] for c in refs}
            and all(s.casefold() in text.casefold() for s in expected)
            and all(c["document_id"] == doc_id and all(line in c["text"] for line in c["quotes"]) for c in refs))
        if ok:
            passed += 1
        if verbose or not ok:
            print("PASS" if ok else "FAIL", q, details["route"], sorted(found))
        if not ok:
            print(text[:1200])
    print(f"{passed}/{len(CASES)} checks passed using {engine.model_id}")
    return passed == len(CASES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        settings = Settings()
        settings.data_dir = Path(tmp)
        settings.local_llm_model = ""
        engine = RAGEngine(settings)
        try:
            doc = engine.add_document(args.pdf.name, args.pdf.read_bytes())["document"]
            if not check(engine, doc["id"], verbose=True):
                raise SystemExit(1)
        finally:
            engine.close()


if __name__ == "__main__":
    main()
