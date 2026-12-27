"""Separate retrieval stress test on a seeded inventory, including missing cells.
The judge checks the exact returned row, the source marker, and any competing rows.
Run python -m eval.check_orders --seed 731 --size 500 --sample 30
"""
import argparse
import json
import os
import random
import re
import tempfile
from pathlib import Path

from app.config import Settings
from app.engine import RAGEngine


def run(seed: int, size: int, sample: int):
    if not 0 < sample <= size // 2 or size > 4999:
        raise ValueError("Require 0 < sample <= size/2 and size <= 4999")
    rng = random.Random(seed)
    records = [(f"TR-{i+1000}", str(rng.randrange(10000, 99999)), f"Bin-{rng.randrange(50, 99)}")
               for i in range(size)]
    rng.shuffle(records)
    for i in range(sample):
        records[i] = (records[i][0], "", records[i][2])
    valid = rng.sample(records[sample:], sample)
    empty = records[:sample]
    missing = [(f"TR-{size+1000+i}", "", "") for i in range(sample)]
    rng.shuffle(records)
    csv = "Ticket,Amount,Location\n" + "".join(",".join(row) + "\n" for row in records)
    settings = Settings()
    settings.local_llm_model = ""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        settings.data_dir = Path(tmp)
        e = RAGEngine(settings)
        try:
            doc = e.add_document("transactions.csv", csv.encode())["document"]
            assert doc["status"] == "indexed"
            out = {"model": e.model_id, "seed": seed, "rows": size, "chunks": doc["chunk_count"],
                   "per_category": sample, "correct": {}, "errors": []}
            for label, cases in (("present", valid), ("empty", empty), ("missing", missing)):
                out["correct"][label] = 0
                for key, value, _ in cases:
                    q = f"What is the amount for ticket {key}?"
                    r = e.answer(q, allow_local_llm=False)
                    a, cites = r["answer"], r["citations"]
                    if value:
                        wanted = f"Ticket: {key}; Amount: {value};"
                        ok = (not r["abstained"] and wanted in a and {key} == set(re.findall(r"TR-\d+", a))
                              and any(wanted in c["text"] and f"[[{c['n']}]]" in a for c in cites))
                    else:
                        ok = r["abstained"] and not cites
                    if ok:
                        out["correct"][label] += 1
                    else:
                        out["errors"].append({"question": q, "expected": value or "abstain", "answer": a})
            return out
        finally:
            e.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--size", type=int, default=500)
    parser.add_argument("--sample", type=int, default=30)
    result = run(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    raise SystemExit(bool(result["errors"]))
