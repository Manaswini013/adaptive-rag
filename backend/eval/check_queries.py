"""Evaluate a user-supplied JSONL set in an isolated local index. No answer keys reach retrieval."""

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from app.config import Settings
from app.engine import RAGEngine


def run(cases, files, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output path. {output} already exists.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg = Settings()
        cfg.data_dir = Path(tmp)
        cfg.local_llm_model = ""
        os.environ["RAG_IMAGE_CAPTION"] = "cached"
        e = RAGEngine(cfg)
        try:
            docs = {}
            for key, path in files.items():
                doc = e.add_document(path.name, path.read_bytes())["document"]
                if doc["status"] != "indexed":
                    raise RuntimeError(f"{path.name} could not be fully indexed.")
                if doc["id"] in docs:
                    raise ValueError("Two sources point to the same file contents.")
                docs[doc["id"]] = key
                print(key, doc["filename"], doc["chunk_count"], flush=True)

            def key(cid):
                doc, index = cid.rsplit(":", 1)
                return docs[doc] + ":" + index

            counts = Counter()
            history = {}
            with output.open("x", encoding="utf8") as out:
                for i, t in enumerate(cases, 1):
                    q = t["User Query"]
                    chain = t.get("Conversation")
                    prev = history.get(chain, []) if chain else []
                    r = e.answer(q, document_ids=list(docs), history=prev, allow_local_llm=False)
                    info = r["details"]
                    if chain:
                        history[chain] = prev + [
                            dict(role="user", content=q),
                            dict(
                                role="assistant",
                                content=r["answer"],
                                study_state=info.get("study_state"),
                                ignore_study=r["abstained"],
                            ),
                        ]
                    # A separate retrieval-only call, always without history.
                    hits = [key(ev.id) for ev in e.retriever.hybrid(q, 5, set(docs))]
                    gold = set(t["Reference chunk keys"])
                    citations = r["citations"]
                    assert all(
                        c["document_id"] in docs and all(s in c["text"] for s in c["quotes"])
                        for c in citations
                    )
                    cited = list(dict.fromkeys(key(c["chunk_id"]) for c in citations))
                    if gold:
                        counts["cited_chunks"] += len(cited)
                        counts["relevant_cited_chunks"] += len(gold.intersection(cited))
                        counts["supported"] += 1
                        counts["hybrid_any"] += bool(gold.intersection(hits))
                        counts["hybrid_all"] += gold.issubset(hits)
                        counts["declined"] += r["abstained"]
                        counts["cited_any"] += bool(gold.intersection(cited))
                        counts["cited_all"] += gold.issubset(cited)
                        if len(gold) > 1:
                            counts["multi"] += 1
                            counts["multi_all"] += gold.issubset(hits)
                        if t.get("First rank targets"):
                            counts["ranking"] += 1
                            counts["first"] += bool(hits and hits[0] in t["First rank targets"])
                    elif t["Mode"] == "Abstain":
                        counts["unsupported"] += 1
                        counts["rejected"] += r["abstained"] and not cited
                    else:
                        counts["ambiguous"] += 1
                        counts["clarified"] += info["route"] == "clarify"
                    out.write(
                        json.dumps(
                            dict(
                                id=t["Test ID"],
                                query=q,
                                route=info["route"],
                                abstained=r["abstained"],
                                answer=r["answer"],
                                targets=sorted(gold),
                                hybrid=hits,
                                cited=cited,
                                pages=[c["page_start"] for c in citations],
                                signals=info.get("passage_search"),
                            ),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    if i % 25 == 0:
                        out.flush()
                        print(i, dict(counts), flush=True)
            print(e.model_id, json.dumps(counts, sort_keys=True))
            print("Exact chunk overlap and abstentions only. Inspect the answers for correctness.")
        finally:
            e.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("pdf", type=Path, nargs="?", help="Source P in the two-file study set")
    parser.add_argument("poster", type=Path, nargs="?", help="Source I in the two-file study set")
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Repeat for any additional or alternative labelled files",
    )
    parser.add_argument("--output", type=Path, required=True, help="A new results JSONL path")
    args = parser.parse_args()
    files = {key: path for key, path in [("P", args.pdf), ("I", args.poster)] if path}
    for entry in args.source:
        label, _, path = entry.partition("=")
        if not label or ":" in label or not path or label in files:
            parser.error("Each source needs a unique LABEL=PATH")
        files[label] = Path(path)
    if not files:
        parser.error("Specify the source files for the dataset")
    with args.dataset.open(encoding="utf-8-sig") as stream:
        run(
            [json.loads(line) for line in stream if line.strip()],
            files,
            args.output,
        )
