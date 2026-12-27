"""Reproducible experiment runner.

    python -m eval.run_experiments                  # all baselines, default dataset/corpus
    python -m eval.run_experiments --dataset my.jsonl --corpus my_docs/

Each baseline is run on a fresh, isolated index under eval/runs/ (never your app data),
with the same questions, the same answering logic (extractive + sufficiency check) and
no generative model, so differences come from retrieval/routing only.

Outputs (eval/results/): latest.json, summary.csv, per_question.csv, RESULTS.md
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import platform
import re
import shutil
import statistics
import time
from pathlib import Path

from app.config import Settings
from app.embeddings import embedder_status
from app.engine import RAGEngine
from itertools import zip_longest

EVAL_DIR = Path(__file__).resolve().parent
RUNS = EVAL_DIR / "runs"
RESULTS = EVAL_DIR / "results"

BASELINES = [
    # name, description, forced strategy (None = adaptive), chunk overlap override
    ("B1_vector_no_overlap", "Vector-only retrieval, chunks without overlap", "vector", 0),
    ("B2_vector_overlap", "Vector-only retrieval, overlapping chunks", "vector", None),
    ("B3_hybrid", "Hybrid vector + BM25 (reciprocal rank fusion)", "hybrid", None),
    ("B4_context_expanded", "Hybrid + selective context expansion over logical groups", "expanded", None),
    ("B5_graph_always", "Always-on graph multi-hop (hybrid + expansion + graph every time)", "graph", None),
    ("B6_adaptive", "Cost-aware adaptive router with context expansion (proposed)", None, None),
]
RECALL_K = 5


def norm(s: str) -> str:
    s = re.sub(r"([a-z])-\s+([a-z])", r"\1-\2", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def contains(hay: str, needle: str) -> bool:
    return norm(needle) in norm(hay)


def load_dataset(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_engine(name: str, corpus: Path, overlap: int | None, threshold: float | None = None) -> RAGEngine:
    run_dir = RUNS / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    s = Settings()
    s.data_dir = run_dir
    s.local_llm_model = ""  # evaluation never uses a generator
    if overlap is not None:
        s.chunk_overlap = overlap
    if threshold is not None:
        s.sufficiency_threshold = threshold
    e = RAGEngine(s)
    for f in sorted(corpus.iterdir()):
        if f.suffix.lower() in s.allowed_extensions:
            doc = e.add_document(f.name, f.read_bytes())["document"]
            if doc["status"] != "indexed":
                raise RuntimeError(f"Evaluation indexing incomplete for {f.name}: {doc['status']}")
    return e


def ranked_list(e: RAGEngine, details: dict) -> list[dict]:
    """Measure the actual retrieval, never a second search. For multi-part
    questions interleave the per-part rankings and count each chunk once."""
    rankings = [st["ranked_chunk_ids"] for st in details.get("steps", []) if st.get("ranked_chunk_ids")]
    ids = list(dict.fromkeys(cid for group in zip_longest(*rankings) for cid in group if cid))
    rows = e.db.chunks_by_ids(ids)
    return [rows[cid] for cid in ids if cid in rows]


def evaluate_question(e: RAGEngine, item: dict, forced: str | None) -> dict:
    q = item["question"]
    t0 = time.perf_counter()
    res = e.answer(q, forced=forced, allow_local_llm=False, return_context=True)
    total_ms = (time.perf_counter() - t0) * 1000
    d = res["details"]
    ev_phrases = item.get("evidence", [])
    row = {"id": item["id"], "category": item["category"], "question": q, "answerable": item["answerable"],
           "abstained": res["abstained"], "route": d.get("route"), "rounds": d.get("rounds"),
           "chunks_retrieved": d.get("chunks_retrieved"), "hops": d.get("hop_count"),
           "retrieval_ms": d.get("retrieval_ms"), "total_ms": round(total_ms, 2), "cost_units": d.get("cost_units"),
           "external_api_calls": d.get("external_api_calls", 0),
           "duplicate_rate_raw": d.get("duplicate_rate_raw"), "context_chars": d.get("context_chars"),
           "answer": res["answer"]}

    # Never count the repeated question in a multipart heading or a missing-info
    # notice as the answer. Keep the original substring score for auditing.
    row["original_match"] = ((not res["abstained"]) and all(contains(res["answer"], x) for x in item["expected"])
                             if item["answerable"] else res["abstained"])
    if item["answerable"]:
        body = " ".join(s["text"] for s in res["segments"] if s["chunk_ids"])
        calc = d.get("calculation") or {}
        if calc.get("ok"):
            body += " " + calc.get("expression", "")
        row["correct"] = bool(row["original_match"] and res["citations"]
                              and all(contains(body, x) for x in item["expected"]))
    else:
        row["correct"] = res["abstained"]
    if any(contains(res["answer"], x) for x in item.get("forbidden", [])):
        row["correct"] = False
    row["false_answer"] = (not item["answerable"]) and not res["abstained"]

    # retrieval quality (answerable only)
    if item["answerable"] and ev_phrases:
        ranked = ranked_list(e, d)
        hit_ranks = [i + 1 for i, c in enumerate(ranked) if any(contains(c["text"], p) for p in ev_phrases)]
        found_k = {p for p in ev_phrases for c in ranked[:RECALL_K] if contains(c["text"], p)}
        row["recall_at_k"] = len(found_k) / len(ev_phrases)
        row["mrr"] = 1 / hit_ranks[0] if hit_ranks else 0.0
        context = res.get("context_text", "")
        row["evidence_completeness"] = sum(contains(context, p) for p in ev_phrases) / len(ev_phrases)

    # citation quality (answered questions)
    if not res["abstained"] and res["citations"]:
        cites = res["citations"]
        if ev_phrases:
            relevant = [c for c in cites if any(contains(c["text"], p) or any(contains(p, qq) or contains(qq, p)
                                                                             for qq in c["quotes"]) for p in ev_phrases)]
            row["citation_precision"] = len(relevant) / len(cites)
            row["citation_coverage"] = sum(any(contains(c["text"], p) for c in cites) for p in ev_phrases) / len(ev_phrases)
        # unsupported claims: answer sentences not found verbatim in the chunks they cite
        claims = list(res["segments"])
        unsupported = 0
        for sg in claims:
            cited_text = " ".join(c["text"] for c in cites if c["chunk_id"] in sg["chunk_ids"])
            if not contains(cited_text, sg["text"]):
                unsupported += 1
        row["unsupported_claim_rate"] = unsupported / len(claims) if claims else 0.0
        row["n_citations"] = len(cites)
    return row


def mean(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(statistics.fmean(vals), 4) if vals else None


def summarize(name: str, desc: str, rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["correct"])
    return {
        "baseline": name, "description": desc, "questions": len(rows),
        "accuracy": mean([{"c": float(r["correct"])} for r in rows], "c"),
        "answerable_accuracy": mean([{"c": float(r["correct"])} for r in ans], "c"),
        "abstention_accuracy": mean([{"c": float(r["correct"])} for r in unans], "c"),
        "false_answer_rate_on_unanswerable": mean([{"c": float(r["false_answer"])} for r in unans], "c"),
        "abstention_rate_on_answerable": mean([{"c": float(r["abstained"])} for r in ans], "c"),
        f"recall@{RECALL_K}": mean(ans, "recall_at_k"), "mrr": mean(ans, "mrr"),
        "evidence_completeness": mean(ans, "evidence_completeness"),
        "citation_precision": mean(rows, "citation_precision"), "citation_coverage": mean(rows, "citation_coverage"),
        "unsupported_claim_rate": mean(rows, "unsupported_claim_rate"),
        "duplicate_rate_raw": mean(rows, "duplicate_rate_raw"),
        "avg_chunks_retrieved": mean(rows, "chunks_retrieved"), "avg_rounds": mean(rows, "rounds"),
        "avg_retrieval_ms": mean(rows, "retrieval_ms"), "p50_total_ms": round(statistics.median(r["total_ms"] for r in rows), 2),
        "avg_cost_units": mean(rows, "cost_units"), "external_api_calls": sum(r["external_api_calls"] for r in rows),
        "estimated_api_cost_usd": 0.0,
        "accuracy_by_category": {k: round(sum(v) / len(v), 3) for k, v in sorted(by_cat.items())},
        "routes": {rt: sum(1 for r in rows if r["route"] == rt) for rt in sorted({r["route"] for r in rows})},
    }


def run(dataset: Path, corpus: Path, thresholds: list[float]) -> dict:
    from eval import build_corpus
    if corpus == EVAL_DIR / "corpus" and not any(corpus.glob("*.pdf")):
        build_corpus.main()
    items = load_dataset(dataset)
    if not items:
        raise ValueError("The evaluation dataset is empty")
    RUNS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    summaries, per_q = [], []
    engines: dict = {}
    for name, desc, forced, overlap in BASELINES:
        key = f"overlap{overlap}"
        if key not in engines:
            engines[key] = build_engine(key, corpus, overlap)
        e = engines[key]
        e.answer("warm-up question about the corpus", allow_local_llm=False)
        rows = []
        for item in items:
            row = evaluate_question(e, item, forced)
            row["baseline"] = name
            rows.append(row)
        summaries.append(summarize(name, desc, rows))
        per_q += rows
        print(f"{name:24s} acc={summaries[-1]['accuracy']:.3f} cost={summaries[-1]['avg_cost_units']} "
              f"ms={summaries[-1]['avg_retrieval_ms']}")

    # threshold sensitivity for the adaptive router (same questions; see limitations)
    sweep = []
    base = engines[f"overlap{None}"]
    for th in thresholds:
        base.settings.sufficiency_threshold = th
        rows = [evaluate_question(base, it, None) for it in items]
        s = summarize(f"adaptive@{th}", "", rows)
        sweep.append({"threshold": th, "accuracy": s["accuracy"], "answerable_accuracy": s["answerable_accuracy"],
                      "false_answer_rate_on_unanswerable": s["false_answer_rate_on_unanswerable"],
                      "abstention_rate_on_answerable": s["abstention_rate_on_answerable"],
                      "avg_cost_units": s["avg_cost_units"]})
    base.settings.sufficiency_threshold = Settings().sufficiency_threshold

    by = {s["baseline"]: s for s in summaries}
    ref, ours = by["B5_graph_always"], by["B6_adaptive"]
    comparison = {
        "reference_baseline": "B5_graph_always",
        "cost_units_reduction_pct": round(100 * (1 - ours["avg_cost_units"] / ref["avg_cost_units"]), 1) if ref["avg_cost_units"] else 0,
        "retrieval_latency_reduction_pct": round(100 * (1 - ours["avg_retrieval_ms"] / ref["avg_retrieval_ms"]), 1) if ref["avg_retrieval_ms"] else 0,
        "accuracy_difference_pts": round(100 * (ours["accuracy"] - ref["accuracy"]), 1),
        "note": "Cost units count retrieval work. They do not represent monetary charges.",
    }
    st = embedder_status()
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "dataset": str(dataset.name), "corpus": str(corpus.name),
        "questions": len(items),
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "embedding_model": st["model_id"], "embedding_is_fallback": st["is_fallback"]},
        "settings": {k: v for k, v in dataclasses.asdict(Settings()).items()
                     if k in ("chunk_size", "chunk_overlap", "top_k", "neighbor_window", "max_rounds", "max_context_chars",
                              "max_hops", "sufficiency_threshold", "direct_threshold", "rrf_k", "max_chunks_per_group")},
        "baselines": summaries, "comparison": comparison, "threshold_sweep": sweep,
    }
    (RESULTS / "latest.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    flat_keys = [k for k in summaries[0] if not isinstance(summaries[0][k], dict)]
    with open(RESULTS / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=flat_keys)
        w.writeheader()
        for s in summaries:
            w.writerow({k: s[k] for k in flat_keys})
    pq_keys = ["baseline", "id", "category", "question", "answerable", "correct", "original_match", "abstained", "false_answer", "route",
               "rounds", "hops", "chunks_retrieved", "recall_at_k", "mrr", "evidence_completeness", "citation_precision",
               "citation_coverage", "unsupported_claim_rate", "duplicate_rate_raw", "retrieval_ms", "total_ms",
               "cost_units", "external_api_calls", "answer"]
    with open(RESULTS / "per_question.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=pq_keys, extrasaction="ignore")
        w.writeheader()
        for r in per_q:
            w.writerow(r)
    (RESULTS / "RESULTS.md").write_text(render_markdown(out), encoding="utf-8")
    for e in engines.values():
        e.close()
    return out


def fmt(v, pct=False):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v * 100:.1f}%" if pct else f"{v:.3f}" if v < 10 else f"{v:.1f}"
    return str(v)


def render_markdown(out: dict) -> str:
    env = out["environment"]
    lines = [f"# Evaluation results ({out['generated_at']})", "",
             f"Dataset: `{out['dataset']}` ({out['questions']} questions). Embedding model: `{env['embedding_model']}`"
             + (" (deterministic fallback)" if env["embedding_is_fallback"] else ""),
             "", "## Baselines", "",
             "| Baseline | Acc. | Ans. acc. | Abstain acc. | Recall@5 | MRR | Evid. compl. | Cite prec. | Cite cov. | Unsupp. | Dup. raw | Chunks | Rounds | Retr. ms | Cost units |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in out["baselines"]:
        lines.append(f"| {s['baseline']} | {fmt(s['accuracy'], True)} | {fmt(s['answerable_accuracy'], True)} | "
                     f"{fmt(s['abstention_accuracy'], True)} | {fmt(s['recall@5'])} | {fmt(s['mrr'])} | "
                     f"{fmt(s['evidence_completeness'])} | {fmt(s['citation_precision'])} | {fmt(s['citation_coverage'])} | "
                     f"{fmt(s['unsupported_claim_rate'])} | {fmt(s['duplicate_rate_raw'])} | {fmt(s['avg_chunks_retrieved'])} | "
                     f"{fmt(s['avg_rounds'])} | {fmt(s['avg_retrieval_ms'])} | {fmt(s['avg_cost_units'])} |")
    lines += ["", "Scores use cited source text or verified calculations. Recall and MRR use the recorded first-stage lists, interleaved by rank for multiple parts. Accuracy on synthetic fixtures does not establish performance on unseen documents.",
              "", "## Accuracy by question category", "",
              "| Baseline | " + " | ".join(out["baselines"][0]["accuracy_by_category"]) + " |",
              "|---|" + "---|" * len(out["baselines"][0]["accuracy_by_category"])]
    for s in out["baselines"]:
        lines.append(f"| {s['baseline']} | " + " | ".join(fmt(v, True) for v in s["accuracy_by_category"].values()) + " |")
    c = out["comparison"]
    lines += ["", "## Cost comparison", "",
              f"Against **{c['reference_baseline']}**: cost units {c['cost_units_reduction_pct']}% lower, "
              f"retrieval latency {abs(c['retrieval_latency_reduction_pct'])}% "
              f"{'lower' if c['retrieval_latency_reduction_pct'] >= 0 else 'higher'}, accuracy difference "
              f"{c['accuracy_difference_pts']:+} points.", "",
              f"No external API calls were made in the document baselines. {c['note']}", "",
              "## Routes chosen by the adaptive router", "",
              ", ".join(f"{k}: {v}" for k, v in out["baselines"][-1]["routes"].items()), "",
              "## Sufficiency-threshold sensitivity (adaptive router)", "",
              "| Threshold | Acc. | Ans. acc. | False answers on unanswerable | Abstained on answerable | Cost units |",
              "|---|---|---|---|---|---|"]
    for r in out["threshold_sweep"]:
        lines.append(f"| {r['threshold']} | {fmt(r['accuracy'], True)} | {fmt(r['answerable_accuracy'], True)} | "
                     f"{fmt(r['false_answer_rate_on_unanswerable'], True)} | {fmt(r['abstention_rate_on_answerable'], True)} | "
                     f"{fmt(r['avg_cost_units'])} |")
    lines += ["", "The sweep uses the same questions as the main table, so it is a sensitivity analysis, "
              "not an unbiased calibration. Calibrate on a separate labelled set for your own documents.", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=EVAL_DIR / "dataset.jsonl")
    ap.add_argument("--corpus", type=Path, default=EVAL_DIR / "corpus")
    ap.add_argument("--thresholds", type=float, nargs="*", default=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8])
    a = ap.parse_args()
    out = run(a.dataset, a.corpus, a.thresholds)
    print(json.dumps(out["comparison"], indent=2))
    print(f"Results written to {RESULTS}")


if __name__ == "__main__":
    main()
