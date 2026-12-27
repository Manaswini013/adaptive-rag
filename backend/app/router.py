"""Cost-aware, evidence-guided adaptive router (the research contribution).

Idea: try the cheapest strategy that could plausibly answer, measure evidence
sufficiency, and escalate only when a *specific* signal says the evidence is lacking.
Every decision is logged with its reason so the route is explainable.

Ladder (relative cost units are documented in docs/ALGORITHMS.md):
    direct (1) -> vector (1) -> hybrid (2, reranked) -> context-expanded (+1) -> chain hop (+2) -> graph multi-hop (+3)
Which rung to start on, and which to jump to next, depends on query features and on
which sufficiency component failed. Abstain when the budget is spent without sufficiency.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from . import recall
from .evidence import EvidenceChunk, assemble, sufficiency, SECTION_CUES

STAGE_COST = {"direct": 1.0, "vector": 1.0, "hybrid": 2.0, "expanded": 1.0, "chain": 2.0, "graph": 3.0}

RELATIONAL = re.compile(
    r"\b(relat\w*|connect\w*|link\w*|between|both|in common|whose|who (?:\w+ ){0,4}(?:that|which|who)|"
    r"(?:the|a) \w+ (?:that|which|who) |carried by|used by|designed by|led by|funded by|managed by|supervis\w*|founded|works? (?:for|with|at)|"
    r"located|headquarter\w*|belongs?|member of|part of|reports? to|compare\w*|same)\b", re.I)
IDENTIFIER = re.compile(r"\"[^\"]+\"|'[^']+'|\b[A-Za-z]*\d+[A-Za-z0-9-]*\b|\b[A-Z]{2,}[a-z]?s?\b|\b\w+-\w+\b")


@dataclass
class RouteStep:
    stage: str
    reason: str
    chunks: int
    sufficiency: dict
    latency_ms: float
    extra: dict = field(default_factory=dict)


@dataclass
class RouteResult:
    route: str
    evidence: list[EvidenceChunk]
    assembly: object
    sufficiency: dict
    steps: list[RouteStep]
    features: dict
    cost_units: float
    abstained: bool
    hops: list[dict]
    expansion_log: list[dict]
    retrieval_ms: float
    rerank: dict = field(default_factory=dict)
    chain_log: list[dict] = field(default_factory=list)


def analyze_query(query: str, query_entities: list[str]) -> dict:
    identifiers = [m.group(0) for m in IDENTIFIER.finditer(query)]
    relational = bool(RELATIONAL.search(query)) and len(query_entities) >= 1 or len(query_entities) >= 3
    relational |= bool(re.search(r"\b(?:who|what|which)\b.*\b(?:\w+ed|held|built|made|run|led)\s+by\b", query, re.I))
    words = len(query.split())
    complexity = min(1.0, 0.15 * len(query_entities) + 0.02 * words + (0.3 if relational else 0))
    numerical = bool(re.search(r"\bhow (?:much|many|long|often|far|large|old)\b", query, re.I))
    return {"numeric_lookup": numerical, "words": words, "entities": query_entities, "entity_count": len(query_entities),
            "relational": relational, "keyword_critical": bool(identifiers), "identifiers": identifiers,
            "section_level": bool(SECTION_CUES.search(query)), "complexity": round(complexity, 3)}


class AdaptiveRouter:
    def __init__(self, engine):
        self.e = engine

    def _evaluate(self, query, evidence, q_entities, threshold=None):
        asm = assemble([ev.chunk for ev in evidence], self.e.full_texts([ev.chunk["document_id"] for ev in evidence]))
        suff = sufficiency(query, asm, evidence, q_entities,
                           self.e.settings.sufficiency_threshold if threshold is None else threshold,
                           idf=self.e.idf, entity_fn=self.e.entities_of)
        return asm, suff

    def route(self, query: str, document_ids: set[str] | None = None, broaden: bool = False,
              forced: str | None = None, profile=None, decomp=None) -> RouteResult:
        s = self.e.settings
        r = self.e.retriever
        t_start = time.perf_counter()
        self.e.ensure_graph()
        q_entities = self.e.graph.entities_in_text(query)
        f = analyze_query(query, q_entities)
        choice = recall.policy(self.e, query, document_ids, profile.type) if profile and not forced else {}
        if choice:
            f["feedback"] = choice
        threshold = choice.get("threshold", s.sufficiency_threshold)
        k = s.top_k * (2 if broaden or choice.get("widen") else 1)
        if profile is not None and not forced and profile.type in ("analytical", "descriptive"):
            k = int(k * 1.5)          # these questions need several supporting passages, not one
        rerank_report: dict = {}
        chain_log: list[dict] = []
        max_rounds = s.max_rounds + (1 if broaden else 0)
        steps: list[RouteStep] = []
        hops: list[dict] = []
        exp_log: list[dict] = []
        cost = 0.0
        evidence: list[EvidenceChunk] = []
        asm, suff = None, None
        stages_done: list[str] = []

        def run(stage: str, reason: str):
            nonlocal evidence, asm, suff, cost, hops, exp_log, chain_log
            t0 = time.perf_counter()
            extra = {}
            if stage == "vector":
                evidence = r.vector(query, k, document_ids)
            elif stage == "hybrid":
                # forced baselines keep the original (un-reranked) behaviour so ablations stay comparable
                subqueries = decomp.subqueries if s.multi_query and decomp and not forced else None
                evidence = r.hybrid(query, k, document_ids, rerank=False if forced else None,
                                    subqueries=subqueries, report=rerank_report)
                if rerank_report:
                    extra["rerank"] = dict(rerank_report)
            elif stage == "chain":
                new, chain_log = r.chain(decomp.chain, document_ids)
                seen = {ev.id for ev in evidence}
                evidence = evidence + [ev for ev in new if ev.id not in seen]
                extra["bridges"] = [b for x in chain_log for b in (x.get("bridges") or ([x["bridge"]] if x.get("bridge") else []))]
            elif stage == "expanded":
                need = suff.get("answer_type") if suff and not suff["checks"].get("answer_type_found", True) else None
                force_sec = bool(profile is not None and not forced and profile.type == "descriptive")
                evidence, log = r.expand(query, evidence, force_section=force_sec, need_answer_type=need)
                exp_log += log
                extra["added"] = sum(1 for x in log if "added" in x)
            elif stage == "graph":
                def stop(ev):
                    return self._evaluate(query, ev, q_entities, threshold)[1]["sufficient"]
                evidence, h = r.multihop(query, evidence, stop, s.max_hops + (1 if broaden else 0), document_ids=document_ids)
                hops += h
                extra["hops"] = max((x["hop"] for x in h), default=0)
            if not steps:
                # Retain the real first-stage ranking, before an early stop or
                # expansion changes the evidence supplied to the answerer.
                extra["ranked_chunk_ids"] = [ev.id for ev in evidence]
            cost += STAGE_COST[stage]
            asm, suff = self._evaluate(query, evidence, q_entities, threshold)
            stages_done.append(stage)
            steps.append(RouteStep(stage, reason, len(evidence), suff, round((time.perf_counter() - t0) * 1000, 1), extra))

        # ---------- forced strategies (used by evaluation baselines) ----------
        if forced:
            plan = {"vector": ["vector"], "hybrid": ["hybrid"], "expanded": ["hybrid", "expanded"],
                    "graph": ["hybrid", "expanded", "graph"]}[forced]
            for st in plan:
                if st == "graph":  # always-on graph: traverse regardless of sufficiency
                    def never(_): return False
                    t0 = time.perf_counter()
                    evidence, h = r.multihop(query, evidence, never, s.max_hops, document_ids=document_ids)
                    hops += h
                    cost += STAGE_COST["graph"]
                    asm, suff = self._evaluate(query, evidence, q_entities, threshold)
                    steps.append(RouteStep("graph", "forced baseline", len(evidence), suff,
                                           round((time.perf_counter() - t0) * 1000, 1)))
                else:
                    run(st, "forced baseline")
            route = forced
            return self._finish(route, evidence, asm, suff, steps, f, cost, hops, exp_log, t_start,
                                rerank_report, chain_log)

        # ---------- adaptive ----------
        wide = profile is not None and profile.type == "comparative"
        if f["keyword_critical"] or f["relational"] or f["numeric_lookup"] or wide or (decomp is not None and decomp.kind == "chain"):
            why = ("question contains exact identifiers/quoted terms; keyword matching is needed"
                   if f["keyword_critical"] else
                   "relational question; start with hybrid seeds for graph traversal" if f["relational"] else
                   "a quantity must match the requested measure; combine lexical and semantic matches"
                   if f["numeric_lookup"] else
                   "comparison needs several supporting passages; start with reranked hybrid search"
                   if wide else "multi-hop question; start with hybrid seeds for the chain")
            run("hybrid", why)
        elif choice.get("prefer_hybrid"):
            run("hybrid", "Ratings on similar questions favour keyword and semantic search together")
        else:
            run("vector", "cheapest semantic search first")
            # direct extractive: the single best chunk alone is enough
            if evidence:
                top = evidence[:1]
                a1, s1 = self._evaluate(query, top, q_entities, threshold)
                if s1["sufficient"] and s1["score"] >= s.direct_threshold and not f["section_level"]:
                    steps.append(RouteStep("direct", f"top chunk alone scores {s1['score']:.2f} >= direct threshold "
                                                     f"{s.direct_threshold}", 1, s1, 0.0))
                    return self._finish("direct", top, a1, s1, steps, f, cost, hops, exp_log, t_start)

        while not suff["sufficient"] and len(stages_done) < max_rounds:
            if (time.perf_counter() - t_start) * 1000 > s.latency_budget_ms:
                steps.append(RouteStep("stop", "latency budget exhausted", len(evidence), suff, 0.0))
                break
            nxt, why = self._next_stage(f, suff, stages_done, decomp)
            if nxt is None:
                break
            run(nxt, why)

        if suff["sufficient"]:
            route = stages_done[-1]
        else:
            route = "abstain"
        return self._finish(route, evidence, asm, suff, steps, f, cost, hops, exp_log, t_start, rerank_report,
                            chain_log)

    def _next_stage(self, f: dict, suff: dict, done: list[str], decomp=None) -> tuple[str | None, str]:
        missing = suff.get("uncovered_terms", [])
        ent_gap = suff["query_entities"] and suff["entity_coverage"] < 1.0
        if "hybrid" not in done:
            return "hybrid", (f"vector evidence insufficient (score {suff['score']:.2f}); "
                              f"adding keyword search for missing terms {missing[:4]}" if missing else
                              f"vector evidence insufficient (score {suff['score']:.2f}); fusing keyword ranking")
        if decomp is not None and decomp.kind == "chain" and "chain" not in done:
            return "chain", ("multi-hop question: answering the inner question first, then using the entity it "
                             "finds to search for the second fact")
        if f["relational"] and "graph" not in done and (ent_gap or suff["answer_coverage"] < 0.75):
            return "graph", ("relational question and question entities not yet connected by evidence"
                             if ent_gap else "relational question; answer not localised in one passage")
        if "expanded" not in done:
            if suff["unresolved_reference"]:
                return "expanded", "best passage starts with an unresolved reference ('this', 'it', ...)"
            if not suff["checks"].get("answer_type_found", True):
                return "expanded", f"question asks for a {suff.get('answer_type')} that the evidence lacks; checking neighbours"
            if suff["term_coverage"] > suff["answer_coverage"] or f["section_level"]:
                return "expanded", "query terms are spread across chunks; recovering neighbouring context"
            return "expanded", "evidence still insufficient; checking neighbouring chunks"
        if "graph" not in done and (suff["query_entities"] or f["entity_count"]):
            return "graph", "evidence still insufficient; following entity relationships"
        return None, ""

    def _finish(self, route, evidence, asm, suff, steps, f, cost, hops, exp_log, t_start, rerank=None,
                chain_log=None) -> RouteResult:
        return RouteResult(route=route, evidence=evidence, assembly=asm, sufficiency=suff, steps=steps,
                           features=f, cost_units=cost, abstained=not (suff or {}).get("sufficient", False), hops=hops,
                           expansion_log=exp_log, retrieval_ms=round((time.perf_counter() - t_start) * 1000, 1),
                           rerank=rerank or {}, chain_log=chain_log or [])
