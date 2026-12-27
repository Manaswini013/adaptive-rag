"""Retrieval strategies. Each is independently callable and testable:
vector, bm25, hybrid (reciprocal rank fusion), context expansion, graph multi-hop."""
from __future__ import annotations

import logging

from .decompose import Chain, bridge_candidates
from . import discovery, question_focus, reference_notes
from .evidence import EvidenceChunk, ANAPHORA, SECTION_CUES, type_found, query_profile
from .text_utils import content_terms, split_sentences


log = logging.getLogger(__name__)


class Retriever:
    def __init__(self, engine):
        self.e = engine  # RAGEngine: db, vectors, embedder, bm25, graph, settings

    # ------------------------------------------------------------ A. vector
    def vector(self, query: str, k: int, document_ids: set[str] | None = None) -> list[EvidenceChunk]:
        where = {"document_id": {"$in": sorted(document_ids)}} if document_ids else None
        try:
            hits = self.e.vectors.query(self.e.embed_query(query), k, where)
        except Exception as exc:
            # Adaptive routing escalates an empty vector stage to lexical search.
            log.warning("Vector lookup unavailable (%s), retaining lexical search", type(exc).__name__)
            return []
        rows = self.e.db.chunks_by_ids([h[0] for h in hits])
        return [EvidenceChunk(rows[cid], sim, "vector", f"vector similarity {sim:.3f}", vector_sim=sim)
                for cid, sim in hits if cid in rows and rows[cid]["index_status"] == "indexed"]

    # ------------------------------------------------------------ B. BM25
    def bm25(self, query: str, k: int, document_ids: set[str] | None = None) -> list[EvidenceChunk]:
        self.e.ensure_bm25()
        hits = self.e.bm25.search(query, k, document_ids)
        rows = self.e.db.chunks_by_ids([h[0] for h in hits])
        return [EvidenceChunk(rows[cid], s, "bm25", f"BM25 score {s:.2f}") for cid, s in hits if cid in rows]

    # ------------------------------------------------------------ C. hybrid
    def hybrid(self, query: str, k: int, document_ids: set[str] | None = None, rerank: bool | None = None,
               subqueries: list[str] | None = None, report: dict | None = None) -> list[EvidenceChunk]:
        """Reciprocal rank fusion: score = sum over lists of weight / (rrf_k + rank).
        Uses ranks only, so cosine similarities and BM25 scores are never added together.

        * subqueries: extra queries (e.g. one per side of a comparison). Each contributes its own vector and
          BM25 lists to the fusion (weight 0.8), so evidence for every part of the question is recalled.
        * rerank: re-score the fused candidates with the reranker and drop near-duplicates (default: on unless
          RAG_RERANKER=off). rerank=False reproduces the original behaviour (used by evaluation baselines).
        * report: optional dict that receives reranker diagnostics."""
        s = self.e.settings
        do_rerank = (s.reranker != "off") if rerank is None else rerank
        note_plan=None
        if do_rerank:
            query=question_focus.clean(query)
            if question_focus.missing(discovery.normalize(query)):
                if report is not None:
                    report.update(method="off",candidates=0,note="Missing subject or inputs")
                return []
            note_plan=reference_notes.plan(query)
            if note_plan and note_plan.hint!=query:
                subqueries=[*(subqueries or []),note_plan.hint]
        depth = max(k * 3, 10)
        if do_rerank:
            depth = max(depth, s.rerank_candidates)
        queries = [(query, 1.0)] + [(q, 0.8) for q in (subqueries or []) if q and q != query][:6]
        rk = s.rrf_k
        fused: dict[str, dict] = {}
        for qtext, weight in queries:
            vec = self.vector(qtext, depth, document_ids)
            kw = self.bm25(qtext, depth, document_ids)
            for lst, name in ((vec, "vector"), (kw, "bm25")):
                for rank, ev in enumerate(lst, start=1):
                    f = fused.setdefault(ev.id, {"chunk": ev.chunk, "score": 0.0, "ranks": {}, "sim": None})
                    f["score"] += weight / (rk + rank)
                    f["ranks"].setdefault(name, rank)
                    if ev.vector_sim is not None and (f["sim"] is None or qtext == query):
                        f["sim"] = ev.vector_sim
        if any(f["sim"] is not None for f in fused.values()) and any(f["sim"] is None for f in fused.values()):
            # fill in similarity for BM25-only hits so sufficiency sees a comparable signal
            missing = [cid for cid, f in fused.items() if f["sim"] is None]
            try:
                embs = self.e.vectors.get_embeddings(missing)
                qv = self.e.embed_query(query)
            except Exception as exc:
                log.warning("Could not add vector similarities (%s)", type(exc).__name__)
                embs = {}
            for cid in missing:
                if cid in embs:
                    fused[cid]["sim"] = sum(a * b for a, b in zip(qv, embs[cid]))
        ranked = sorted(fused.items(), key=lambda x: x[1]["score"], reverse=True)
        # Preserve exact identifier hits when the semantic and lexical lists
        # agree on many similar distractors and would crowd out an exact row.
        if do_rerank:
            codes = set(query_profile(query)["critical"])
            if codes:
                def has_id(pair):
                    c = pair[1]["chunk"]
                    return codes <= set(content_terms((c.get("section") or "") + " " + c["text"]))
                ranked.sort(key=has_id, reverse=True)
        cands = []
        for cid, f in ranked[:depth]:
            why = ", ".join(f"{n} rank {r}" for n, r in f["ranks"].items())
            cands.append(EvidenceChunk(f["chunk"], f["score"], "hybrid", f"RRF ({why})", vector_sim=f["sim"]))
        if not do_rerank:
            return cands[:k]
        picked, rep = self.e.reranker.rerank(query, cands, k, subqueries)
        if report is not None:
            report.update(rep)
            if fused and not any(f["sim"] is not None for f in fused.values()):
                report["note"] = "No vector hits available. Used keyword search only."
        if note_plan:
            # Preserve precise API names even when a common word in the
            # question is a stronger vector match for a different topic.
            ranked=sorted(cands,key=lambda c:-reference_notes.score(note_plan,c.chunk["text"],c.chunk["filename"]))
            promoted=[c for c in ranked if reference_notes.score(note_plan,c.chunk["text"],c.chunk["filename"])>0]
            return list({c.id:c for c in promoted+picked}.values())[:k]
        return self.e.parents.complete(query, document_ids, picked, k)

    # ------------------------------------------------------------ C2. one retrieval per document
    def per_document(self, query: str, document_ids: list[str], k_each: int,
                     subqueries: list[str] | None = None) -> dict[str, list[EvidenceChunk]]:
        """Best chunks from each document separately, so one long document cannot crowd out the others
        (needed for multi-document questions and comparisons)."""
        out: dict[str, list[EvidenceChunk]] = {}
        for d in document_ids:
            hits = self.hybrid(query, k_each, {d}, subqueries=subqueries)
            if hits:
                out[d] = hits
        return out

    def rank_documents(self, query: str, document_ids: set[str] | None, limit: int) -> list[str]:
        """Documents most relevant to the query, by the summed fused score of their top chunks."""
        hits = self.hybrid(query, max(12, limit * 4), document_ids, rerank=False)
        agg: dict[str, float] = {}
        for h in hits:
            agg[h.chunk["document_id"]] = agg.get(h.chunk["document_id"], 0.0) + h.score
        return [d for d, _ in sorted(agg.items(), key=lambda x: -x[1])][:limit]

    # ------------------------------------------------------------ C3. chain (multi-hop with a bridge entity)
    def chain(self, chain: Chain, document_ids: set[str] | None, k: int = 3) -> tuple[list[EvidenceChunk], list[dict]]:
        """Hop 1 answers the inner question; the entity found there replaces {bridge} in the outer question,
        which is hop 2. Returns the evidence of both hops and a log of what was bridged."""
        log: list[dict] = []
        inner = self.hybrid(chain.inner, k, document_ids)
        for ev in inner:
            ev.hop = 1
        bridges = bridge_candidates([ev.chunk["text"] for ev in inner], chain.inner, chain.answer_kind)
        out = list(inner)
        log.append({"hop": 1, "question": chain.inner, "chunks": [ev.id for ev in inner], "bridges": bridges})
        have = {ev.id for ev in out}
        for b in bridges:
            outer_q = chain.outer_template.replace("{bridge}", b)
            second = self.hybrid(outer_q, k, document_ids)
            for ev in second:
                if ev.id in have:
                    continue
                have.add(ev.id)
                out.append(EvidenceChunk(ev.chunk, ev.score, "chain", f"hop 2: '{outer_q}' (bridge: {b})",
                                         vector_sim=ev.vector_sim, hop=2))
            log.append({"hop": 2, "question": outer_q, "bridge": b, "chunks": [ev.id for ev in second]})
        return out, log

    # ------------------------------------------------------------ D. context expansion
    def expand(self, query: str, evidence: list[EvidenceChunk], max_seeds: int = 3,
               force_section: bool = False, need_answer_type: str | None = None) -> tuple[list[EvidenceChunk], list[dict]]:
        """Selectively add neighbours / group members. Returns new evidence and a log of why."""
        s = self.e.settings
        have = {ev.id for ev in evidence}
        added: list[EvidenceChunk] = []
        log: list[dict] = []
        budget = s.max_context_chars - sum(len(ev.chunk["text"]) for ev in evidence)
        qterms = set(content_terms(query))
        section_level = force_section or bool(SECTION_CUES.search(query))

        def add(chunk: dict, seed: EvidenceChunk, why: str, source: str = "neighbor") -> bool:
            nonlocal budget
            if chunk["id"] in have or chunk["index_status"] != "indexed":
                return False
            if len(chunk["text"]) > budget:
                log.append({"seed": seed.id, "skipped": chunk["id"], "reason": "context budget reached"})
                return False
            have.add(chunk["id"])
            budget -= len(chunk["text"])
            added.append(EvidenceChunk(chunk, seed.score * 0.9, source, why, vector_sim=seed.vector_sim))
            log.append({"seed": seed.id, "added": chunk["id"], "reason": why})
            return True

        for seed in evidence[:max_seeds]:
            c = seed.chunk
            group = [g for g in self.e.group_chunks(c["group_id"]) if g["index_status"] == "indexed"]
            by_pos = {g["position"]: g for g in group}
            sents = split_sentences(c["text"])
            heading_q = c.get("section") and set(content_terms(c["section"])) & qterms

            if section_level and heading_q or force_section:
                for g in group[: s.max_chunks_per_group]:
                    add(g, seed, f"question asks about the whole section '{c.get('section')}'", "group")
                continue
            # 1. starts mid-thought or with an unresolved reference -> previous chunk
            first = sents[0] if sents else ""
            if first and (first[0].islower() or ANAPHORA.match(first)):
                prev = by_pos.get(c["position"] - 1)
                if prev:
                    add(prev, seed, "chunk starts with an unresolved reference or mid-sentence")
            # 2. ends without terminal punctuation or with ':' -> next chunk
            tail = c["text"].rstrip()[-1:]
            if tail and tail not in ".!?\"')" or tail == ":":
                nxt = by_pos.get(c["position"] + 1)
                if nxt:
                    add(nxt, seed, "chunk ends mid-sentence or introduces a list")
            # 3. query terms missing here but present in a neighbour within the window
            missing = qterms - set(content_terms(c["text"]))
            if missing:
                for d in range(1, s.neighbor_window + 1):
                    for pos in (c["position"] - d, c["position"] + d):
                        nb = by_pos.get(pos)
                        if nb and missing & set(content_terms(nb["text"])):
                            add(nb, seed, f"neighbour contains missing query terms: {', '.join(sorted(missing & set(content_terms(nb['text']))))}")
            # 4. the question asks for a number/date/name/place that the chunk lacks
            if need_answer_type:
                if not type_found(need_answer_type, c["text"], query):
                    for d in range(1, s.neighbor_window + 1):
                        for pos in (c["position"] + d, c["position"] - d):
                            nb = by_pos.get(pos)
                            if nb and type_found(need_answer_type, nb["text"], query):
                                add(nb, seed, f"question asks for a {need_answer_type}; neighbour may contain it")
        return evidence + added, log

    # ------------------------------------------------------------ E. graph multi-hop
    def multihop(self, query: str, seeds: list[EvidenceChunk], stop_check, max_hops: int,
                 per_hop: int = 3, document_ids: set[str] | None = None) -> tuple[list[EvidenceChunk], list[dict]]:
        """Follow grounded entity edges from query entities and seed chunks.
        stop_check(evidence) -> bool decides when evidence is sufficient.
        document_ids: when the user selected documents, the traversal must stay inside them (the entity graph
        itself spans every document)."""
        g = self.e.graph
        self.e.ensure_graph()
        evidence = list(seeds)
        have = {ev.id for ev in evidence}
        hops_log: list[dict] = []
        q_entities = g.entities_in_text(query)
        frontier = list(dict.fromkeys(q_entities + [ent for ev in seeds[:2] for ent in g.chunk_entities(ev.id)]))
        visited = set(frontier)
        qterms = set(content_terms(query))
        budget = self.e.settings.max_context_chars - sum(len(ev.chunk["text"]) for ev in evidence)

        # Hop 0: make sure every entity named in the question has at least one supporting chunk
        for ent in q_entities:
            if not any(ent in g.chunk_entities(ev.id) for ev in evidence):
                cands = self.e.db.chunks_by_ids(sorted(g.mention_chunks(ent)))
                if document_ids:
                    cands = {cid: c for cid, c in cands.items() if c["document_id"] in document_ids}
                best = max(cands.values(), key=lambda c: len(qterms & set(content_terms(c["text"]))), default=None)
                if best and best["id"] not in have and len(best["text"]) <= budget:
                    have.add(best["id"])
                    budget -= len(best["text"])
                    evidence.append(EvidenceChunk(best, 0.5, "graph", f"mentions question entity '{ent}'", hop=0))
                    hops_log.append({"hop": 0, "entity": ent, "chunk_id": best["id"], "relation": "mentioned in question"})

        for hop in range(1, max_hops + 1):
            if stop_check(evidence):
                break
            candidates: dict[str, dict] = {}
            for ent in frontier:
                for edge in g.neighbors(ent):
                    cid = edge["chunk_id"]
                    if cid in have:
                        continue
                    other = edge["to"]
                    rel = (edge.get("relation") or "")
                    score = len(qterms & set(content_terms(edge["sentence"]))) + (0.5 if other not in visited else 0)
                    if cid not in candidates or candidates[cid]["score"] < score:
                        candidates[cid] = {"score": score, "from": ent, "to": other, "relation": rel}
            if document_ids and candidates:
                in_scope = self.e.db.chunks_by_ids(sorted(candidates))
                candidates = {cid: v for cid, v in candidates.items()
                              if cid in in_scope and in_scope[cid]["document_id"] in document_ids}
            if not candidates:
                break
            ranked = sorted(candidates.items(), key=lambda x: x[1]["score"], reverse=True)[:per_hop]
            rows = self.e.db.chunks_by_ids([cid for cid, _ in ranked])
            next_frontier: list[str] = []
            for cid, info in ranked:
                c = rows.get(cid)
                if not c or c["index_status"] != "indexed" or len(c["text"]) > budget:
                    continue
                have.add(cid)
                budget -= len(c["text"])
                evidence.append(EvidenceChunk(c, 0.4 / hop, "graph",
                                              f"hop {hop}: {info['from']} —[{info['relation']}]→ {info['to']}", hop=hop))
                hops_log.append({"hop": hop, "from": info["from"], "relation": info["relation"],
                                 "to": info["to"], "chunk_id": cid})
                if info["to"] not in visited:
                    visited.add(info["to"])
                    next_frontier.append(info["to"])
            frontier = next_frontier
            if not frontier:
                break
        return evidence, hops_log
