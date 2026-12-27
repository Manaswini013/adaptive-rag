"""Question-type specific answering, mixed into RAGEngine.

Each pipeline returns the same response shape as the standard path
    {answer, abstained, citations, segments, details, suggestions, context_text, missing_information}
so the API and UI treat all question types uniformly. Principles shared by all of them:

  * every statement is a verbatim sentence from the documents (extractive) or a generated statement that
    passed verify.py, and carries a citation to its chunk (page / slide / sheet);
  * anything the documents do not cover is listed under "missing_information" and shown to the user instead of
    being papered over;
  * nothing is computed unless every operand was found in the evidence (numeric.py).
"""
from __future__ import annotations

import re
import time

from .evidence import (EvidenceChunk, passage_sentences, query_profile, select_sentences)
from .generation import GenerationError, local_llm_available, local_synthesize
from .numeric import calculate, extract_quantities, parse_row
from .question_types import QuestionProfile, summary_topic
from .summarize import (document_sentences, is_table_document, summarize_sentences, summarize_table, target_size,
                        topic_headings, good_heading, short_overview)
from .text_utils import STOPWORDS, content_terms, looks_like_injection, split_sentences, tokenize, synonym_stems
from .verify import verify_answer
from .shortcuts import guide_summary, render_guide

NOT_FOUND_TITLE = "**Not found in the documents:**"
# Words that only express the *kind* of answer wanted ("how long does it take"); the answer-type check covers them.
_FILLER_TERMS = {"long", "take", "takes", "taking", "much", "many", "often", "far", "large", "big", "old", "high", "tall",
                 "fast", "need", "needed", "happen", "happens", "happened", "used", "use", "get", "got", "make", "made"}
_PRONOUN = re.compile(r"\b(it|its|they|them|their|this|that|these|those|he|she|his|her)\b", re.I)
_UNIT_LABEL = {"page": "Page", "slide": "Slide", "sheet": "Sheet", "image": "Image"}
_GENERIC_NAME_WORDS = {"report", "document", "file", "pdf", "docx", "pptx", "xlsx", "xls", "csv", "txt", "final", "draft",
                       "copy", "new", "version", "v1", "v2", "the"}


class AnswerModes:
    # ------------------------------------------------------------------ shared helpers
    def _doc_meta(self, doc_id: str) -> dict:
        row = self.db.one("SELECT filename,file_type,page_unit,ocr_confidence,ocr_page_list FROM documents WHERE id=?", (doc_id,)) or {}
        try:
            import json
            row["ocr_pages"] = json.loads(row.get("ocr_page_list") or "[]")
        except ValueError:
            row["ocr_pages"] = []
        return row

    def _page_label(self, meta: dict, c: dict) -> str | None:
        unit = meta.get("page_unit") or "page"
        ps, pe = c.get("page_start"), c.get("page_end")
        if unit == "sheet":
            m = re.match(r"Sheet:\s*(.+)", c.get("section") or "")
            if m:
                return f"Sheet “{m.group(1).strip()}”"
            return f"Sheet {ps}" if ps else None
        if ps is None:
            return None
        if unit == "image":
            return "Image" if ps == 1 and (pe in (None, 1)) else f"Frame {ps}"
        word = _UNIT_LABEL.get(unit, "Page")
        return f"{word}s {ps}–{pe}" if pe and pe != ps else f"{word} {ps}"

    def _decorate_citation(self, cit: dict, chunk: dict) -> None:
        """Add the human-facing location of a citation: 'Slide 4', 'Sheet “Q3”', OCR status."""
        meta = self._doc_meta(chunk["document_id"])
        cit["page_label"] = self._page_label(meta, chunk)
        cit["file_type"] = meta.get("file_type")
        pages = set(range(chunk["page_start"], (chunk["page_end"] or chunk["page_start"]) + 1)) if chunk.get("page_start") else set()
        cit["ocr"] = bool(pages & set(meta.get("ocr_pages") or []))
        cit["ocr_confidence"] = meta.get("ocr_confidence") if cit["ocr"] else None

    def _evidence_from_chunks(self, chunks: list[dict], source: str, reason: str) -> list[EvidenceChunk]:
        return [EvidenceChunk(c, 1.0, source, reason) for c in chunks]

    @staticmethod
    def _merge_evidence(*lists: list[EvidenceChunk]) -> list[EvidenceChunk]:
        seen, out = set(), []
        for lst in lists:
            for ev in lst:
                if ev.id not in seen:
                    seen.add(ev.id)
                    out.append(ev)
        return out

    def _shim(self, evidence: list[EvidenceChunk]):
        class _R:  # minimal stand-in for RouteResult as _citations() expects
            pass
        r = _R()
        r.evidence = evidence
        return r

    @staticmethod
    def _clean_passage(text: str) -> str:
        return " ".join(s for s in split_sentences(text) if not looks_like_injection(s))

    def _mark(self, chunk_ids: list[str], cite_index: dict) -> str:
        return "".join(f"[[{cite_index[c]}]]" for c in chunk_ids if c in cite_index)

    def _llm_synthesize(self, query: str, profile: QuestionProfile, passages: list[str],
                        passage_chunks: list[list[str]], cite_index: dict, details: dict) -> str | None:
        """Local-LLM rewrite of already-selected evidence, accepted only if it passes the grounding check."""
        if not passages or not local_llm_available(self.settings):
            return None
        clean = [self._clean_passage(p) for p in passages]
        try:
            gen = local_synthesize(query, clean, self.settings, qtype=profile.type)
        except GenerationError as exc:
            details["local_llm_fallback_reason"] = str(exc)
            return None
        ver = verify_answer(gen["text"], clean, self.settings.min_grounding)
        details["verification"] = ver.public()
        bad_share = len(ver.removed) / ver.checked if ver.checked else 1.0
        if not ver.text.strip() or ver.grounding < self.settings.min_grounding or bad_share > 0.5:
            details["local_llm_fallback_reason"] = "the generated answer failed the grounding check, so the verbatim answer is shown"
            return None

        def repl(m: re.Match) -> str:
            ids = passage_chunks[int(m.group(1)) - 1]
            for cid in ids:
                if cid in cite_index:
                    return f"[[{cite_index[cid]}]]"
            return ""
        text = re.sub(r"\[\[(\d+)\]\]", repl, ver.text)
        details.update({"answer_type": "local_llm_synthesis", "generation_ms": gen["latency_ms"],
                        "local_tokens_estimate": gen["input_tokens"] + gen["output_tokens"]})
        details["cost_units"] = details.get("cost_units", 0) + 20
        details["route"] = details.get("route", "") + "+local_llm"
        return text

    def _base_details(self, profile: QuestionProfile, decomp, route: str) -> dict:
        return {"mode": "documents", "route": route, "question_type": profile.type, "question_profile": profile.public(),
                "decomposition": decomp.public() if decomp else {"kind": "none"}, "steps": [], "retrieval_ms": 0.0,
                "generation_ms": 0.0, "external_api_calls": 0, "estimated_cost_usd": 0.0, "cost_units": 0.0,
                "embedding_model": self.model_id, "rounds": 0, "hop_count": 0, "answer_type": "extractive",
                "verification": {"method": "verbatim sentences from the documents", "grounding": 1.0}}

    def _respond(self, answer: str, citations: list, segments: list, details: dict, missing: list[str],
                 abstained: bool = False, context_text: str = "", suggestions: list | None = None) -> dict:
        details["missing_information"] = missing
        return {"answer": answer, "abstained": abstained, "citations": citations, "segments": segments,
                "details": details, "suggestions": suggestions if suggestions is not None else (["broaden"] if abstained else []),
                "context_text": context_text, "missing_information": missing, "question_type": details.get("question_type")}

    def _missing_block(self, missing: list[str]) -> str:
        return "" if not missing else "\n\n" + NOT_FOUND_TITLE + "\n" + "\n".join(f"- {m}" for m in missing)

    def _in_scope_documents(self, docs: set[str] | None) -> list[dict]:
        rows = self.db.query("SELECT id,filename FROM documents WHERE status IN ('indexed','partial') ORDER BY created_at DESC")
        return [r for r in rows if not docs or r["id"] in docs]

    def _docs_named_in(self, text: str, scope: list[dict]) -> set[str]:
        """Documents the text refers to by name: at least 60% of the distinctive words of the filename occur in
        it ('lab directory' -> northbridge_lab_directory.txt). Only the best-matching documents are returned."""
        toks = set(tokenize(text))
        scored: list[tuple[int, float, str]] = []
        for r in scope:
            words = [w for w in tokenize(re.sub(r"[_\-.]+", " ", r["filename"].rsplit(".", 1)[0]))
                     if w not in _GENERIC_NAME_WORDS and w not in STOPWORDS]
            if not words:
                continue
            hit = sum(1 for w in words if w in toks)
            if hit and hit / len(words) >= 0.6:
                scored.append((hit, hit / len(words), r["id"]))
        if not scored:
            return set()
        best = max((h, f) for h, f, _ in scored)
        return {i for h, f, i in scored if (h, f) == best}

    # ------------------------------------------------------------------ summarisation
    def _summarize_answer(self, query: str, docs: set[str] | None, profile: QuestionProfile, decomp,
                          allow_llm: bool) -> dict:
        t0 = time.perf_counter()
        details = self._base_details(profile, decomp, "summary")
        scope = self._in_scope_documents(docs)
        if not scope:
            details["route"] = "abstain"
            return self._respond("There are no indexed documents to summarise yet. Upload a document first.", [], [], details,
                                 ["No indexed documents."], abstained=True, suggestions=[])
        topic = summary_topic(query)
        allowed_groups: set | None = None
        note = ""
        retrieval_evidence: list[EvidenceChunk] = []
        brief = False
        ids = [r["id"] for r in scope]
        named = self._docs_named_in(query, scope) if not docs else set()
        if named:
            ids = [i for i in ids if i in named]
            name_words = {w for r in scope if r["id"] in named
                          for w in tokenize(re.sub(r"[_\-.]+", " ", r["filename"].rsplit(".", 1)[0]))}
            topic = " ".join(t for t in topic.split() if t not in name_words)
        if topic:
            topic_terms = set(content_terms(topic))
            hits = [h for h in self.retriever.hybrid(topic, 8, set(ids))
                    if topic_terms & (set(content_terms(h.chunk["text"])) | set(content_terms(h.chunk.get("section") or "")))]
            retrieval_evidence = hits
            top = hits[:3]
            if not top:
                details["route"] = "abstain"
                return self._respond(f"I couldn't find anything about “{topic}” to summarise.", [], [], details,
                                     [f"Nothing about “{topic}”."], abstained=True)
            allowed_groups = {h.chunk["group_id"] for h in top}
            ids = list(dict.fromkeys(h.chunk["document_id"] for h in top))
        elif not named and len(ids) > 2 and not docs:
            # Ambiguous: give each document a short overview instead of an arbitrary full summary.
            brief = True
            if len(ids) > 8:
                note = f"There are {len(ids)} documents; the 8 most recent are shown. "
                ids = ids[:8]
            note += "Select one document in the scope selector (or name it) for a full summary."
        names = {r["id"]: r["filename"] for r in scope}
        per_doc = 2 if brief else max(3, self.settings.summary_max_sentences // max(1, len(ids)))
        sections: list[dict] = []
        segments: list[dict] = []
        notes: list[str] = []
        evidence: list[EvidenceChunk] = list(retrieval_evidence)
        topics: dict[str, list[dict]] = {}
        for di, d in enumerate(ids):
            guide = guide_summary(self, d, brief) if not topic else None
            if guide:
                evidence.extend(self._evidence_from_chunks(guide["rows"], "summary", "Guide headings and example"))
                items = [dict(s, document_id=d, passage=di, label=None) for s in guide["sources"]]
                segments.extend(items)
                sections.append({"doc": d, "name": names[d], "items": items, "guide": guide})
                continue
            sents = document_sentences(self, d)
            if not sents:
                continue
            if is_table_document(sents):
                picked, tnotes = summarize_table(sents, per_group=1 if brief else 3)
                notes += [f"{names[d]} — {n}" for n in tnotes]
            else:
                picked = summarize_sentences(self, sents, min(per_doc, target_size(len(sents), self.settings.summary_max_sentences)),
                                             allowed_groups)
                if not picked and not topic:
                    picked = short_overview(sents, min(per_doc, 4))
            if not brief and not allowed_groups and not is_table_document(sents):
                heads = topic_headings(sents)
                if len(heads) >= 3:
                    topics[d] = heads
                    for h in heads:
                        evidence.append(EvidenceChunk(h["chunk"], 1.0, "summary", "section heading"))
                        segments.append({"text": h["label"], "chunk_ids": [h["chunk"]["id"]], "passage": di,
                                         "document_id": d, "label": None, "topic": True})
            for s in picked:
                evidence.append(EvidenceChunk(s["chunk"], 1.0, "summary", "representative sentence for the summary"))
                segments.append({"text": s["text"], "chunk_ids": [s["chunk"]["id"]], "passage": di,
                                 "document_id": d, "label": s["label"]})
            if picked:
                sections.append({"doc": d, "name": names[d],
                                 "items": [x for x in segments if x["document_id"] == d and not x.get("topic")]})
        if not segments:
            details["route"] = "abstain"
            return self._respond("I couldn't extract enough text to summarise.", [], [], details, ["No summarisable text."], abstained=True)
        evidence = self._merge_evidence(evidence)
        citations, cite_index = self._citations(segments, self._shim(evidence))
        multi = len(sections) > 1
        out: list[str] = []
        for sec in sections:
            if multi:
                out.append(f"**{self._escape_md(sec['name'])}**")
            if sec.get("guide"):
                out.append(render_guide(self, sec["guide"], cite_index))
                out.append("")
                continue
            if sec["doc"] in topics:
                chips = ", ".join(f"{self._escape_md(h['label'])} {self._mark([h['chunk']['id']], cite_index)}".strip()
                                  for h in topics[sec["doc"]])
                out.append(f"**Topics covered:** {chips}")
            last = object()
            for it in sec["items"]:
                label = it["label"]
                if (label and label != last and good_heading(label) and not label.startswith(("Sheet:", "Passage starting"))
                        and len({x['label'] for x in sec['items']}) > 1):
                    out.append(f"_{self._escape_md(label)}_")
                last = label
                out.append(f"- {self._escape_md(it['text'])} {self._mark(it['chunk_ids'], cite_index)}")
            out.append("")
        answer = "\n".join(out).strip()
        if notes:
            answer += "\n\n_" + "; ".join(notes) + "_"
        if note:
            answer += f"\n\n_{note}_"
        has_guide = any(sec.get("guide") for sec in sections)
        if allow_llm and not has_guide:
            passages, pchunks = [], []
            for sec in sections:
                passages.append(f"{sec['name']}: " + " ".join(i["text"] for i in sec["items"]))
                pchunks.append([c for i in sec["items"] for c in i["chunk_ids"]])
            llm = self._llm_synthesize(query, profile, passages, pchunks, cite_index, details)
            if llm:
                answer = llm + (f"\n\n_{note}_" if note else "")
        details.update({"documents_summarised": len(sections), "sentences_selected": len(segments), "topic": topic or None,
                        "retrieval_ms": round((time.perf_counter() - t0) * 1000, 1), "chunks_retrieved": len(evidence),
                        "summary_method": "centrality (IDF-weighted) + MMR, balanced across sections"})
        if has_guide:
            details["summary_method"] = "Guide headings, introductory text and example exercises"
            details["verification"] = {"method": "Summary based on cited sections and source text", "grounding": None}
        return self._respond(answer, citations, segments, details, [], context_text="\n".join(s["text"] for s in segments))

    # ------------------------------------------------------------------ comparison
    def _compare_answer(self, query: str, docs: set[str] | None, profile: QuestionProfile, decomp,
                        broaden: bool, allow_llm: bool) -> dict | None:
        t0 = time.perf_counter()
        details = self._base_details(profile, decomp, "comparison")
        scope = self._in_scope_documents(docs)
        sides: list[dict] = []
        if decomp.kind == "comparison":
            mapped = {lab: self._docs_named_in(lab, scope) for lab in profile.sides}
            distinct = all(mapped.values()) and len(set().union(*mapped.values())) == sum(len(v) for v in mapped.values())
            for lab, sq in zip(profile.sides, decomp.subqueries):
                sides.append({"label": lab, "query": sq, "docs": mapped[lab] if distinct else docs, "by_doc": distinct,
                              # no aspect named ("compare A and B") and A, B are whole documents -> overview of each
                              "overview": distinct and sq.strip().lower() == lab.strip().lower()})
        elif profile.compare_docs:
            if docs and len(docs) >= 2:
                ids = [r["id"] for r in scope if r["id"] in docs][:5]
            elif len(scope) == 2:
                ids = [r["id"] for r in scope]
            else:
                ids = []                                   # not specified: ask rather than guess
            if len(ids) < 2:
                details["route"] = "abstain"
                if len(scope) < 2:
                    msg = ("A comparison needs at least two documents. Upload another document, or name two documents "
                           "in your question.")
                    miss = ["Fewer than two documents are available to compare."]
                else:
                    listing = "\n".join(f"- {self._escape_md(r['filename'])}" for r in scope[:10])
                    msg = (f"You have {len(scope)} documents, so I need to know which to compare. Select two or more in the "
                           f"scope selector, or name them in your question.\n\n{listing}")
                    miss = ["Which documents to compare was not specified."]
                return self._respond(msg, [], [], details, miss, abstained=True, suggestions=[])
            names = {r["id"]: r["filename"] for r in scope}
            topic = " ".join(w for w in re.findall(r"[A-Za-z0-9][\w\-]*", query)
                             if w.lower() not in STOPWORDS and w.lower() not in {
                                 "compare", "comparison", "difference", "differences", "differ", "between", "documents", "document",
                                 "files", "file", "reports", "report", "both", "these", "two", "similarities", "contrast", "what",
                                 "how", "does", "do", "versus", "vs"})
            for d in ids[:5]:
                sides.append({"label": names[d], "query": topic, "docs": {d}, "by_doc": True, "overview": not topic})
        else:
            return None

        k = max(4, self.settings.per_doc_k + 1) * (2 if broaden else 1)
        results, all_ev, missing = [], [], []
        for sd in sides:
            if sd.get("overview"):
                sents = document_sentences(self, next(iter(sd["docs"])))
                picked = [] if not sents else (summarize_table(sents)[0] if is_table_document(sents)
                                               else summarize_sentences(self, sents, 3))
                ev = [EvidenceChunk(p["chunk"], 1.0, "summary", "overview sentence") for p in picked]
                segs = [{"text": p["text"], "chunk_ids": [p["chunk"]["id"]], "passage": 0} for p in picked]
                found, why = bool(segs), ("" if segs else "no readable text")
            else:
                ev = self.retriever.hybrid(sd["query"], k, sd["docs"])
                asm, _ = self.router._evaluate(sd["query"], ev, [])
                # no aspect named: pick the sentences that *define/describe* the item, not any mention of it
                pick_q = f"What is {sd['label']}?" if sd["query"].strip().lower() == sd["label"].strip().lower() else sd["query"]
                prof = query_profile(pick_q, self.idf)
                sel = select_sentences(prof, asm, self.entities_of, max_sentences=3)
                segs = [{"text": s.text, "chunk_ids": s.chunk_ids, "passage": s.passage_index} for s in sel["sentences"]]
                label_tokens = [t for t in tokenize(sd["label"]) if t not in STOPWORDS] if not sd["by_doc"] else []
                low = " " + " ".join(tokenize(asm.text)) + " " if asm else " "
                present = all(t in low for t in label_tokens)
                found = bool(segs) and present and sel["coverage"] >= 0.5
                why = ("" if found else (f"“{sd['label']}” does not appear in the retrieved text" if not present
                                         else f"no passage covers “{sd['query']}”"))
            if not found:
                missing.append(f"{sd['label']}: {why or 'no evidence found'}.")
            all_ev += ev
            results.append({**sd, "segments": segs if found else [], "found": found})
        evidence = self._merge_evidence(all_ev)
        details["steps"] = [{"stage": "per-side retrieval", "reason": f"{r['label']}: {'evidence found' if r['found'] else 'nothing found'}",
                             "chunks": len(r["segments"]), "latency_ms": 0.0} for r in results]
        found_sides = [r for r in results if r["found"]]
        if not found_sides:
            details["route"] = "abstain"
            details["missing_information"] = missing
            return self._respond("I couldn't find evidence about any of the items to compare in your documents.", [], [], details,
                                 missing, abstained=True)
        flat = [sg for r in found_sides for sg in r["segments"]]
        citations, cite_index = self._citations(flat, self._shim(evidence))
        role: dict[str, list[str]] = {}
        for r in found_sides:
            for sg in r["segments"]:
                for cid in sg["chunk_ids"]:
                    role.setdefault(cid, [])
                    if r["label"] not in role[cid]:
                        role[cid].append(r["label"])
        for c in citations:
            c["role"] = ", ".join(role.get(c["chunk_id"], []))

        labels = " vs ".join(self._escape_md(r["label"]) for r in results)
        parsed = [(r, [parse_row(sg["text"]) for sg in r["segments"]]) for r in found_sides]
        row_dicts = [(r, next((p for p in ps if p), None)) for r, ps in parsed]
        body: list[str] = []
        if len(found_sides) >= 2 and all(rd for _, rd in row_dicts):
            keys = [k_ for k_ in dict.fromkeys(k_ for _, rd in row_dicts for k_ in rd[1]) if sum(k_ in rd[1] for _, rd in row_dicts) >= 2]
            if len(keys) >= 2:
                body.append("| | " + " | ".join(self._escape_md(r["label"]) for r, _ in row_dicts) + " |")
                body.append("|---|" + "---|" * len(row_dicts))
                for key in keys:
                    cells = []
                    for r, rd in row_dicts:
                        cid = next(sg["chunk_ids"] for sg in r["segments"] if parse_row(sg["text"]) == rd)
                        cells.append(f"{rd[1].get(key, 'not stated')} {self._mark(cid, cite_index) if key in rd[1] else ''}".strip())
                    body.append(f"| {key} | " + " | ".join(cells) + " |")
        if not body:
            for r in found_sides:
                body.append(f"**{self._escape_md(r['label'])}**")
                body += [f"- {self._escape_md(sg['text'])} {self._mark(sg['chunk_ids'], cite_index)}" for sg in r["segments"]]
                body.append("")
        calc_line = ""
        if profile.computation in ("difference", "percent_change", "ratio", "sum") and len(found_sides) >= 2:
            pool = [{"text": sg["text"], "chunk_ids": sg["chunk_ids"]} for r in found_sides for sg in r["segments"]]
            calc = calculate(profile.computation, query, pool, [r["label"] for r in results])
            details["calculation"] = {"operation": profile.computation, "ok": calc.ok, "expression": calc.expression, "reason": calc.reason}
            if calc.ok:
                marks = "".join(self._mark(o.chunk_ids, cite_index) for o in calc.operands)
                calc_line = f"\n\n**Calculated {profile.computation.replace('_', ' ')}** (from the figures above): {calc.expression} {marks}"
        answer = f"**Comparison: {labels}**" + (f" — {self._escape_md(profile.aspect)}" if profile.aspect else "") + "\n\n" + "\n".join(body).strip() + calc_line
        passages = [f"{r['label']}: " + " ".join(sg["text"] for sg in r["segments"]) for r in found_sides]
        if allow_llm:
            llm = self._llm_synthesize(query, profile, passages, [[c for sg in r["segments"] for c in sg["chunk_ids"]] for r in found_sides],
                                       cite_index, details)
            if llm:
                answer = f"**Comparison: {labels}**\n\n{llm}" + calc_line
        answer += self._missing_block(missing)
        details.update({"retrieval_ms": round((time.perf_counter() - t0) * 1000, 1), "chunks_retrieved": len(evidence),
                        "sides": [{"label": r["label"], "found": r["found"], "by_document": r.get("by_doc", False)} for r in results]})
        return self._respond(answer, citations, flat, details, missing, context_text="\n".join(p for p in passages))

    # ------------------------------------------------------------------ multi-part questions
    def resolve_sub_question(self, sub: str, profile: QuestionProfile, index: int, previous=None) -> str:
        """Carry the source subject forward. A named object may replace a relative
        clause only when it is unambiguous in the preceding answer's citations."""
        if index == 0 or not _PRONOUN.search(sub):
            return sub
        first = profile.sub_questions[0]
        if previous:
            rel = re.search(r"\bthe (\w+) (?:it|they|he|she) (\w+)\b", sub, re.I)
            if rel:
                from .graph import extract_entities
                from .text_utils import stem
                noun, verb = rel.groups()
                action = {stem(verb)} | synonym_stems(stem(verb))
                matches = set()
                for c in previous:
                    for sent in split_sentences(c["text"]):
                        if looks_like_injection(sent) or not (set(content_terms(sent)) & action):
                            continue
                        for _, name in extract_entities(sent):
                            if name.lower().endswith(" " + noun.lower()):
                                matches.add(name)
                if len(matches) == 1:
                    return sub[:rel.start()] + next(iter(matches)) + sub[rel.end():]
        # "Where is X and who is its director?" Keep X, not unrelated query verbs.
        noun = re.match(r"^(?:where|when|what|who) (?:is|was|are|were) (.+?)\??$", first, re.I)
        if noun:
            return f"{sub.rstrip('?')} ({noun.group(1)})?"
        # A later part with its own explicit subject can be searched directly.
        if re.search(r"\b(?:its|their)\s+[\w-]+\s+[\w-]+", sub, re.I) and len(content_terms(sub)) >= 4:
            return sub
        context = " ".join(w for w in tokenize(first) if w not in STOPWORDS and w not in _FILLER_TERMS)
        return f"{sub.rstrip('?')} ({context})?" if context else sub

    def _multipart_answer(self, query: str, docs: set[str] | None, profile: QuestionProfile, decomp,
                          broaden: bool, allow_llm: bool) -> dict:
        """Validate each part independently, even when a single passage appears to
        cover the joint query. Use one citation numbering scheme across parts."""
        from .engine import ABSTAIN_MESSAGE
        from .evidence import extractive_answer, raw_duplicate_rate
        from .numeric import explicit_change
        from .question_types import classify_question
        from .decompose import decompose

        t0 = time.perf_counter()
        details = self._base_details(profile, decomp, "multipart")
        parts, evidence, previous = [], [], []
        context = []
        for i, sub in enumerate(profile.sub_questions[:6]):
            rq = self.resolve_sub_question(sub, profile, i, previous)
            sp = classify_question(rq)
            rr = self.router.route(rq, docs, broaden=broaden, profile=sp, decomp=decompose(rq, sp))
            segs = [] if rr.abstained else extractive_answer(rq, rr.assembly, self.idf, self.entities_of)["segments"]
            details["cost_units"] += rr.cost_units
            details["rounds"] += sum(st.stage not in ("direct", "stop") for st in rr.steps)
            details["hop_count"] += max([0] + [h["hop"] for h in rr.hops + rr.chain_log])
            details["steps"].append({"stage": f"sub-question: {sub}", "reason": f"route {rr.route}",
                                     "chunks": len(rr.evidence), "latency_ms": rr.retrieval_ms,
                                     "sufficient": bool(segs), "resolved_query": rq,
                                     "ranked_chunk_ids": rr.steps[0].extra.get("ranked_chunk_ids", [])})
            parts.append({"q": sub, "segments": segs, "change": explicit_change(sub, segs)})
            evidence += rr.evidence
            if rr.assembly:
                context.extend(p.text for p in rr.assembly.passages)
            if i == 0:
                ids = {c for sg in segs for c in sg["chunk_ids"]}
                previous = [ev.chunk for ev in rr.evidence if ev.id in ids]
        found = [p for p in parts if p["segments"]]
        missing = [f"No supporting evidence for: {p['q']}" for p in parts if not p["segments"]]
        if len(profile.sub_questions) > len(parts):
            missing.append("I checked the first six questions. Ask the remaining questions separately.")
        evidence = self._merge_evidence(evidence)
        context_text = "\n\n".join(dict.fromkeys(context))
        details.update(retrieval_ms=round((time.perf_counter()-t0)*1000, 1), chunks_retrieved=len(evidence),
                       context_chars=len(context_text), duplicate_rate_raw=raw_duplicate_rate([e.chunk for e in evidence]),
                       sub_questions=[{"question": p["q"], "answered": bool(p["segments"])} for p in parts])
        details["chunks_added_by_expansion"] = sum(ev.source in ("neighbor", "group") for ev in evidence)
        if not found or (missing and not self.settings.partial_answers):
            details["route"] = "abstain"
            return self._respond(ABSTAIN_MESSAGE, [], [], details, missing, True, context_text)
        flat = [sg for p in found for sg in p["segments"]]
        citations, cite_index = self._citations(flat, self._shim(evidence))
        blocks = []
        for part in found:
            segs = part["segments"]
            block = f"**{self._escape_md(part['q'])}**\n{self._render_extractive(segs, cite_index)}"
            if part["change"]:
                marks = self._mark(dict.fromkeys(c for sg in segs for c in sg["chunk_ids"]), cite_index)
                block += f"\n\n**Calculated change** {part['change']} {marks}"
            blocks.append(block)
        answer = "\n\n".join(blocks) + self._missing_block(missing)
        return self._respond(answer, citations, flat, details, missing, context_text=context_text)

    # ------------------------------------------------------------------ numerical extras
    def _numeric_extras(self, query: str, profile: QuestionProfile, asm, segments: list[dict]) -> dict:
        figures = []
        for sg in segments:
            for q in extract_quantities(sg["text"]):
                if q.is_year and profile.computation is None:
                    continue
                figures.append({"value": q.value, "unit": q.unit, "text": q.raw, "sentence": sg["text"][:200]})
        calc = None
        if profile.computation:
            pool = [{"text": s.text, "chunk_ids": s.chunk_ids} for s in passage_sentences(asm) if not s.flagged]
            calc = calculate(profile.computation, query, pool, profile.sides)
        return {"figures": figures[:12], "calc": calc}
