# Cost-Aware, Evidence-Guided Adaptive Query Routing with Multi-Hop Retrieval for Graph-Enhanced RAG

*Project report template. Replace bracketed text. Numbers marked "measured" come from `backend/eval/results/latest.json`; rerun the evaluation on your machine with the real embedding model before submitting, and paste your own numbers.*

**Student(s):** [names, roll numbers] **Guide:** [name] **Department / College:** [ ] **Date:** [ ]

## Abstract

[150–250 words. Problem: RAG pipelines often run the same, expensive retrieval for every question, lose context that is split across chunks, and answer even when evidence is missing. Approach: a router that starts with the cheapest strategy, measures evidence sufficiency with transparent checks, and escalates to hybrid search, context expansion or grounded graph multi-hop only when a specific check fails; answers are extractive with per-sentence citations, and the system abstains when evidence is insufficient. Result: summarise your measured accuracy, abstention accuracy and cost reduction against the always-on graph baseline.]

## 1. Introduction

1.1 Motivation. [Cost of always-on heavy retrieval and of sending every question to a paid LLM; hallucination when evidence is missing; context split across chunks.]
1.2 Problem statement. [One paragraph.]
1.3 Objectives.
1. Retrieve answers from uploaded documents with verifiable, per-sentence citations.
2. Prevent missing context across chunk boundaries (neighbours, sections, page breaks).
3. Choose the cheapest sufficient retrieval strategy per question and explain the choice.
4. Support multi-hop questions with evidence for every hop.
5. Abstain honestly when evidence is insufficient.
6. Measure all of the above against baselines, including negative results.

1.4 Scope and assumptions. [Specify the file formats, OCR use, languages and corpus size tested.]

## 2. Literature review

[Cover: dense retrieval and sentence embeddings (Sentence-BERT); BM25; hybrid search and reciprocal rank fusion (Cormack et al., 2009); RAG (Lewis et al., 2020); adaptive retrieval and query routing (e.g. Adaptive-RAG, Self-RAG); graph-based RAG (e.g. GraphRAG); multi-hop QA (HotpotQA); answer abstention and attribution. For each: what it does, its limitation, how this project relates.]

## 3. System design

3.1 Architecture: include the diagrams from `docs/ARCHITECTURE.md` (render the Mermaid blocks at mermaid.live and export as images).
3.2 Chunking and logical grouping: summarise `docs/ALGORITHMS.md` §2–3 with one worked example from your corpus.
3.3 Retrieval strategies: table from `docs/ALGORITHMS.md` §6.
3.4 Evidence sufficiency: formula and checks (§7). Explain why similarity alone is not treated as proof.
3.5 Graph multi-hop: §8, with a traced example (copy the "Research details" hops from the UI).
3.6 Adaptive router: §9, including the cost-unit table and the escalation rules.
3.7 Security and reliability: §10.

## 4. Implementation

4.1 Technology stack: Python, FastAPI, Pydantic, ChromaDB, Sentence Transformers (all-MiniLM-L6-v2), inverted BM25 index, NetworkX, SQLite; React + Vite.
4.2 Module structure: table from `docs/ARCHITECTURE.md`.
4.3 User interface: screenshots of the chat with an open citation, the research details, the document library and the research results page.
4.4 Testing: Describe the 208 automated tests, production build and browser check in `docs/VALIDATION.md`.

## 5. Experimental setup

5.1 Corpus: [describe yours. The included synthetic corpus has a 3-page PDF report (with a paragraph deliberately split across pages), a staff directory without headings, a Markdown policy with identifiers, and a note containing a prompt-injection sentence.]
5.2 Dataset: [N] questions in categories simple, neighbour, multi-chunk, multi-document, multi-hop, keyword, no-evidence, injection. Labels are short evidence phrases (format in README).
5.3 Baselines: B1 vector without overlap; B2 vector with overlap; B3 hybrid; B4 hybrid + context expansion; B5 always-on graph; B6 adaptive (proposed).
5.4 Metrics: accuracy (all expected strings in cited answers or verified calculations, or correct abstention); abstention accuracy; Recall@5 and MRR over evidence phrases; evidence completeness; citation precision and coverage; unsupported-claim rate; raw duplicate-context rate; chunks retrieved; rounds; retrieval latency; cost units; external API calls; estimated API cost avoided.
5.5 Environment: [CPU, RAM, OS, Python version, embedding model].

## 6. Results

6.1 Main table: paste from `RESULTS.md`.
6.2 Accuracy by category: paste from `RESULTS.md`.
6.3 Cost: adaptive vs B5 (cost units, latency) and estimated API cost avoided.
6.4 Threshold sensitivity: table and one sentence on the accuracy/abstention trade-off.
6.5 Compare the original and updated code on identical inputs. Use `docs/VALIDATION.md` for scoring changes, extra checks and caveats.

## 7. Discussion

[Report accuracy by category and include a representative error from the original version. Discuss the difference between measured latency and the estimated cost units. Explain why this synthetic evaluation is insufficient to establish performance on new documents.]

## 8. Limitations

* Sufficiency relies on lexical coverage with IDF weighting, a small synonym table and simple answer-type checks; paraphrases and two-part questions can be judged incorrectly.
* Entity extraction is rule-based (capitalised phrases); lower-case concepts are not graph nodes.
* Extractive answers can be verbose. Calculations depend on unambiguous operands and units.
* The evaluation set is small and synthetic; the threshold sweep reuses the same questions.
* OCR can misread low-quality scans and table layouts.

## 9. Future work

Consider additional public benchmarks, unseen domain-specific documents, layout-aware OCR and stronger verification.

## 10. Conclusion

[One paragraph restating objectives and measured outcomes.]

## References

[Use your department's citation style.]

## Appendix

A. Installation and run commands (README). B. API endpoints. C. Sample per-question results (`per_question.csv`). D. Test output.
