# Algorithms

The router uses explicit rules. Semantic search relies on an embedding model. The app records retrieval decisions in Research details.

## 1. Text extraction (`app/ingestion.py`)

PDF pages are extracted with `pypdf` and joined into one continuous string with a **single** newline between pages, not a blank line. A paragraph that continues onto the next page therefore stays one paragraph. A page map `(page, start, end)` records where every page begins, so any character offset can be converted back to a page number. TXT/MD files are decoded (UTF-8, UTF-16, CP-1252, Latin-1 in that order). Form-feed characters are treated as page breaks.

## 2. Structure-aware chunking (`app/chunking.py`)

1. **Headings.** A line is a heading if it is a Markdown heading (`## …`), a numbered heading (`3. Methodology`), ALL CAPS, or a short title-case line, *and* it starts a new block (the previous line ended a sentence, was blank, or was itself a heading). A heading with no body text is merged into the following section (e.g. a document title directly above "1. Introduction").
2. **Units.** Each section body is split into sentences with exact character offsets. Abbreviations such as "e.g." and "Dr." do not end sentences. A sentence longer than the chunk size is split on whitespace.
3. **Packing.** Sentences are added to a chunk until the next one would exceed `RAG_CHUNK_SIZE` characters. Chunks never cross a heading, but may cross page boundaries; `page_start`/`page_end` record the range.
4. **Overlap.** The next chunk starts with the trailing *whole* sentences of the previous chunk whose total length fits in `RAG_CHUNK_OVERLAP`. Sentence-aligned overlap never cuts a sentence in half. If the last sentence is longer than the overlap budget, there is no overlap for that boundary.
5. **Exactness.** Every chunk's text equals `full_text[char_start:char_end]`. This is what makes exact de-duplication and per-sentence citation possible.

Each chunk stores: id (`<doc_id>:<position>`), document id, filename, text, position, page range, section, character offsets, group id, previous/next chunk ids, embedding model id and indexing status. Document ids are the first 16 hex characters of the file's SHA-256, so the same file always gets the same id and duplicate uploads are detected.

## 3. Logical grouping (`app/chunking.py`, `app/graph.py`)

Groups are metadata *over* chunks; chunks remain individually searchable and citable.

* **Documents with headings:** one group per section. A section with more than `RAG_MAX_CHUNKS_PER_GROUP` chunks is split into parts, preferring paragraph boundaries.
* **Documents without headings:** consecutive chunks are grouped only while the first *new* sentence of the next chunk belongs to the same paragraph as the last sentence of the previous chunk. Unrelated paragraphs are therefore not grouped just because they are adjacent.
* **Entity association:** after indexing, two groups are marked as related (`related_group_ids`) when they share at least two distinctive entities (entities appearing in at most five groups).

## 4. Integrity validation (`app/integrity.py`)

Checks: unique ids, contiguous positions starting at 0, duplicate positions, valid group references, prev/next links pointing at the right positions, non-empty text, text matching the stored offsets, and a vector existing for every chunk marked indexed. It reports counts of indexed, failed, pending and stale chunks. It does **not** claim nothing is missing: text lost before extraction (for example scanned pages without OCR) cannot be detected.

## 5. Indexing, reuse and failure handling (`app/engine.py`)

* Re-indexing a document compares new chunks with stored chunks by id and text. Identical chunks embedded with the current model keep their vectors; only new or changed chunks are embedded.
* Chunks embedded with a different model are marked **stale** at startup (never deleted). "Retry" re-embeds only failed, pending or stale chunks.
* Embedding runs in batches of 64. If a batch fails, each chunk is retried individually; chunks that still fail are marked `failed`, logged in `index_failures`, and the document status becomes `partial`.
* Vectors live in a Chroma collection named after the embedding model, so vectors from different models are never compared.
* `migrate_legacy_collection` imports an older Chroma collection: it orders chunks by stored position metadata, rebuilds neighbour links and continuation groups, copies vectors only if the model matches, and never modifies the old collection.

## 6. Retrieval strategies (`app/retrieval.py`)

| Strategy | How it works |
|---|---|
| Vector | Query embedded with the same model; cosine similarity in Chroma. |
| BM25 | Inverted postings over the heading and text. Search uses positive BM25 IDF to keep common terms useful even in one-chunk corpora. Identifiers such as `AF-2291` are indexed whole and in parts. |
| Hybrid | Reciprocal rank fusion: `score = Σ 1 / (60 + rank)` over the vector and BM25 lists. Only ranks are combined, so the incompatible score scales are never added. |
| Context expansion | For the top 3 chunks, add a neighbour only when there is a reason: the chunk starts mid-sentence or with an unresolved reference ("This method…") → previous chunk; it ends mid-sentence or with ":" → next chunk; a query term is missing here but present in a neighbour within the window; the question asks for a number/date/name/place that this chunk lacks; or the question asks about a whole section whose heading matches → the whole group. Everything respects `RAG_MAX_CONTEXT_CHARS`. |
| Graph multi-hop | See section 8. |

## 7. Evidence sufficiency and extractive answers (`app/evidence.py`)

1. **Assembly.** Retrieved chunks are sorted by document and position; contiguous chunks are merged into passages using the original offsets, which removes overlap exactly. Sentence selection uses the local section context so a heading from another section cannot lend a sentence an unrelated match.
2. **Query profile.** Query terms are stemmed (`requires`, `required` and `require` all become `requir`; a small table maps irregular forms such as `led` → `lead`). Each term is weighted by its normalised IDF in the corpus, so rare, discriminative words matter more than words that appear everywhere. Identifiers get a 1.5× bonus. Answer-type words ("city", "year") get 0.25× because they rarely appear in the evidence itself. A small synonym table (`text_utils.SYNONYMS`) lets "save" be covered by "less"/"reduce".
3. **Selection.** Greedy weighted set cover over evidence sentences: repeatedly pick the sentence that covers the most remaining query weight, preferring sentences that share an entity with, or sit near, sentences already chosen. A sentence linked to the chain may join with a small gain (this lets the final hop, e.g. "…is located in Tromsø", in); an unlinked one must add a lot. Sentences flagged as prompt injection are never selected.
4. **Answer-type completion.** "How much/many" needs a number, "when" a date, "who" a person name not already in the question (organisation and product words like *Array* or *Foundation* don't count), "where" a place name not in the question. If the chosen sentences lack it, the best linked sentence that has it is added.
5. **Reference resolution.** A chosen sentence starting with "This/It/These/…" brings in its preceding sentence. If there is no preceding sentence in the evidence, the reference is unresolved.
6. **Connectivity.** Chosen sentences are grouped into components (same passage within three sentences, or a shared entity). Only the component of the best sentence is kept, plus one more for conjunctive questions ("X, and Y?"). Unlinked sentences are dropped rather than stitched into an answer.
7. **Sufficiency.** `score = 0.5·answer_coverage + 0.2·evidence_term_coverage + 0.15·entity_coverage + 0.15·max_vector_similarity`. Evidence is sufficient only if *all* checks pass: score ≥ threshold, answer coverage ≥ 0.6, answer type found, references resolved, identifiers present, sentences connected.
8. **Answer.** The answer *is* the selected sentences, in document order, each followed by the citation of the chunk that contains it (or every chunk it touches, if it spans a boundary). The same selection is used for sufficiency and the answer, so "sufficient" means "the answer we will show covers the question".

Similarity scores are only one signal (15%). They are not treated as proof of correctness.

## 8. Graph construction and multi-hop retrieval (`app/graph.py`, `app/retrieval.py`)

* **Entities:** capitalised phrases (allowing "of/for/de" inside), acronyms and identifiers. Leading sentence words ("The", "This") and titles ("Dr.") are stripped and names are lower-cased.
* **Edges:** two entities mentioned in the same sentence. Each edge stores the chunk id, the sentence and the words between the entities as its label. No relationship is inferred or generated; every edge points to real text.
* **Traversal:** start from entities named in the question and entities in the top two seed chunks. Hop 0 ensures each question entity has a supporting chunk. Each hop scores unseen edges by query-term overlap of their sentence, adds up to three supporting chunks, and moves the frontier to the newly reached entities. It stops when evidence is sufficient, no new edges exist, `RAG_MAX_HOPS` is reached or the context budget is spent. Every hop is logged with its edge and chunk.

## 9. Cost-aware adaptive router (`app/router.py`)

Relative cost units (documented proxies for compute, not money): direct 1, vector 1, hybrid 2, context expansion +1, graph +3, local LLM +20.

For multipart requests the engine can run the router separately on each part and preserve source numbering across the combined answer. It labels a missing part when partial answers are enabled. Numbered guide lookups use the exact entry boundary and preserve source offsets. If vector lookup fails, the hybrid search can continue with keywords.

1. **Query features:** word count, entities found in the graph, relational cues ("led by", "whose", "the X that…"), identifiers or quoted terms, section-level cues ("summarise", "describe").
2. **Start:** identifiers or relational cues → hybrid; otherwise vector. After vector, if the *single* top chunk alone is sufficient with score ≥ `RAG_DIRECT_THRESHOLD`, stop with the **direct** route.
3. **Escalate** only while evidence is insufficient, within `RAG_MAX_ROUNDS` and `RAG_LATENCY_BUDGET_MS`. The next step depends on *which* check failed:
   * not yet tried hybrid → hybrid (keyword search for uncovered terms);
   * relational question with unconnected question entities or low coverage → graph;
   * unresolved reference, missing answer type, terms spread across chunks, or a section-level question → context expansion;
   * otherwise graph if entities exist, else stop.
4. **Stop** as soon as evidence is sufficient; **abstain** if the budget is spent. Every step records its reason, chunk count, score and latency.
5. **Generation.** The default uses source sentences and verified arithmetic. Optional Ollama rewrites are checked against citations. A general answer requires approval for that question and carries no document citations.

## 10. Security measures

File type, size and PDF magic-byte validation; filenames stripped of paths and unsafe characters; stored files named by document id only; resolved paths checked to stay inside the uploads folder; keys from a local Windows profile or environment configuration (`/api/settings` reports only whether a key is configured); retrieved text treated as data (instruction-like sentences are flagged and excluded, and the local-LLM prompt states that passages are untrusted); CORS limited to the local dev origins; no document text written to logs.


## 11. Formats and OCR (`app/ingestion.py`, `app/ocr.py`)

Each format is turned into one text string plus a page map, so everything downstream (chunking, offsets, citations) is format-independent. Tables become sentences `Row N: Column: value; …` so a row can be cited and keeps its headers. A PDF page is OCR'd only if its text layer has fewer than `RAG_OCR_MIN_PAGE_CHARS` characters or looks garbled (replacement characters, `(cid:n)` codes). OCR pre-processing: scale to at most 2200 px, adaptive threshold (removes JPEG noise, which otherwise makes the recogniser drop word spaces), recognise, then rebuild reading order: boxes are grouped into lines by vertical overlap, a vertical gap larger than 0.9× the median line height starts a paragraph, and a clear vertical gutter near the page centre splits two columns. Running headers/footers (a short line among the first/last two lines of ≥ 60% of pages, digits ignored) are removed from PDFs with ≥ 3 pages and ≥ 8 lines per page.

## 12. Question types (`app/question_types.py`)

Each type scores points from patterns (summary words, comparison words, quantity words, "why/evaluate/risk", "describe/outline", "what is X" with a short term, …); the highest wins with a fixed priority order for ties. Extra signals: comparison sides and aspect ("difference **in budget** between A and B"), the requested calculation, a relative-clause chain (multi-hop) and the sub-questions of a multi-part question. The profile is returned in the response so the choice can be audited.

## 13. Decomposition and chain hops (`app/decompose.py`, `Retriever.chain`)

Comparison → one query per side (`"<side> <aspect>"`). Multi-part → one question per part (pronouns in later parts are resolved with the first part's content words). Chain → inner question + outer template: for "the lab of the scientist who leads Helios" the inner question is "Who leads the Helios Project?"; entities in the best-matching sentences of its evidence (excluding those already in the question, preferring titled or name-like persons and rejecting places/organisations) fill `{bridge}`; the outer question is then searched. Every bridge is logged.

## 14. Fusion and reranking (`Retriever.hybrid`, `app/rerank.py`)

Weighted reciprocal-rank fusion over the vector and BM25 lists of the question and of each sub-query (weight 1.0 / 0.8). The top `RAG_RERANK_CANDIDATES` are re-scored: `0.58·lexical + 0.22·RRF + 0.20·similarity`, or with a cross-encoder `0.50·CE + 0.30·lexical + 0.12·RRF + 0.08·similarity`. Lexical score = `0.30·best 2-sentence window coverage + 0.25·coverage + 0.10·coverage incl. heading/filename + 0.15·phrase adjacency + 0.10·identifiers/quotes + 0.10·answer-type present`. MMR (λ = 0.75) over term sets removes near-duplicates. Evaluation baselines (`forced=…`) skip this stage so ablations stay comparable.

## 15. Summaries (`app/summarize.py`)

Sentences are scored `Σ tf_doc(t)·idf(t) / (len^0.6 + 1)`, boosted for the first sentence of a section and for numbers, reduced for pronoun-led sentences; code, formulas and fragments are excluded; selection is greedy MMR with a per-section cap, then restored to document order. Spreadsheets are summarised structurally (columns, row count, first rows).

## 16. Numbers (`app/numeric.py`)

Quantities carry value, unit and magnitude (`4.5 million`, `₹5 crore`, `12.5%`, `2 kHz`; `5 m` is metres, `4.5M` is millions; identifiers like `AF-1870` are not numbers). The calculator needs two or more named items; each is matched to the single quantity closest (≤ 70 characters) to the question's key noun in a sentence that names the item, with identical units. Anything else yields a stated reason instead of a number.

## 17. Verification (`app/verify.py`)

Quoted phrases and identifiers are checked against the selected text. A matching ticket in a table must have the requested value in the same row. When a change calculation can be verified from unambiguous values with compatible units, the answer can include the result. Optional generated statements are checked against their cited passages using words, names and numbers. These checks are heuristic. Always inspect the source for important decisions.
