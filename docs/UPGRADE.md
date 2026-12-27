# Upgrade notes: formats, OCR, question types, verified answers

This document describes what changed, how each part works, how to configure it, and what was and was not verified.

## What you get

| # | Requirement | What was built | Main files |
|---|---|---|---|
| 1 | All formats | PDF, DOCX, PPTX, XLSX, XLS, CSV, TXT, Markdown, PNG/JPG/BMP/TIFF/WEBP. Slides, sheets and images are the "pages" of their format, so citations say *Slide 4*, *Sheet “Q3”*, *Image*. Tables become one sentence per row (`Row 7: Project: Helios; Budget: 4500000; Lead: Okafor.`) so a row is a citable fact that keeps its column names. | `ingestion.py` |
| 2 | OCR | RapidOCR (pip only, models bundled, offline) or Tesseract. Only pages/images that need it are OCR'd. Pages are binarised first (see "OCR lesson" below), reading order and two-column pages are reconstructed, confidence is stored and shown to the user. | `ocr.py`, `ingestion.py` |
| 3 | Hybrid retrieval | BM25 + vector + weighted RRF, with extra queries (per side of a comparison, per sub-question) fused into the same ranking. BM25 is now an inverted index (positive IDF at search time, with a separate reference scoring mode for tests). | `bm25_index.py`, `retrieval.py` |
| 4 | Semantic search and reranking | Second stage: lexical reranker (IDF coverage, best 2-sentence window, phrase adjacency, exact identifiers, answer-type presence) or an optional cross-encoder, then MMR to drop near-duplicates. | `rerank.py` |
| 5 | Multi-hop | Chain decomposition: the inner question is answered first, the entity found in its evidence replaces `{bridge}` in the outer question (graph traversal still runs if that is not enough). | `decompose.py`, `retrieval.py`, `router.py` |
| 6 | All question types | Transparent rule-based classifier: factual, conceptual, analytical, comparative, numerical, descriptive, summarisation. Drives retrieval depth, starting stage and the answer builder. | `question_types.py`, `qa_modes.py` |
| 7 | Multi-document QA and comparison | Document scope selector; per-side retrieval; comparison as a cited table (when both sides are table rows) or side-by-side list; asks which documents to compare when that is ambiguous. | `qa_modes.py`, frontend |
| 8 | Citations, pages, evidence | Every citation carries `page_label`, quotes, OCR flag and confidence, and for comparisons the item it supports (`role`). PDFs open at the cited page. | `qa_modes.py`, `SourcePanel.jsx` |
| 9 | Chunking / context | Bullets are their own sentences, running headers/footers and page numbers are removed from PDFs, table rows are sentence-sized, abbreviations like `Rs.`/`Inc.` no longer end sentences. | `ingestion.py`, `text_utils.py` |
| 10 | Fewer hallucinations, missing info | Every generated statement is checked against its cited passages (words, numbers, names); unsupported ones are removed; multi-part questions list unanswered parts; calculations refuse instead of guessing. | `verify.py`, `numeric.py`, `qa_modes.py` |
| 11 | Basic laptop | Lazy OCR/model loading, OCR only where needed, capped threads, inverted-index BM25, background indexing with progress, cached LLM probe, Ollama context/length caps. | various |

## Question types and how each is answered

| Type | Example | Retrieval | Answer |
|---|---|---|---|
| factual | Who leads the Helios Project? | cheapest sufficient stage (direct → vector → hybrid …) | the supporting sentence(s), cited |
| conceptual | What is ClickNet? | same, definition sentences preferred | 1–4 sentences |
| analytical | Why was the grant reduced? | 1.5× depth, reranked | up to 6 connected sentences, cited |
| comparative | Compare Helios and Coral Watch on budget | one retrieval per side (by document if each side is a document) | table or side-by-side, calculated difference if asked, sides with no evidence listed as not found |
| numerical | How many buoys upload data? | normal | the sentence plus the extracted figures; a calculation only if every operand was found |
| descriptive | Describe the methodology section | section-level expansion | sentences in document order |
| summarisation | Summarise the document | whole document (or the topic's sections), not similarity search | Topics covered + the most central sentences, balanced across sections |

Multi-part questions ("Who …, and where …?") are answered as one when one retrieval covers every part. Otherwise the uncovered parts are searched separately (pronouns resolved from the first part) and appended, or reported under **Not found in the documents**. A good answer is never replaced by a worse one.

## How "hallucination reduction" works

1. **Extractive by default.** Without a local model, every sentence shown is a verbatim sentence from your document.
2. **Verified rewrite.** With Ollama configured, the model only rewrites already-selected passages. `verify.py` checks each statement: at least 60% of its content words must appear in the cited passage (synonyms allowed), every number must appear (4.5 million = 4,500,000 = "4.5M"), and every capitalised name must appear. Failing statements are removed; if more than half fail or the supported share is below `RAG_MIN_GROUNDING`, the verbatim answer is shown and the reason is recorded in *Research details*.
3. **Gaps are stated.** "The documents do not mention X" is allowed in model output (admitting a gap is not a claim); parts of a question without evidence are listed.
4. **No guessed arithmetic.** `numeric.py` computes difference, sum, average, ratio, percent-of and percent-change only if each named item maps to exactly one number next to the question's key noun, all in the same unit. Otherwise: "I did not calculate … because …".

## Configuration (all optional, in `backend/.env`)

| Setting | Default | Meaning |
|---|---|---|
| `RAG_OCR_MODE` | `auto` | `auto` OCR only what needs it, `always`, `off` |
| `RAG_OCR_ENGINE` | `rapidocr` | or `tesseract` (install the program and set `RAG_TESSERACT_CMD`) |
| `RAG_OCR_DPI` / `RAG_OCR_MAX_PAGES` | 170 / 150 | render resolution / pages OCR'd per file |
| `RAG_OCR_EMBEDDED_IMAGES` | `false` | also OCR pictures inside PowerPoint |
| `RAG_MAX_SHEET_ROWS` | 5000 | rows indexed per sheet / CSV |
| `RAG_RERANKER` | `lexical` | `cross-encoder` (needs one ~90 MB download, falls back to lexical if unavailable), `off` |
| `RAG_PARTIAL_ANSWERS` | `true` | answer the answerable parts of a multi-part question |
| `RAG_SUMMARY_MAX_SENTENCES` | 10 | length cap for summaries |
| `RAG_MIN_GROUNDING` | 0.5 | minimum supported share for a local-model rewrite |
| `RAG_TORCH_THREADS` | 0 (auto) | set 2–4 to keep a small CPU responsive during indexing |
| `RAG_LOCAL_LLM_NUM_CTX` / `_MAX_TOKENS` / `_KEEP_ALIVE` | 4096 / 450 / 10m | Ollama speed knobs |

## Database

Five columns were added to `documents` (`page_unit`, `ocr_pages`, `ocr_confidence`, `warnings`, `ocr_page_list`). They are added automatically the first time the new version opens an existing database; nothing is rewritten, existing documents keep working, and a second start is a no-op. Documents that were `pending`/`indexing` when the server stopped are marked *failed – click Retry* instead of spinning forever.

## Lessons found while testing (kept as regression tests)

* **OCR lesson.** Most scanned PDFs are JPEG-compressed. On such pages the bundled recogniser dropped the spaces between words (`TheHeliosProjectbeganinMarch2021`; correct spacing on 17 of 36 test lines). Adaptive-threshold binarisation before OCR fixed it (36 of 36). It is built in, with a fallback to the untouched image if confidence is low.
* **Scope leak (pre-existing).** The graph multi-hop stage ignored the selected documents and could cite another file. Fixed in `Retriever.multihop`.
* **"When" questions** rejected clock times and weekdays ("closes at 5 pm"), so a one-line document could not answer them. Fixed.
* **Header stripping** must never delete body text: it only considers short lines on pages with at least 8 lines.

## Verification status

See the [current validation report](VALIDATION.md) for the MiniLM and fallback runs, test coverage, browser checks and limitations.

## Known limits

* Very different phrasing between question and document still depends on the embedding model; the lexical reranker cannot fix a recall miss.
* A question about something the document mentions only in passing can return a loosely related sentence (the same behaviour as before the upgrade); the *confidence* badge and *Research details* show how weak the evidence was.
* OCR does not read handwriting, and tables inside scans are read as lines of text.
* The classifier is rule-based and English-oriented.
* DOCX files only have page numbers if Word saved page breaks in them.
