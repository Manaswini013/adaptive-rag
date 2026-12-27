# Version 12 validation · 25 December 2026

The following checks used a disposable Linux workspace with Python 3.12, a real FastAPI server, temporary SQLite and Chroma stores, deterministic hashing embeddings, and a simulated local Ollama endpoint. Network access was limited to loopback. The UI was built with Vite and exercised in Chromium.

- All 344 backend checks passed. Coverage includes ingestion, retrieval, OCR, citations, context memory, rejection of retired modes and independent approval for every general answer. The former remote provider and credential setup tests were retired.
- The browser checks cover launch with a busy port, opening an existing server, uploading documents, citation highlights, selected-file retrieval and wider retry.
- The interface checks cover dark and light themes, desktop and small screens, saved context, title search, rename, deletion, the calculator, deep search, per-question fallback approval, cancel, retry, unavailable model and opening older responses. The two sample PDFs were uploaded through the browser. Each of the four suggested prompts returned one or more citations.
- These checks verify the application workflow. They do not measure live Qwen quality or speed, verify the native Windows installer, or certify every answer. The attached question bank retains its historical results.

## Reproduce

Install the development dependencies in a Python environment. From the backend directory, run the following commands. The two optional browser checks require Playwright and its Chromium binary.

```powershell
python -m pytest -q
python -m pip install playwright
python -m playwright install chromium
python -m scripts.browser_smoke --busy-port
python -m scripts.interface_check
```

See START-HERE.txt for a live check on the Windows laptop. Use RUN-TESTS.bat to generate a fresh retrieval report with MiniLM.

---

# Historical measurements from prior releases

These results predate version 12. They are included for comparison.

## Retrieval update for the 230-query set

I ran the previous build and the revised code on the same 102-page aptitude PDF and poster with 143 PDF chunks and one OCR chunk. Both runs used MiniLM on CPU, the same source files, the same 230 question records and no external generator. Each conversation started with its prescribed history. The answer keys were visible during development and were used for scoring. The app does not load the question set at runtime. These are regression measurements on known files.

| Check | Previous build | Updated build |
|---|---:|---:|
| At least one reference chunk in the five hybrid results | 186/204 | 192/204 |
| Every reference chunk in the five hybrid results | 136/204 | 174/204 |
| Every reference chunk in the five hybrid results for multi-chunk requests | 43/100 | 79/100 |
| Accepted first result on ranking cases | 9/13 | 11/13 |
| At least one reference chunk cited in the final response | 45/204 | 200/204 |
| Every reference chunk cited in the final response | 31/204 | 186/204 |
| Every reference chunk cited for multi-chunk requests | 6/100 | 83/100 |
| Supported cases declined | 150/204 | 4/204 |
| Unsupported cases declined without citations | 14/14 | 14/14 |
| Explicit clarification route on ambiguous cases | 0/12 | 9/12 |
| Cited chunk IDs matching the reference list across supported cases | 55/122 | 332/492 |

The five-result hybrid measurement is a separate, history-free call. The final response can use history, route-specific search and more than five chunks. A complete match permits extra citations. The last row counts distinct chunk IDs per request, then pools them across requests. Unlisted chunks can be useful supporting context or irrelevant matches. For example, a page containing one formula may have several overlapping chunks. An ID match alone does not prove that an answer is correct. Image retrieval also does not prove which objects are in the picture.

Four cases with reference evidence produced no citation. R026 asked for a line that was absent, so rejecting the quotation was appropriate, but the app could have cited the related method. R090, R213 and R215 still needed better coverage of separate examples. Fourteen other supported cases included only some reference chunks. Three ambiguous questions surfaced multiple options without using the explicit clarification route.

### Verification of the historical build

- The extracted package passed 260 backend tests with external networking disabled and 7 separate launcher tests requiring loopback sockets. One dependency deprecation warning appeared. These checks used a deterministic fallback embedder.
- With MiniLM, the original 35 bundled questions, 24 additional synthetic cases and 41 PDF checks passed. The six screenshot questions produced citations on pages 3, 14, 14, 14, 4–5 and 4–5 respectively. The repeated replacement calculation produced 729 L for three draws and 590.49 L for five, and kept the definition of N in between.
- Headless Chromium loaded the compiled interface with the real FastAPI routes through an in-process test client. The check used the API to upload both files. It exercised the six chat prompts, a highlighted citation, the image overview, profit formulas, the document summary and the image preview. The document tests used a network-isolated process after an earlier run attempted optional telemetry.
- The launch scripts and the D-drive paths were preserved byte for byte. Testing ran on Linux. Native Windows installation and optional external generation were outside this run.

See the [PowerShell evaluation instructions](../README.md#run-the-retrieval-evaluation) for the command and the JSONL fields. No personal documents, question set, database, model weights or environment secrets are bundled.

## Earlier synthetic benchmark

The original release missed seven of the 35 bundled questions. The updated release passed all 35 on the same four files and the same question labels. The source files and dataset were checked byte for byte against the input ZIP. The tests use synthetic documents and were visible during development. They measure these specific cases. Real documents can give different results.

## Advanced study checks

The 102-page aptitude book was tested separately from the synthetic corpus. The development checks passed **41 of 41** scenarios with local MiniLM and no external generation. These include 35 supported requests and six cases requiring an abstention. The test checks expected text fragments, source IDs, page sets, citation markers, and the presence of quoted text in the supporting chunks. This is a targeted regression suite. It does not score every claim or estimate accuracy on unseen questions. Page references and expected answers are specific to this edition.

A browser run also checked the image and PDF together, the original equation figures, a two-page calculation, a follow-up changing the rate, a multi-part answer, generated quiz options and the time-conversion correction. The optional local model retry was tested with simulated outputs, including a fabricated number. The Windows batch launchers are unchanged. Testing used Linux.

To repeat the book checks from the backend directory, substitute the actual PDF location in the following command. It uses temporary storage. No personal uploads or model files are bundled.

~~~powershell
python -m eval.check_study_pdf "D:\path\to\the-aptitude-book.pdf"
~~~

## Results

| Check | Original | Updated | What counted as success |
|---|---:|---:|---|
| Bundled questions | 28/35 (80%) | 35/35 (100%) | All required values, or correct abstention |
| Answerable subset | 22/29 | 29/29 | All expected values present |
| Unanswerable subset | 6/6 | 6/6 | No unsupported answer |
| Separate retrieval cases | 11/24 | 24/24 | Correct cited values, no listed distractor, or abstention |
| CSV with 500 rows | 60/90 | 90/90 | Correct cited record or abstention for a blank or missing value |
| CSV with 750 rows | No baseline run | 120/120 | Same test with new values, order and sample |

The two subsets above partition the 35 questions. The 24 additional cases include similar identifiers, conflicting facts, exact quotations, accented names, missing evidence, document filters, and multi-step reasoning. They include both positive and negative examples. The larger CSV run samples 120 lookups from a new random seed and the same schema. It tests different rows using one question pattern.

## What changed in the answers

* **Multipart questions.** The original missed parts of questions m1, m2, m3 and d1. The revised system searches separately and combines supported findings, preserving citation numbers. For m1 it identifies the yearly budget change from about €416,000 to €43,000, a reduction of about €373,000, and retrieves how the savings were used. Unsupported parts are marked as missing.
* **Linked facts.** The original missed h4 and h5. In h5, the person who handled disputed labels is linked to his job through a separate staff entry. The resulting answer cites the adjudication and the job title.
* **Similar policies.** For k2, the selected text now ties DR-7 to the retention rule for raw recordings. The cited passage specifies seven years after the end of the grant.
* **Missing values.** All 30 original errors on the 500-row table involved blank amounts. A row with the right ticket number could be returned even when it only showed a location. The revised check requires a value for the requested field in the matching row. The new run passed 30 populated, 30 blank and 30 missing-ticket cases. The larger run passed 40 of each.
* **Recovery and scope.** Hybrid retrieval can still use keywords when vector lookup fails. Index repair handles missing embeddings. Reopening a conversation and broadening a query preserves the selected documents.

## Mixed PDF and image checks

An additional browser run used a 102-page aptitude book and a WEBP poster. The original app declined both the image and general math requests. For the profit query, it returned a sentence about changing a formula without showing the equation. The updated run showed both lines of the poster and retrieved the profit and loss examples on page 26. The profit answer linked to original diagrams on pages 26–30. A broad formula request included percentages, work rates and simple interest. The local caption used an optional quantized model. Visual estimates are fallible and OCR misread a comma as a period.

The browser checks used a live server, uploaded the files together and verified that the PDF figures decoded and the first profit citation opened page 26. A separate check reused the previous index. The source files and model weights are excluded from the archive. Run the test module tests/test_source_questions.py to exercise similar cases using in-memory fixtures. These examples measure specific failures, and do not estimate accuracy on arbitrary pictures or books.

## Document overview questions

The earlier build declined “explain wts the document about” and the same request with “what’s” spelled out. The updated build recognizes both as whole-document questions. It separates a short explanation from a request to list all topics. Tests cover informal wording, the difference between a broad summary and a specific question, mixed document and image scope, short notes, and a second numbered guide with different contents. The benchmark tables above describe the earlier retrieval run. They do not measure the quality of generated summaries.

## How the measurements work

The headline comparison uses B6, the adaptive route, and the same local embedding model in both versions. The updated evaluator retains the original required-text check as `original_match`. It also requires citations and finds the expected text in cited answer segments or a verified calculation. Repeating the question in a heading cannot earn credit. Unanswerable items require abstention and forbidden phrases disqualify a response. All 35 updated B6 outputs passed both scoring checks. Text matching can still miss subtle errors or penalize a correct paraphrase.

On the 29 answerable items the updated run measured **Recall@5 of 1.000** and **mean reciprocal rank of 0.931**. Recall is the fraction of labelled evidence phrases found among the first five results, averaged across questions. The new evaluator uses recorded retrieval rankings, interleaves rankings by position for multipart retrieval and removes duplicate chunk IDs. The original evaluator repeated a search to estimate rankings, so its retrieval metrics are not directly comparable. Citation precision and coverage were both 1.000 under the automated phrase checks. A human reader should still verify the reasoning against the highlighted source.

The original B6 mean retrieval time was 11.36 ms and the updated mean was 14.57 ms on these runs. The extra searches improve coverage at a latency cost. Thread scheduling, caching and query order affect these small measurements. They exclude upload and indexing. The estimated cost units in the app are weighted operation counts, not a measure of elapsed time or money. B1 through B5 force strategies and B6 also changes how multiple parts are answered. The results cannot isolate the effect of routing alone.

## Execution checks

* The earlier backend test suite passed all **249 tests** with the deterministic hashing embedder and temporary storage, including real OCR and API tests. The run reported one dependency deprecation warning from the AnyIO pytest plugin.
* The React production build completed. A headless Chromium test ran against the packaged UI and a live FastAPI server using MiniLM. It uploaded all four files, checked a two-source answer and highlighted citation, limited search to one policy, verified abstention, visited the results view and retried a scoped question after reopening its conversation.
* The main quantitative runs used `sentence-transformers/all-MiniLM-L6-v2` with the hashing fallback disabled and made zero external generation calls. The hashing-only rerun also passed 35/35 and 24/24. Its performance on semantic paraphrases may differ.

## Reproduce the checks

Start in `backend` with the development virtual environment active. Install the packages in `requirements-dev.txt`. To insist on MiniLM, set `RAG_ALLOW_FALLBACK_EMBEDDER=false` in `backend/.env` and leave the default embedding model. Allow internet access for the first model download. The tests use temporary storage. The experiment runner replaces current result files in `eval/results` and creates disposable indexes under `eval/runs`. Copy results elsewhere first if you want to preserve the included run.

```bash
python -m pytest -q
python -m eval.run_experiments
python -m eval.check_retrieval
python -m eval.check_orders --seed 731 --size 500 --sample 30
python -m eval.check_orders --seed 8407 --size 750 --sample 40
```

To repeat the optional UI test, keep the supplied `frontend/dist` directory or rebuild it with `npm ci` and `npm run build` in `frontend`. Run the following in `backend` with the same Python environment.

```bash
python -m pip install playwright
python -m playwright install chromium
python -m scripts.browser_smoke
python -m scripts.browser_smoke --busy-port
```

The browser test uses a disposable data folder and checks that a repeated launch reuses the server. The busy-port variant reserves 8000 for a separate local listener so the app must pick another port. Both scenarios use only loopback connections for the app. Tests also simulate Windows socket errors 10048 and 10013. The browser runs were conducted on Linux. The Windows launcher is for ordinary use and does not run the tests.

## Evidence files

All paths below are relative to `backend/eval/results`.

| File or folder | Contents |
|---|---|
| `RESULTS.md`, `latest.json`, `summary.csv` | Current MiniLM results and run settings |
| `per_question.csv` | All six configurations, question IDs, answers, timings and scores |
| `before_minilm/` | Original code on the same model and supplied corpus, with original scoring |
| `extra.json` and `before_minilm/extra.json` | The same 24 extra cases and their outcomes |
| `orders.json` and `before_minilm/orders.json` | 500-row CSV outcomes and original errors |
| `orders_extra.json` | 750-row CSV outcomes |
| `hash/` and `before_hash/` | Separate deterministic fallback runs |
| `before_fixes/` | Older historical run from the supplied archive |

For a more realistic accuracy estimate, set aside representative files that were never used to tune retrieval. Collect questions with expected values and supporting excerpts, including cases where the requested information is absent. Use the JSONL format in the README and run `python -m eval.run_experiments --dataset my_questions.jsonl --corpus my_documents_folder`. Inspect wrong answers and wrong refusals separately.
