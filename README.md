# Cost-Aware, Evidence-Guided Adaptive Query Routing with Multi-Hop Retrieval for Graph-Enhanced RAG

Ask questions about PDFs, scans, Word, PowerPoint, Excel, CSV, text, Markdown and images. Click a numbered citation to inspect the highlighted source. Select a subset of files to restrict the search. The app combines semantic and keyword search, follows links between documents, and can report when only part of a question has evidence.

**Version 12 runs locally.** The ZIP contains a ready-to-use interface, Python backend, Windows launchers, source code and sample files. No API key is needed. The packaged app uses local fonts and icons. Initial package or model downloads may require internet access.

## Interface

- Use the **+** button or drag and drop files into chat. Choose **All documents** to select specific files. A single selected filename replaces this label.
- The **Document chat** dropdown also contains **Deep search** and **Calculator**. Suggestions fill the composer for review. Enter sends, Shift+Enter adds a line.
- Ctrl+K searches the most recent 100 chat titles. Use the three dots to rename a chat or confirm its deletion. Collapse the sidebar with the panel icon. The sun or moon changes the theme.
- Use the copy button under any answer. A bookmark saves a cited context. Thumbs up marks helpful evidence and thumbs down flags missed evidence.
- Expand **Research details** to check the answer source, confidence when available, model when applicable and retrieval steps. The main chat omits the old model header, including when opening older conversations.
- The current API supports local document search, deep search and arithmetic. Live web search and external image interpretation have been removed. Local OCR still reads text in images and scanned PDFs.

## Local fallback with approval

On Windows, stop the previous server, extract the archive into a new folder and run **START-OLLAMA.bat**. It selects the installed `qwen2.5:3b` on this computer, and shares the usual D drive data directory. Your old project stays intact. See [START-HERE.txt](START-HERE.txt) for a short test.

- In **Document chat**, the app searches the selected files and runs the existing evidence checks first. If a self-contained question lacks evidence, **Use Ollama for this answer?** shows the question and asks what to do. You can also get a prompt with an empty library.
- **Yes, use Ollama** approves a general answer to that question only. **Search again** reruns a wider local search of the same files without a model. If that search still lacks evidence, select **Review options** to reopen the dialog. **Cancel** or Escape keeps the original result. All three choices update a single chat turn.
- The switch controls whether the app offers a choice. Prior approvals never authorize a new question. Document-based rewriting with checked citations continues independently.
- A general answer contains no document citations, evidence score or saved context. Open **Research details** to see how it was created. Check important facts independently.
- The fallback sends only the original question and a general instruction to a locally installed model on a loopback endpoint. A failed model check, timeout or invalid response keeps the document result.
- Ambiguity, explicit file or citation requests, saved contexts, conflicting evidence, partial answers, unfinished indexing and other tools stay on their original paths. The checks use English question patterns. For a strict evidence-only workflow, use **START-OLLAMA.bat** with **Ollama fallback** switched off.
- The switch is remembered by the browser. The button below a general answer repeats the search once with a wider document search and fallback off. To disable the feature at the server, set `RAG_OLLAMA_FALLBACK=false` in `backend/.env` and restart.
- `POST /api/chat` returns the original abstention and, when eligible, `details.ollama_offer` containing an ID and model name. This response never starts local general generation. To suppress the offer send `allow_ollama_fallback: false`.
- To decide, send `POST /api/messages/{message_id}/fallback` with the returned `conversation_id`, `offer_id` from `details.ollama_offer.id`, and `action` equal to `use_ollama`, `search_again` or `cancel`. Use a fresh offer for each decision. Each choice applies to the latest unanswered question and its original document selection. Stale or duplicate decisions return HTTP 409.
- `/api/health` reports the configured model and `ollama_fallback` eligibility. It does not probe the running server. A local general answer sets `general_knowledge=true`, `details.route=ollama_fallback`, `details.document_abstained=true` and `citations=[]`. Exclude it from retrieval hits.

## Document tools

| Control | How to use it | What to expect |
|---|---|---|
| **Save context** | Save a cited answer. In a new chat open **Saved context**, search by topic, choose the question and ask a follow-up. | The app uses the original sources for this turn locally. Type `again` to rerun the saved question. Changed, deleted or out-of-scope evidence blocks recall. |
| **Helpful** and **Missed evidence** | Rate a document response. Click the same rating again to undo it. | Similar searches may start with a wider hybrid search. Inspect **Research details**. Ratings stay on this computer. |
| **Use [filename]** | When two sources state different values for the same field, review the quotes and choose a file. | The app searches that file again. It makes no judgement about which source is authoritative. |
| **Deep search** | Put up to five self-contained questions on separate lines. | Each part gets a local search. A wider retry can fill gaps. Check the citations and any unresolved items. |
| **Calculator** | Try `1000 * (1 - 100/1000)^5`. | Local decimal arithmetic, parentheses, square roots and integer powers up to magnitude 100. Rounded results use ≈. |

**Memory and privacy.** Saving a context records a question, source references, an embedding and a content fingerprint in the local SQLite database. You control which saved question to reuse. Removing a saved context keeps the original chat. Deleting the source conversation removes its saved contexts and ratings. Deleting a document removes its saved contexts, but existing chat messages can still contain excerpts. This single-user app shares history and ratings with anyone using the same installation. Keep the database and backups private.

**Learning from feedback.** The local router looks for up to nine similar, distinct, recently rated questions with the same document selection, question type, model and index version. A strong match or several similar examples can change the search strategy. Four or more qualifying local answers with both good and bad ratings can raise the evidence threshold by up to 0.12. The base threshold and evidence checks remain in force. The models stay unchanged. Specialised lookups have their own rules. Use **Saved context → Clear all ratings** to reset the feedback.

**Limits.** Conflict detection looks for matching fields, values and units in up to 60 keyword matches. It can miss a disagreement expressed indirectly. Deep search has a time and question budget. Its questions are handled independently. Calculator does not solve symbolic equations.

## Bundled tests

Open TEST-GUIDE.html for the manual checks. After launching the app once, stop it with Ctrl+C and run RUN-TESTS.bat from this folder. See TESTING.txt for instructions. Keep your test files and reports private.

## Contents

```
RAG-v12-Local/
├── backend/                 FastAPI + retrieval engine
│   ├── app/                 source modules (see docs/ARCHITECTURE.md)
│   ├── tests/               automated tests and provider simulations
│   ├── eval/                corpus builder, labelled dataset, experiment runner, results
│   ├── scripts/             local server, browser test, index migration
│   ├── requirements.txt     runtime dependencies
│   ├── requirements-dev.txt + pytest, reportlab, xlwt, rank-bm25 (tests only)
│   └── .env.example         configuration template (no secrets)
├── frontend/                React + Vite source and prebuilt dist/
├── docs/                    VALIDATION.md, algorithms, diagrams and report template
├── windows-env.cmd          D drive paths for Windows launchers
├── START-OLLAMA.bat         Local Qwen launcher
├── start-app.bat            Launch the complete Windows app
├── start-backend.bat        Windows one-click backend start
└── start-frontend.bat       Windows one-click UI start
```

## Run on Windows

1. Install 64-bit Python 3.12 with the Python launcher or add Python to PATH. Back up any existing data first. Extract the ZIP to `D:\downlods\RAG-v12-Local` so you see `D:\downlods\RAG-v12-Local\start-app.bat`.
2. Double-click **`START-OLLAMA.bat`** for your local Qwen model or **`start-app.bat`** for the standard configuration. Keep the terminal open. The first run needs internet and several GB of available disk space for Python packages, PyTorch, OCR and the MiniLM model. The launcher creates a private virtual environment and copies the example configuration if needed.
3. The browser opens automatically when the server is ready. Use the address printed after **Adaptive RAG is ready**. The launcher prefers port 8000, then 8001 through 8010, then an available port selected by Windows. Use **Documents** to upload files. Wait for indexing to finish before asking questions. To try the example, upload all four files from `backend/eval/corpus` and ask “What does policy DR-7 say about raw recordings?” Inspect the cited seven-year retention rule.
4. Press Ctrl+C in the terminal to stop. The app saves your work in `D:\adaptive-rag\backend\data` on Windows.

Node.js is only needed when editing or rebuilding the interface. The browser test ran against the compiled UI on Linux. The Windows batch launcher was reviewed but could not be exercised on Windows here.

### Updating from VS Code

Stop the old server with Ctrl+C. Back up `D:\adaptive-rag\backend\data` while it is stopped. Extract the entire archive into a fresh folder, such as `D:\downlods\RAG-v12-Local`. Both launchers are at the root of the ZIP. Open that folder in VS Code and run this PowerShell command.

~~~powershell
.\START-OLLAMA.bat
~~~

Refresh the browser and start a new chat. The Windows launcher keeps app data in `D:\adaptive-rag\backend\data` even if the code is in a different folder. The page and section index is built on demand, so a first search can take longer. The existing vector collection does not need to be rebuilt for these changes.

### When a question needs more detail

In a new chat, try `7. What is the ratio?` The number labels a question in a list. It supplies no information about which quantities are being compared. The app should ask for the quantities or a page. Reply with `page 13` to search that page of the selected book, or specify both quantities in your question. For a sequence of related questions, omit list numbers in the follow-ups. A bare ratio request after a supported liquid-replacement calculation can reuse the quantities from that calculation.

A request to cite the source of a formula keeps the topic separate from the citation instruction. For instance, try `1. Give the formula for direct proportion and cite its source.` Click the page number and compare the definition and worked example with the answer.

For technical notes, include parentheses when asking about a function, for example `What is the purpose of input()?` If a question about code has no snippet, name the function or paste the lines. Files must finish indexing before they can supply evidence. Select the relevant file to isolate it from other uploads. The source-checked rewrite label concerns agreement with the retrieved text. You still need to check that the cited passage answers your question.

### Check what the app retrieved

- Ask about a single topic, then try the same thing with different wording. For example, ask “How do I divide a total according to people's shares?” and open the cited worked example.
- Keep related questions in the same chat with the same files selected. After a repeated replacement calculation, ask “What does N represent?” and then “What if I repeat the process five times instead?” A new calculation is labeled separately from the printed example.
- Open **Research details** to see how the app interpreted a follow-up. On the page and section search route you can see the pages, supporting chunks and weighted term overlap. Overlap measures search terms matched. It cannot tell you the probability that an answer is true.
- Click a source number to inspect the original. On a question about a region of a photo, the app can show the original with that region highlighted. The highlight is a viewing aid. It does not identify objects.

### Run the retrieval evaluation

After the first launch, open a second PowerShell terminal in the project root. Place the JSONL question set, its matching PDF and its matching image in your own evaluation directory. Substitute the paths below. The output path must be new. The report contains text from the sources, so store it privately.

~~~powershell
Set-Location .\backend
$python = 'D:\adaptive-rag\backend\.venv\Scripts\python.exe'
& $python -m eval.check_queries 'D:\eval\rag-retrieval-230.jsonl' 'D:\eval\book.pdf' 'D:\eval\poster.webp' --output 'D:\eval\results-01.jsonl'
~~~

Use the same source filenames when testing filename-sensitive questions. Use the same chunk settings and document revisions when comparing exact chunk keys. The evaluator uses temporary storage and disables external generation. It records the five results of a separate hybrid search and the citations from the full conversation-aware answer. Check the answers and any extra chunks manually. The uploaded evaluation set and source documents are separate from the code archive.

For another corpus, use repeated `--source` arguments, such as `--source 'A=D:\eval\handbook.txt' --source 'B=D:\eval\guide.pdf'`, in place of the two positional source paths. Each JSONL line needs `Test ID`, `User Query`, `Reference chunk keys` and `Mode`. A key such as `A:00000` identifies the first indexed chunk of A. Use an empty list with mode `Abstain` for an unsupported question or `Clarify` for ambiguity. Optional `Conversation` groups turns in file order and `First rank targets` lists acceptable top results.

### Testing questions about files

Stop the previous server with Ctrl+C. Extract the new release to a fresh folder on D. Keep your old folder and the shared data directory. Run **start-app.bat**, refresh the browser, and ask again in a new chat. Previous chat messages are saved snapshots. Existing indexed files work if their original uploads are still available. Re-upload only a missing or previously failed document.

* Ask “What's the image about?” to see its text. Click a source number to compare it with the original picture. For a picture with text, automatic visual estimates may describe the lower half to avoid a text overlay. The estimate is labeled separately and can be wrong.
* Ask “Describe the scene in the image” to try local captioning. The first explicit scene request or question about a textless photo can download about 246 MB of quantized model files from Hugging Face to the D drive. The captioner processes the image locally. Set RAG_IMAGE_CAPTION to cached or off in backend/.env to prevent automatic downloads. OCR and formula lookup work without the caption model.
* Ask “Give me profit formulas”, “Give me mathematical formulas” or “How do I calculate simple interest?” to search for actual equations. Some PDFs store equations as pictures. Click a figure to inspect the cited text and open the full page. Formulas labeled “From the example” substitute variable names for the worked numbers. Check each example and its assumptions against the page.
* Ask “Explain what this document is about” for a short overview. Informal wording such as “explain wts the document about” also works. In a numbered study guide the summary uses section titles, audience lines and an example exercise when available. Select one document to focus on it.
* Ask “List topics”, “Show shortcuts on average speed” or “What is the 24th shortcut?” in a numbered shortcut guide. For a short field, ask for the exact label in the file.

The equation search uses headings, mathematical notation and the original upload. It can miss vector drawings, unusual layouts, multi-line equations and image-only scans. Unrelated illustrations can appear beside equations. Figures require the native PDF text to match the stored index. An unavailable figure can still be checked by opening the source page. The configured threshold is a floor for feedback-based calibration.

### Advanced PDF questions

Select the intended PDF in the chat if more than one book is indexed. The new study features work locally. Existing native-text PDF indexes are usable when the original file still matches the stored text.

| To try | Ask |
|---|---|
| Compare two methods and a shared input | Compare simple and compound interest on Rs 10,000 at 10% for 2 years. |
| Change an input | What is the simple interest on Rs 5000 at 6% for 2 years? Then ask “What if the rate is 8%?” in the same chat. |
| Find a specific page | Which page explains relative speed in opposite directions? |
| Read a range | Summarize pages 26 to 31. |
| Study an example | Explain shortcut 24 step by step. |
| Combine two requests | Explain shortcut 24? What is the simple interest on Rs 2000 at 5% for 3 years? |
| Generate a quiz | Create 3 MCQs on profit and loss with answers. |
| Practice with solutions | Give me 5 practice questions with answers from time and work. |

A page number refers to the physical PDF page, counting from 1. Shortcut numbers refer to headings inside the book. The app shows up to 12 sections per ordinary range request. Ask for a smaller range to see more detail. It handles up to six independent questions separated by question marks. For a single subject, include it explicitly. A follow-up can change an interest calculation or ask for an example. Changing file selection resets those references.

The study reader works best with one numbered lesson per page and clearly labeled questions and answers. A matching source method is required for the supported calculations. Coverage includes common percentages, cost and selling prices, annual interest, ratios, equal-leg average speeds, two-worker rates and fair-coin counts. Changes beyond those patterns can require a reformulated question. Calculated amounts use up to six decimal places. Quiz choices are generated from the book's section names. Original exercises and generated output are labeled separately. Arithmetic checks cover some time conversions, work rates and distance substitutions. Check important results against the source and your own calculation.

For unstructured PDFs, regular hybrid search, topic summaries, comparisons and multi-hop retrieval remain available. Page-specific features depend on readable, aligned text. Scans, handwritten math, unusual layouts and examples split between pages can still fail. A citation lets you check the underlying passage. It cannot guarantee that an interpretation is correct.

### Upgrading after a port conflict

If you previously saw `WinError 10048`, the local port was already in use. Close the failed window. If another copy of the old Adaptive RAG is already serving your files, stop that copy with Ctrl+C before upgrading. Leave unrelated programs running. Extract this ZIP into a fresh folder on drive D and run `start-app.bat`. Keep the existing `backend\.venv`, `backend\data`, `backend\.env` and `.cache` folders or files in place. The ZIP contains none of them.

The updated launcher reserves the socket before loading the model. The UI and API share the selected port. Launching this version a second time with the same data folder reopens the active app once it is ready. If the first launch is still loading, wait for its window to display the URL.

### D drive storage

| Contents | Windows location |
|---|---|
| Uploaded documents | `D:\adaptive-rag\backend\data\uploads` |
| Conversations and metadata | `D:\adaptive-rag\backend\data\rag.sqlite3` |
| Vector index | `D:\adaptive-rag\backend\data\chroma` |
| Python environment and installed packages | `D:\adaptive-rag\backend\.venv` |
| MiniLM and other model downloads | `D:\adaptive-rag\.cache\huggingface` |
| Torch, pip, npm and temporary files | Separate folders in `D:\adaptive-rag\.cache` |

The launchers create their folders on D: even when you unpack the source elsewhere. They stop if D: is unavailable. The paths apply only to programs started by the launcher. No system environment variables are changed. The source, its optional `backend\.env` and the development UI's `node_modules` stay in the extracted folder. Python itself, the browser and any separately installed Ollama service keep their usual locations.

Previous uploads and conversations are not moved automatically. To reuse data from the same project on another drive, stop the old server and back up its entire `backend\data` directory. Before starting this version, copy that directory to `D:\adaptive-rag\backend\data` only if the destination does not already contain data. Keep the original until you verify the files and chats. Allow the launcher to create its own Python environment. The first run may download a fresh model even if a copy exists on another drive.

### Development setup

For the Windows development dependencies, run the following in PowerShell. This uses the same D: folders and starts the server without opening a browser.

```powershell
Set-Location 'D:\downlods\RAG-v12-Local'
.\start-backend.bat
```

On Linux or macOS with Python 3.12 installed, run the following from the project folder.

```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m scripts.serve
```

To require a specific port use `python -m scripts.serve --port 8080` in the active environment. Omit `--port` for automatic selection. For the optional development UI, start `start-backend.bat` first and wait for the ready message. Then run `start-frontend.bat`. Vite reads the selected port from the data directory at startup. Restart Vite if the backend changes ports. Rebuild the compiled UI with `npm ci` then `npm run build` from `frontend`.

### Check it works

* Open `/api/health` at the address displayed by the launcher. It should show `"embedding_model": "sentence-transformers/all-MiniLM-L6-v2"`. If it shows `fallback/hashing-ngram-384-v1`, the model couldn't load (no internet on first start, or `sentence-transformers` not installed). The app still works, but semantic search is much weaker. Fix the install and restart; existing chunks are kept and marked for re-embedding, then click **Retry** in Documents.
* For the interactive API documentation, open `/docs` at the same address.

## Using the app

* **Ask** in the chat. For document answers, a numbered marker identifies the source. Click it to see the filename, location (**Page 3**, **Slide 4**, **Sheet “Q3”**, **Image**), section, the highlighted sentence in context, an OCR notice with recognition confidence when the text was read from an image, and to open the original file (PDFs open at the cited page).
* **Question types** (in Research details): factual, conceptual, analytical, comparative, numerical, descriptive and summarisation. Each is retrieved and answered differently: summaries cover the whole document by section, comparisons retrieve each side separately and show a cited table or side-by-side list, numerical answers list the exact figures and calculate only when every number was found, multi-part questions answer each part and list what was **not found**.
* **File selection** is next to the + button. Select one or several documents to limit your search.
* Review **Research details** and the linked passages to check support for a claim.
* Uploads index in the background: you can keep chatting while a scanned PDF is being read; progress (“reading scanned page 3/20”) appears in the banner and in **Documents**.
* **Research details** under each answer shows the strategy chosen and why, every escalation step, the evidence checks, hops, latency, API calls and cost.
* If evidence is insufficient, eligible questions can prompt for a general answer from Ollama. Otherwise, the app can report missing evidence and offer a wider search.
* **Documents** lists status, pages, chunks, groups and failed chunks, with chunk previews, an integrity report, **Retry** (re-embeds only failed/stale chunks) and **Delete** (removes file, chunks, vectors and graph entries).
* **Research results** shows the latest evaluation run.


### Optional: local LLM synthesis (Ollama)

The dedicated local launcher already selects `qwen2.5:3b`. For the standard launcher, set `RAG_LOCAL_LLM_MODEL` in `backend/.env` to an installed name shown by `ollama list`. The model writes from the passages retrieved by the app. When a conceptual, analytical, descriptive or comparative PDF question otherwise lacks an answer, the app can run an additional hybrid search and try a cited synthesis. That retry rejects unsupported statements and missing or invalid citations. **Every statement it writes is checked against the passages it cites** (supporting words, numbers and names); unsupported statements are removed, and if too little survives the verbatim extractive answer is shown instead. The app works fully without it.

## Configuration

All settings are in `backend/.env` (see `.env.example`; the new OCR, reranker, spreadsheet and speed options are documented in `docs/UPGRADE.md`): chunk size and overlap, top-k, neighbour window, max chunks per group, max retrieval rounds, context budget (characters), max hops, latency budget, sufficiency and direct-answer thresholds, upload limit, CORS origins.

**Changing chunk size/overlap** affects new documents. For an existing document, click Documents → (re)index via `POST /api/documents/{id}/index`; unchanged chunks keep their embeddings.

## Reusing an existing index

If you already have chunks in a ChromaDB collection from an earlier version:

```powershell
cd backend
python -m scripts.migrate_legacy_index --list
python -m scripts.migrate_legacy_index --collection your_collection_name
```

The script backs up the active data directory first, imports chunks in their stored order (using `position`/`chunk_index` metadata), rebuilds neighbour links and groups, copies vectors **only** if the collection's embedding model matches (otherwise chunks are imported as *stale* and re-embedded on Retry), runs the integrity check, and never modifies the old collection. Use `--assume-model` if the old collection has no `embedding_model` metadata and you know which model created it.

## Tests

Use a Python environment with `requirements-dev.txt` installed. See [validation](docs/VALIDATION.md) for the optional browser test.

```powershell
cd backend
python -m pytest -q
```

Tests run offline with the deterministic fallback embedder in temporary folders; they never touch `backend/data`. The OCR tests need `rapidocr-onnxruntime` and `pypdfium2` and are skipped if those are missing. They cover every file format (including real OCR of a JPEG-compressed scan), question typing, decomposition, reranking, the numeric calculator, the hallucination verifier, per-type answering and scope handling, plus chunk offsets/neighbours/groups, cross-page page ranges, overlap, integrity detection, upload validation and path-traversal names, duplicate prevention, embedding reuse on re-index, persistence across restarts, failed-chunk retry, extractive answering without any API key, context expansion with separate citations, hybrid recovery of identifiers, multi-hop answers citing each hop, grounded graph edges, abstention, prompt-injection resistance, routing reasons, Ollama error handling and per-turn consent, deletion, legacy migration and stale-model handling, and the full REST flow.

Frontend production build: `cd frontend && npm run build`.

## Evaluation

```powershell
cd backend
python -m eval.run_experiments
```

This (re)builds the synthetic corpus if needed, indexes it into isolated folders under `eval/runs/`, runs six configurations on the same questions with generation disabled, and writes `eval/results/latest.json`, `summary.csv`, `per_question.csv` and `RESULTS.md`. The **Research results** page reads `latest.json`. B1–B5 force a retrieval strategy. B6 can also split questions and retrieve evidence separately for each part, so the comparison includes differences in answering logic.

| Baseline | Description |
|---|---|
| B1 | Vector-only, chunks without overlap |
| B2 | Vector-only, overlapping chunks |
| B3 | Hybrid vector + BM25 (RRF) |
| B4 | Hybrid + selective context expansion over logical groups |
| B5 | Always-on graph multi-hop (hybrid + expansion + graph every time) |
| B6 | Cost-aware adaptive router (proposed) |

### Dataset format

`eval/dataset.jsonl`, one JSON object per line:

```json
{"id": "h1", "category": "multi_hop",
 "question": "In which city is the laboratory of the scientist who leads the Helios Project located?",
 "answerable": true,
 "expected": ["Tromsø"],
 "evidence": ["led by Dr. Mira Okafor", "senior scientist at the Northbridge Marine Laboratory", "located in Tromsø"]}
```

* `expected`: strings that must all appear in the answer and its cited segments or verified calculation.
* `evidence`: short exact phrases from the source (whitespace-insensitive). Labels are phrases rather than chunk ids, so they stay valid when chunking settings change.
* `answerable: false` questions are correct only if the system abstains. Optional `forbidden` strings must not appear (used for the prompt-injection test).
* Use your own: `python -m eval.run_experiments --dataset my_questions.jsonl --corpus my_documents_folder`

### Historical benchmark results

These results use `sentence-transformers/all-MiniLM-L6-v2` on CPU with the adaptive router and no generative model.

| Check | Original project | Updated project |
|---|---:|---:|
| Bundled synthetic questions | 28/35 | 35/35 |
| Of those, questions with evidence | 22/29 | 29/29 |
| Of those, correct abstentions | 6/6 | 6/6 |
| Additional retrieval cases | 11/24 | 24/24 |
| 500-row CSV lookups | 60/90 | 90/90 |
| New 750-row CSV lookups | No baseline run | 120/120 |

On the 29 answerable questions, the updated system found all labelled evidence phrases in its first five ranked chunks. See [validation details](docs/VALIDATION.md) for the scoring rules, changed retrieval measurement, timing and limits. The [complete results](backend/eval/results/RESULTS.md) cover all six configurations. Results on new files can vary.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Status, embedding model, local model configuration and fallback availability |
| GET | `/api/settings` | public settings (no secrets) |
| POST | `/api/documents` | upload one or more files (`files` multipart field). `?wait=false` returns immediately and indexes in the background (poll `GET /api/documents`) |
| GET | `/api/capabilities` | supported formats, whether OCR / reranker are available |
| GET | `/api/documents` | list with chunk/group/failed counts |
| GET/DELETE | `/api/documents/{id}` | details / delete everything for a document |
| POST | `/api/documents/{id}/index` | re-index (reuses unchanged embeddings) |
| POST | `/api/documents/{id}/retry` | re-embed failed/pending/stale chunks only |
| GET | `/api/documents/{id}/validate` | integrity report |
| GET | `/api/documents/{id}/chunks` | paginated chunk previews |
| GET | `/api/documents/{id}/groups` | logical groups |
| GET | `/api/documents/{id}/file` | original file |
| GET | `/api/documents/{id}/figures/{page}/{index}` | eligible embedded figure from a PDF page, numbered from page 1 and image index 0 |
| GET | `/api/chunks/{chunk_id}` | one chunk |
| GET | `/api/index/stats` | indexing statistics, embedding status, graph size |
| POST | `/api/chat` | Send `message` with optional `conversation_id`, `document_ids`, `broaden` and `mode` (documents, research or calculator). Document chat accepts `context_id` and `allow_ollama_fallback`. |
| POST | `/api/messages/{mid}/fallback` | Decide on an offer with `conversation_id`, `offer_id` and `action` (use_ollama, search_again or cancel). |
| POST | `/api/messages/{mid}/memory` | Save or remove a context with a boolean `saved` field. |
| POST | `/api/memory/search` | Search with optional `query` and `document_ids`. |
| POST | `/api/messages/{mid}/feedback` | Set `vote` to helpful, missed or clear. |
| DELETE | `/api/feedback` | Clear all local ratings. |
| GET/PATCH/DELETE | `/api/conversations[/{id}]` | chat history |
| GET | `/api/metrics` | route counts and averages from your chats |
| GET | `/api/evaluation` | latest evaluation results |

Cancelling: the **Stop** button aborts the request in the browser. The backend can finish processing and save the query in the background. Stopping the browser request cannot recall a request already sent to a provider.

## Known limitations

* Evidence sufficiency is lexical (IDF-weighted term coverage, a small synonym table, answer-type checks). It can miss paraphrases, attach a pronoun to the wrong subject or split a complex question incorrectly.
* Entities are capitalised phrases, acronyms and identifiers; lower-case concepts are not graph nodes, and relation labels are the words between two entities in a sentence.
* Document answers can quote irrelevant passages or misinterpret context. For a calculation, check the source rule, user-supplied inputs and units. Calculator mode uses only the expression you enter.
* Heading detection is heuristic; unusual layouts may produce imperfect sections (chunks and citations stay correct).
* OCR reads printed text well (≈1–3 s per page on a basic CPU) but not handwriting, and tables inside scans are read as text lines, not as tables. Word files only have page numbers if Word saved page breaks; formula results in Excel are the values Excel last saved.
* The included evaluation is small and synthetic, and the threshold sweep reuses the same questions; treat it as a sensitivity analysis.
* Single-process design (SQLite + embedded Chroma) intended for one user on a laptop, not a multi-user server.

## Future improvements

Potential improvements include evaluating feedback on fresh questions, semantic entailment checks, table recognition on scanned pages, streaming and evaluation on larger unseen benchmarks.

## Security notes

The app validates file type and size and stores uploads under generated names. Use the single-user server on your computer. Anyone with access to the data folder can read its contents. Review citations before relying on an answer.
