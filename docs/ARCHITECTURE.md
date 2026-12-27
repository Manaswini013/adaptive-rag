# Architecture

## Components

```mermaid
flowchart LR
  subgraph Browser["React + Vite UI"]
    Chat[Chat + citations]
    Lib[Document library]
    Res[Research results]
  end
  subgraph API["FastAPI (app/main.py)"]
    Routes[REST routes]
  end
  subgraph Engine["RAGEngine (app/engine.py)"]
    Ingest[Ingestion & validation]
    Chunk[Chunking & grouping]
    Integ[Integrity checks]
    Router[Adaptive router]
    Retr[Retriever: vector / BM25 / hybrid / expansion / graph]
    Evid[Evidence sufficiency & extractive answer]
    Gen[Optional: local LLM]
  end
  subgraph Storage
    SQL[(SQLite: documents, chunks, groups,\nentities, relations, chats, logs)]
    Chroma[(ChromaDB: vectors keyed by chunk id,\none collection per embedding model)]
    Files[(Uploaded files)]
  end
  Emb[[Sentence Transformers\nall-MiniLM-L6-v2, local]]

  Browser -- /api --> Routes --> Engine
  Ingest --> Chunk --> Integ
  Chunk --> SQL
  Chunk --> Emb --> Chroma
  Router --> Retr --> Evid
  Retr --> Chroma
  Retr --> SQL
  Evid --> Gen
  Ingest --> Files
```

## Question flow

```mermaid
flowchart TD
  Q[Question] --> M{Mode}
  M -- calculator --> CAL[Local arithmetic]
  M -- research --> MULTI[Search up to five questions separately]
  M -- documents --> F[Analyse: entities, identifiers, relational cues]
  F -->|identifiers or relational| H[Hybrid RRF]
  F -->|otherwise| V[Vector search]
  V --> D{Top chunk alone sufficient\nand score >= direct threshold?}
  D -- yes --> ANS
  D -- no --> S
  H --> S{Evidence sufficient?}
  S -- yes --> ANS[Extractive answer, one citation per sentence]
  S -- no --> B{Budget left?}
  B -- no --> AB{Eligible for local fallback?}
  AB -- no --> MISS[Keep original response]
  AB -- yes --> ASK{Choose in dialog}
  ASK -- Cancel --> MISS
  ASK -- Search again --> RETRY[Wider search of the same selection]
  RETRY -- Cited result --> OUT
  RETRY -- Insufficient --> REVIEW[Keep result and offer review]
  REVIEW -- Review options --> ASK
  ASK -- Yes --> OG[Send question alone to Ollama]
  OG --> OK{Usable answer?}
  OK -- yes --> GK[Record provenance in Research details without source citations]
  OK -- no --> MISS
  B -- yes --> N[Pick next step from the failed check:\nhybrid / context expansion / graph multi-hop]
  N --> S
  ANS --> L{Optional synthesis enabled?}
  L -- yes --> LS[Check proposed statements and citations]
  L -- no --> OUT[Return answer + research details]
  LS --> OUT
```

## Indexing flow

```mermaid
flowchart TD
  U[Upload] --> V{Valid type, size,\nnot duplicate?}
  V -- no --> E[Clear error]
  V -- yes --> X[Extract text + page map]
  X --> C[Detect headings, split sentences,\npack chunks with sentence overlap]
  C --> GR[Build logical groups]
  GR --> R{Chunk unchanged and\nembedded with this model?}
  R -- yes --> K[Keep existing vector]
  R -- no --> EM[Embed in batches;\nretry individually on failure]
  EM --> ST[Mark indexed / failed]
  K --> GPH[Extract entities + grounded edges]
  ST --> GPH
  GPH --> FIN[Document status: indexed / partial / failed]
```

## Data model (SQLite)

| Table | Purpose |
|---|---|
| `documents` | id (SHA-256 prefix), filename, stored file, page/char counts, status, full text, embedding model, timings |
| `chunks` | id, document, position, text, page range, section, char offsets, group, prev/next ids, embedding model, index status, error |
| `groups` | id, document, label, kind, first/last position, chunk count, related groups |
| `index_failures` | failed extraction/embedding attempts for auditing and retry |
| `entity_mentions`, `relations` | grounded entity graph (each relation keeps chunk id + sentence) |
| `conversations`, `messages` | chat history with stored citations and research details |
| `query_logs` | route, reasons and metrics per question |

## Module map

| File | Responsibility |
|---|---|
| `app/config.py` | settings from environment / `.env` |
| `app/ingestion.py` | validation, safe filenames, extraction, page map |
| `app/chunking.py` | headings, sentence units, chunk packing, groups |
| `app/integrity.py` | integrity report |
| `app/embeddings.py` | MiniLM loader + labelled fallback |
| `app/vector_index.py` | ChromaDB wrapper |
| `app/bm25_index.py` | BM25 + IDF |
| `app/retrieval.py` | the five retrieval strategies |
| `app/graph.py` | entity extraction, grounded edges, graph queries |
| `app/evidence.py` | assembly, sufficiency, sentence selection |
| `app/router.py` | adaptive routing |
| `app/generation.py` | optional Ollama |
| `app/ollama_fallback.py` | Local eligibility, per-question confirmation, retry and general answer provenance |
| `app/engine.py` | orchestration, indexing, migration, answers |
| `app/main.py` | REST API |
| `eval/` | corpus builder, labelled dataset, experiment runner, results |

## Page and section retrieval

`app/passages.py` builds a lazy in-memory lookup for selected documents. Source offsets stay in the original indexed chunks. Text extracted from a native PDF is aligned only when the text matches the stored revision. Other inputs can use indexed chunk windows. Short prose windows respect document boundaries and logical groups. The table search path retains its row-level checks.

The hybrid retriever merges keyword and vector rankings, reranks them, and can promote supporting chunks belonging to the strongest matching PDF page. For declined queries, a second search can use a combination of local embeddings, section headings, term rarity, phrases, spelling variants and numeric constraints. It can return source excerpts when a full synthesis is unavailable. A successful structured lookup or verified generation keeps its own evidence.

The recovery stage considers up to 16 sources, using a keyword and vector shortlist for larger collections. The cache holds at most 20 source indexes and is cleared after an index update. For sources with more than 400 parent passages, the extra dense pass is skipped. Parent embeddings use a bounded prefix. These limits affect long documents and large collections. The main chunk index remains available.

The chat handler restores only the last successful document turn for follow-up state when the selection is unchanged. Subject resolution rechecks the cited identifier in the live index. Supported arithmetic stores the source ID and parameters. A numerical follow-up has to match the method and source. Poster OCR and estimates from the optional local captioner have separate labels. Positional questions can open a highlighted view without guessing at object identities.

## Question interpretation

The document answer path separates question labels and trailing formula citation requests before deciding which search to run. Explicit document selection remains authoritative. The missing-target check runs before any answer generator. Clarifications carry no citations or confidence score. The chat API can remember that a ratio or formula needs a topic for the next short reply in the same selection. An unrelated question starts a new search. A previous successful calculation can provide its validated parameters for a ratio follow-up. A numbered question is treated as independent for that decision.

`app/question_focus.py` contains the missing-target and follow-up rules. `app/reference_notes.py` supplies extra query terms for technical concepts and checks individual statements in the matching sections. The answer shows the indexed evidence. Function names, operations, container types and qualifiers are checked separately. The app can expand a limited vocabulary of technical abbreviations, such as AI, at search time. It does not run uploaded code. Detailed method lookup uses local heuristics, so ambiguous names and unfamiliar layouts can still require a more specific question.

`app/study.py` and `app/study_math.py` handle supported equation and premise checks. A boat or river speed rule needs the corresponding target assignment and numeric working on the cited page. A proportionality claim is checked only when the expected wording and definition are present. These checks cover limited patterns and do not provide a universal contradiction detector.
