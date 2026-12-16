# Implementation Plan

Phase-wise build plan for the facts-only mutual fund FAQ assistant defined in [problemStatement.md](./problemStatement.md) and specified in [architecture.md](./architecture.md).

Each phase leaves the repository in a runnable, tested state before the next phase begins. Tests use saved HTML fixtures and an in-memory / temp-dir vector store. They do not call HDFC, AMFI, SEBI, Groww, or Groq.

## Phase Overview

| Phase | Focus | Primary Outputs | Status | Depends On |
| --- | --- | --- | --- | --- |
| 0 | Project setup and configuration | `pyproject.toml`, `.env.example`, `app/config.py` | **Done** (revise deps/config for Chroma before 2E) | — |
| 1 | Allowlist, scheme registry, and alias matching | `data/sources.yaml`, `app/corpus/sources.py`, `app/corpus/schema.py`, `app/gate/schemes.py` | **Done** | Phase 0 |
| 2A | Data fetching | `app/corpus/fetch.py`, `data/raw/*.html` | **Done** | Phase 1 |
| 2B | Parsing and extraction | `app/corpus/extract.py` | **Done** | Phase 2A |
| 2C | Cleaning and filtering | section denylist / keep-list in `extract.py` | **Done** | Phase 2B |
| 2D | Chunking | `app/corpus/chunk.py`, text chunks in `data/chunks.parquet` | **Done** | Phase 2C |
| 2E | Document embedding | `app/corpus/embed.py`, FastEmbed vectors for existing chunks | **Done** | Phase 2D |
| 2F | ChromaDB vector storage | `app/corpus/chroma_store.py`, `data/chroma_db/` | **Done** | Phase 2E |
| 2G | Query embedding and semantic retrieval | query embed + cosine filter helpers | **Done** | Phase 2F |
| 3 | Corpus store and backend initialization | `app/corpus/store.py`, `app/main.py`, `GET /api/meta`, `GET /health` | **Done** | Phase 2G |
| 4 | Privacy and intent classification | `app/gate/pii.py`, `app/gate/intent.py`, fixed replies | **Done** | Phase 1 |
| 5 | Hybrid retrieval (facts + exact Chroma + semantic) and templates | `app/answer/retrieve.py`, `app/answer/guard.py` | **Done** (against `RetrievalStore` protocol; wire via Phase 3 store) | Phase 3, Phase 4 |
| 6 | LLM integration and answer service | `app/answer/prompt.py`, `app/answer/llm.py`, `app/answer/service.py` | **Done** | Phase 5 |
| 7 | Ask API | `app/api/ask.py`, `POST /api/ask` | **Done** | Phase 6 |
| 8 | Frontend | `app/web/templates/`, `app/web/static/`, `GET /` | **Done** | Phase 3, Phase 7 |
| 9 | End-to-end verification | Chroma verified, browser checks, `README.md` | **Done** | Phase 2F, Phase 8 |

### Preservation rule (do not redo completed work)

Phases **0–9** are complete. **Post–Phase-9 corpus policy change (Groww-sourced schemes):**

- Scheme `source_url` values are the five Groww Direct Growth URLs (fetch + cite). HDFC AMC scheme pages are no longer the scheme corpus.
- Expanded fact fields: NAV, AUM, fund managers, inception; chunk sections for holdings and sector allocation.
- `data/raw/` holds Groww scheme HTML (+ SEBI/AMFI docs) plus `fetch_manifest.json`.
- `data/facts.parquet` has five Direct-plan fact rows; Chroma holds **77** chunks (scheme sections + general docs) with **384-dim** FastEmbed vectors (`BAAI/bge-small-en-v1.5`).
- `chunks.parquet` remains an optional audit mirror (documented in `README.md`).
- Performance replies cite the named scheme’s Groww page (no return figures); snapshot NAV is a factual attribute.

**Do not re-fetch, re-parse, or re-chunk** unless `data/sources.yaml` or the raw HTML changes. Never replace Chroma with manual NumPy cosine search over Parquet vectors.

---

## Post–Phase-9 — Groww corpus + expanded scheme facts

**Status: Done.** Allowlist flipped to Groww schemes; extract reads Groww `__NEXT_DATA__`; docs and tests updated.

### Deliverables

- `data/sources.yaml` — scheme `source_url` = Groww URL; removed HDFC factsheet fixed link.
- `app/corpus/sources.py` / fetch / Chroma / guard host policy — allow `groww.in` for schemes.
- `app/corpus/extract.py` + `FactRow` — NAV, AUM, managers, inception; holdings/sector sections.
- Intent / retrieve / templates / compose — new attributes; performance cites Groww scheme page.
- Rebuilt `facts.parquet`, `chunks.parquet`, `data/chroma_db/`; Groww-shaped test fixtures.
- Updated `README.md`, `architecture.md`, `problemStatement.md`.

Phase 4 depends only on the registry, so it can be written against fixture questions before the store exists. Phase 5 is where the gate first runs against loaded facts and the hybrid retrieval strategy is implemented.

---

## Post–Phase-9 — Scheduled corpus refresh (GitHub Actions)

**Status: Done.** Offline refresh keeps NAV/attributes current on weekdays and reindexes holdings/documents when text changes or on a weekly force pass. The ask path still never fetches the web.

### Cadence

| Schedule | Mode | Behaviour |
| --- | --- | --- |
| Weekdays 19:00 IST (`cron: 30 13 * * 1-5`) | `daily` | Fetch → update `facts.parquet`. Skip embed/Chroma when chunk texts and embeddings are unchanged; otherwise re-embed + index. |
| Sundays 19:00 IST (`cron: 30 13 * * 0`) | `weekly` | Fetch → facts → always re-embed + Chroma publish. |

### Deliverables

- `app/corpus/refresh.py` — `python -m app.corpus.refresh --mode daily|weekly`
- Optional `CorpusMeta` audit fields: `last_facts_refresh_at`, `last_chunks_reindex_at`, `last_refresh_mode`, `refresh_skipped_embed`
- `.github/workflows/corpus-refresh.yml` — schedule + `workflow_dispatch`; force-adds and commits facts/chunks/meta/chroma on success (`data/raw/` stays uncommitted)
- `tests/test_refresh.py` — offline fixture coverage for skip vs force-reindex paths
- Docs: `README.md`, `architecture.md` §6.3.1, `problemStatement.md`, `.env.example`, `.gitignore` notes

### Verification

```bash
pytest tests/test_refresh.py
python -m app.corpus.refresh --mode daily --fixtures tests/fixtures --fake-embedder
```

Live Action: **Actions → Corpus refresh → Run workflow** (requires network to Groww/SEBI/AMFI and write access to push corpus artifacts).

---

## Phase 0 — Project Setup and Configuration

**Goal:** Create the Python 3.12 project skeleton, dependency manifest, and typed settings so later modules share one configuration contract.

**Status:** Complete for the initial scaffold. Before Phase 2E, update dependency and configuration contracts as follows (docs already reflect this; code/config files update when Phase 2E starts).

### Deliverables

- `pyproject.toml`
  - Target Python `>=3.12`.
  - Runtime dependencies: `fastapi`, `uvicorn[standard]`, `polars`, `pydantic`, `pydantic-settings`, `httpx`, `jinja2`, `pyyaml`, `trafilatura`, `beautifulsoup4`, `fastembed`, **`chromadb`**.
  - `numpy` may remain only if pulled transitively; do **not** use it for hand-rolled similarity search.
  - Optional dependency group `render`: `playwright`, used only by fetch/ingest `--render`.
  - Dev dependencies: `pytest`, `pytest-asyncio`, `ruff`.
  - Do **not** add LangChain, LlamaIndex, or similar frameworks.
- `.env.example` documenting every variable in Section 12 of `architecture.md`:
  - `SOURCES_PATH` (default `data/sources.yaml`)
  - `FACTS_PATH` (default `data/facts.parquet`)
  - `CHUNKS_PATH` (default `data/chunks.parquet`) — transitional text mirror
  - `CHROMA_PATH` (default `data/chroma_db`)
  - `CHROMA_COLLECTION` (default `mf_faq_chunks`)
  - `CORPUS_META_PATH` (default `data/corpus.meta.json`)
  - `EMBEDDING_MODEL` (default `BAAI/bge-small-en-v1.5`) — **not** `bge-large`
  - `RETRIEVAL_MIN_SCORE` (default `0.45`)
  - `RETRIEVAL_TOP_K` (default `4`)
  - `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` (optional at boot; required only when a factual answer has no fact-row template). Provider is Groq, base URL `https://api.groq.com/openai/v1`, model `openai/gpt-oss-120b`.
  - `LLM_TIMEOUT_SECONDS` (default `20`)
  - `LLM_MAX_TOKENS` (default `300`)
  - `QUESTION_MAX_CHARS` (default `500`)
- `.gitignore` excluding `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `data/raw/`, `data/facts.parquet`, `data/chunks.parquet`, **`data/chroma_db/`**, and `data/corpus.meta.json`. `data/sources.yaml` stays tracked.
- `app/config.py`
  - `Settings(BaseSettings)` loading from the environment and `.env`.
  - Paths for facts, chunks (transitional), Chroma, and meta.
  - `LLM_API_KEY` stored as `SecretStr | None`.
  - `llm_configured -> bool` as today.
  - Validation: `0 < RETRIEVAL_MIN_SCORE <= 1`, `RETRIEVAL_TOP_K >= 1`, etc.
- Package layout from Section 6 of `architecture.md`, including future `embed.py` and `chroma_store.py`.

### Verification

- `tests/test_config.py` checks defaults, a `.env` override, threshold validation, and that `repr(settings)` does not contain the API key.

---

## Phase 1 — Allowlist, Scheme Registry, and Alias Matching

**Status: Done.** Do not rework unless the allowlist changes.

### Deliverables (completed)

- `data/sources.yaml` with the five schemes, two parsed documents, and two fixed links from architecture Sections 6.1–6.2.
- `app/corpus/schema.py` with `SchemeRecord`, `DocumentRecord`, `FixedLink`, `FactRow`, `ChunkRecord`, `CorpusMeta`.
- `app/corpus/sources.py` with allowlist host checks.
- `app/gate/schemes.py` with alias matching.

### Verification (already passing)

- `tests/test_sources.py`, `tests/test_schemes.py`.

---

## Phase 2A — Data Fetching

**Status: Done.** Raw HTML under `data/raw/` is the audit source. Do not re-fetch for embedding/Chroma work.

### Deliverables (completed)

- `app/corpus/fetch.py`, seven HTML files, `fetch_manifest.json`.
- Operational notes: Chrome channel for Akamai 403; Silver slug `hdfc-silver-etf-fund-fund`.

### Stop here (historical)

Parsing began only after raw HTML review. That gate has passed.

---

## Phase 2B — Parsing and Extraction

**Status: Done.**

### Deliverables (completed)

- `app/corpus/extract.py`: fact labels, Direct-plan check, `parse_as_of`, fixtures under `tests/fixtures/`.

---

## Phase 2C — Cleaning and Filtering

**Status: Done.**

### Deliverables (completed)

- Keep-list / denylist in `kept_sections`. Performance/NAV/AUM/etc. removed before chunking.

---

## Phase 2D — Chunking

**Status: Done.** Chunking strategy remains correct; no change required for Chroma.

### Chunking strategy (unchanged)

**Scheme pages.** One kept section → one chunk; `chunk_id = {scheme_id}:{section}`; do not merge short TER chunks into a size band.

**General documents.** Heading-aware split, soft 400–1,200 character band, heading repeated on continuations.

**Current artifact.** `data/chunks.parquet`: 46 rows, empty `embedding` lists. These rows are the input to Phase 2E.

### Deliverables (completed)

- `app/corpus/chunk.py` with `ChunkDraft`, `scheme_chunks_from_sections`, `chunk_article`, `chunk_article_html`.
- `app/corpus/ingest.py` currently writes facts + text chunks + meta (`embedding_model: null`). That Parquet write stays as the completed text-cache step; later phases add embedding + Chroma without discarding it prematurely.

---

## Phase 2E — Document Embedding

**Status: Done.** All 46 chunk texts embedded with FastEmbed `BAAI/bge-small-en-v1.5` (384-d); `corpus.meta.json` records the model id. Do not re-embed unless the model id or chunk texts change.

**Goal:** Generate local embeddings for the **existing** chunk texts with FastEmbed `BAAI/bge-small-en-v1.5`. Do not re-chunk.

### Why `bge-small` (not `bge-large`)

The semantic retrieval set is six general-document chunks; scheme attributes use `facts.parquet`. `bge-small-en-v1.5` is fast, local, and already configured. `bge-large` adds latency and memory with no required quality gain on this corpus. Stay on small unless measured retrieval failures appear after Phase 2G.

### Deliverables

- Add `chromadb` is **not** required to finish embedding alone, but Phase 0 config revision for `CHROMA_*` and `chromadb` should land before or with 2F; 2E can land `fastembed` usage first.
- `app/corpus/embed.py`
  - `Embedder` protocol / wrapper around FastEmbed.
  - `embed_documents(texts: list[str]) -> list[list[float]]`.
  - `embed_query(text: str) -> list[float]` (used in 2G; may be stubbed or implemented here).
  - Model id from `Settings.embedding_model` (default `BAAI/bge-small-en-v1.5`).
- Extend ingest orchestration (or a focused `python -m app.corpus.embed_chunks` entry) to:
  - Read chunk texts from existing `data/chunks.parquet` (preferred) or rebuild chunks from `data/raw/` **without** changing chunk ids/text when possible.
  - Write embeddings alongside chunks for the migration window (Parquet column and/or in-memory handoff to 2F).
  - Set `embedding_model` in `corpus.meta.json` to `BAAI/bge-small-en-v1.5`.
- Fixture / unit tests use a fake embedder or precomputed vectors so default CI does not download the model.

### Verification

- Every chunk has a non-empty embedding of consistent dimension for `bge-small-en-v1.5`.
- `corpus.meta.json` records that model id.
- Chunk ids and texts match the pre-embedding `chunks.parquet` (no silent re-chunk).
- `facts.parquet` unchanged.

### Stop here

Do not open Chroma or change the Ask path until Phase 2F.

---

## Phase 2F — ChromaDB Vector Storage

**Status: Done.** Collection `mf_faq_chunks` at `data/chroma_db/` holds 46 chunks in cosine space.

**Goal:** Persist chunk text, embeddings, unique IDs, and source metadata in a local ChromaDB collection. Cosine space. No LangChain.

### Deliverables

- Dependency: `chromadb` in `pyproject.toml`.
- Config: `CHROMA_PATH` (`data/chroma_db`), `CHROMA_COLLECTION` (`mf_faq_chunks`).
- `app/corpus/chroma_store.py`
  - `PersistentClient(path=...)`.
  - Get-or-create collection with cosine space (`hnsw:space: cosine`).
  - `upsert_chunks(...)`: ids = `chunk_id`, documents = `text`, embeddings = vectors, metadatas = `scheme_id`, `doc_id`, `section`, `source_url`, `title`, `as_of` (null-safe as required by the client).
  - Reject upsert when any `source_url` host is `groww.in` or off-allowlist.
  - Atomic-enough publish: upsert into a fresh collection name or clear+upsert in one command, then update `corpus.meta.json` only on success. Keep previous `facts.parquet` / `chunks.parquet` intact on failure.
- Wire ingest (or a `python -m app.corpus.index_chroma` step) to upsert all embedded chunks from Phase 2E.
- `.gitignore` includes `data/chroma_db/`.
- Meta records `chroma_path`, `chroma_collection`, `chunk_count`, `embedding_model`.

### Verification

- Temp-dir Chroma test: upsert N fixture chunks, count == N, get by id returns text + metadata.
- Live/local gate: after upsert, `data/chroma_db/` exists; collection count is 46 (or the current chunk count); spot-check one scheme chunk and one `elss-lock-in` chunk.
- `facts.parquet` still loads five rows. `chunks.parquet` still present until Phase 9 signs off.

### Stop here

Query embedding / retrieval API is Phase 2G.

---

## Phase 2G — Query Embedding and Semantic Retrieval

**Status: Done.** `embed_query`, `search`, `search_question`, and exact getters are in `chroma_store.py` / `embed.py`. Probe questions for ELSS and capital-gains statements pass filtered retrieval. Phase 5 wires these helpers into `app/answer/retrieve.py`.

**Goal:** Embed a user question locally and retrieve general-document chunks from Chroma by cosine similarity with `doc_id` filtering.

### Deliverables

- `embed_query` in `app/corpus/embed.py` (if not finished in 2E).
- Retrieval helpers (in `chroma_store.py` and/or early `store.py` / `retrieve.py`):
  - `search(doc_id, query_vector, top_k, min_score) -> list[ChunkRecord]`.
  - Filter metadata to that `doc_id` only.
  - Convert Chroma distances to cosine similarity; drop below `RETRIEVAL_MIN_SCORE` (default `0.45`).
  - Cap at `RETRIEVAL_TOP_K` (default `4`).
  - Never return scheme chunks for `elss-lock-in` or `capital-gains-statement` queries.
- Exact getters for attribute/objective passages: by `chunk_id` or `(scheme_id, section)` metadata — not ANN.

### Verification

- ELSS-like query returns only `elss-lock-in` chunks.
- Statement-like query returns only `capital-gains-statement` chunks.
- Artificial low scores → empty result.
- PII path (later) must not call embed; for this phase, unit tests simply show retrieval is callable in isolation.

---

## Phase 3 — Corpus Store and Backend Initialization

**Status: Done.** `CorpusStore.load` opens facts + Chroma, validates allowlist/embedding model, and satisfies the Phase 5 `RetrievalStore` protocol. `GET /health` and `GET /api/meta` work without LLM settings.

**Goal:** Load facts + Chroma at startup and serve `/health` and `/api/meta` without an API key.

### Deliverables

- `app/answer/compose.py` with shared public strings and `format_footer`.
- `app/corpus/store.py`
  - `CorpusStore.load(settings) -> CorpusStore`.
  - Holds `facts_by_scheme`, Chroma handle, `citation_urls`, `built_at` from meta.
  - Raises `CorpusMissingError` naming the ingest/index command when facts or Chroma are missing/empty.
  - Raises `CorpusInvalidError` on embedding-model mismatch, off-allowlist fact URLs, or `groww.in` chunk hosts.
- `app/main.py` lifespan loads Settings + CorpusStore; mounts API router.
- `app/api/meta.py` for `GET /api/meta` and health payload as in architecture Section 9.

### Verification

- `tests/test_store.py`, `tests/test_meta_api.py` with a temp Chroma dir and fixture facts. No LLM variables required.

---

## Phase 4 — Privacy and Intent Classification

**Status: Done.** `find_pii`, `classify`, and `fixed_response` cover Section 6.5–6.6 gates and Section 8 copy. Phase 6 wires them into the Ask service.

**Goal:** Decide every non-factual question with local rules and fixed copy before retrieval or a model call.

### Deliverables

- `app/gate/pii.py` — seven rules from architecture Section 6.5.
- `app/gate/intent.py` — ordered intents from Section 6.6, including factual targets.
- `app/answer/compose.py` — `fixed_response` for pii / advisory / comparative / performance / out_of_scope / ambiguous / unsupported.

### Verification

- `tests/test_pii.py`, `tests/test_intent.py`, `tests/test_compose.py` as previously specified.

---

## Phase 5 — Hybrid Retrieval Strategy and Templates

**Status: Done.** `app/answer/retrieve.py` and `app/answer/guard.py` implement Paths A/B/C against the `RetrievalStore` protocol (`SimpleRetrievalStore` for tests). Phase 3’s `CorpusStore` should satisfy the same protocol; Phase 6 wires retrieve → LLM.

**Goal:** Implement the request-path retriever that matches how this corpus actually embeds — exact lookups for scheme attributes, cosine ANN only for the two general documents — plus templates and guards so canonical attributes can be answered without a model.

### Embedding findings that drive this phase

Live index (Phase 2E–2G): FastEmbed `BAAI/bge-small-en-v1.5`, **384** dimensions, Chroma cosine (`similarity = 1 - distance`), 46 chunks.

| Corpus slice | Count | Typical text length | Embedding behavior |
| --- | --- | --- | --- |
| Scheme attribute chunks (`expense_ratio`, `lock_in`, `min_sip`, `riskometer`, …) | 40 | Often **4–10 chars** (e.g. `0.73%`, `None`) | Weak semantic signal. Unfiltered ANN can rank unrelated scheme sections (exit load, category) near general questions at ~0.61–0.71. |
| General documents (`elss-lock-in`, `capital-gains-statement`) | 6 | **~350–600 chars** per heading chunk | Strong matches when filtered by `doc_id` (probe scores ~0.77–0.88). Correct top hit for ELSS / statement questions. |

Implications (do not relax these in `retrieve.py`):

1. **Never** answer `expense_ratio` / `exit_load` / `min_sip` / `riskometer` / `benchmark` / `lock_in` via cosine search over Chroma. Use `facts.parquet`.
2. **Never** run unfiltered ANN for `elss_lock_in` or `statements`. Always `where={"doc_id": ...}` (helpers already in `chroma_store.search` / `search_question`).
3. Scheme passages for the LLM/prompt are loaded by **exact** `chunk_id` or `(scheme_id, section)` — not ANN — so short vectors never compete for ranking.
4. Same model for query and documents (`query_embed` / `passage_embed`). Do not call an embedding API.
5. PII hits must not reach the embedder (enforced by the service later; retrieve APIs assume a cleared question).

### Retrieval strategy (three paths)

Dispatch is by intent target from Phase 4. Every path returns **one** `source_url` (or raises / maps to unsupported). Two URLs → ambiguous, stop before the model.

**Path A — Canonical attribute** (`expense_ratio`, `exit_load`, `min_sip`, `riskometer`, `benchmark`, `lock_in`)

```text
scheme_id + attribute
        │
        ├─► facts_by_scheme[scheme_id]     # deterministic value, as_of, citation
        └─► Chroma get_chunk_by_id
              "{scheme_id}:{section}"      # exact passage only; no embed_query
```

- Value and citation come from the fact row.
- Passage is optional grounding for the LLM; template fallback uses the fact row alone if the chunk is missing or the model/guard fails.
- Scheme lock-in (`lock_in` with a named in-scope scheme) stays on this path — **not** ELSS semantic search. Mid Cap lock-in is “no lock-in” from the fact row; “What is the ELSS lock-in?” is Path C.

**Path B — Objective** (`objective`)

```text
scheme_id
        │
        ├─► fact row.category (+ display_name, source_url, as_of)
        └─► Chroma get_chunk_by_scheme_section(scheme_id, "objective")
              # or chunk_id "{scheme_id}:objective"
```

- No query embedding. Category line + objective passage share one AMC URL.

**Path C — General document** (`elss_lock_in` → `doc_id=elss-lock-in`, `statements` → `doc_id=capital-gains-statement`)

```text
question + doc_id
        │
        ├─► FastEmbed embed_query(question)     # local, 384-d
        └─► Chroma search(doc_id, vector,
              top_k=RETRIEVAL_TOP_K,             # default 4
              min_score=RETRIEVAL_MIN_SCORE)     # default 0.45
```

- Metadata filter requires that `doc_id`; drop any row that still has a `scheme_id`.
- Convert Chroma distance → cosine similarity; discard below threshold.
- Empty result → `unsupported`. **Do not** widen to scheme chunks or the other general doc.
- Citation URL is the document’s allowlisted source URL (same for all chunks of that `doc_id`).

### Deliverables

- `app/answer/retrieve.py`
  - `RetrievalResult` (or equivalent): target, scheme_id / doc_id, fact fields used, passages (`list[ChunkRecord]`), `source_url`, `as_of`, `title`.
  - `retrieve_attribute(store, scheme_id, attribute)` — Path A.
  - `retrieve_objective(store, scheme_id)` — Path B.
  - `retrieve_general(store, question, doc_id)` — Path C via store embedder + `search_question` / `search`.
  - Shared `source_url` check: fact row URL and chunk URL must match and stay on the allowlist; mismatch → `SourceConflict` → unsupported.
  - No NumPy / Parquet vector scan. No Groww URLs as citations.
- `app/answer/guard.py` — number guard, sentence guard, URL-in-body check, `template_sentence` for present fact-row attributes (architecture §6.10).
- Canonical attribute answers composable without a model (template path).

### Verification

- `tests/test_guard.py` — number/sentence/URL guards; template shape.
- `tests/test_retrieve.py`
  - Attribute isolation: Mid Cap expense ratio never pulls another scheme’s figure or an ELSS chunk.
  - Lock-in vs ELSS: named scheme → Path A / fact row; bare ELSS question → Path C / `elss-lock-in` only.
  - Objective: exact objective chunk for that `scheme_id` only.
  - General: filtered hits only for the requested `doc_id`; artificial low scores → empty / unsupported.
  - Fake embedder + temp Chroma (or stubbed collection); no network.

### Stop here

Do not call Groq or assemble the Ask response yet. Phase 6 wires retrieve → prompt → LLM → guards → public body.

---

## Phase 6 — LLM Integration and Answer Service

**Status: Done.** Groq client (`openai/gpt-oss-120b`), compact prompts, and `answer_question` wire Phase 5 retrieval through guards with template / unsupported fallbacks. Phase 7 exposes `POST /api/ask`.

**Goal:** Phrase factual answers from the Phase 5 retrieval payload; fall back to templates / fixed refusals without showing raw model text.

### Deliverables (completed)

- `app/answer/prompt.py`, `app/answer/llm.py`, `app/answer/service.py` per architecture Sections 6.8–6.10.
- Service order: PII → schemes → intent → fixed bodies → **Phase 5 retrieve** → model → guards → citation owned by server.
- On canonical attributes, guard failure or missing LLM uses `template_sentence` from the fact row. On general docs, guard failure or empty sentences → `unsupported` (no second model call).
- Token-aware defaults for Groq limits (30 RPM / 1K RPD / 8K TPM / 200K TPD): compact system prompt, clipped passages (≤500 chars each, ≤1000 total), adaptive `max_tokens` (120 attributes / 180 objective / 220 general, capped by `LLM_MAX_TOKENS`).

### Verification (passing)

- `tests/test_service.py` with `FakeLLMClient` and fake embedder.
- `tests/test_llm.py` with `httpx.MockTransport`.

---

## Phase 7 — Ask API

**Status: Done.** `POST /api/ask` maps validation / model / corpus errors to 422 / 502 / 503 and logs architecture §13 fields without question text.

**Goal:** Expose `POST /api/ask` with validation, status codes, and log fields from architecture Sections 9 and 13.

### Deliverables

- `app/api/ask.py` — 422 / 200 / 502 / 503 behavior; no question text in logs; PII line is `intent=pii` + `request_id` (+ latency).

### Verification

- `tests/test_ask_api.py` with TestClient, fixture store, FakeLLMClient.

---

## Phase 8 — Frontend

**Status: Done (threaded redesign).** Server-rendered FAQ page from Stitch thread designs: sticky composer, in-memory multi-turn thread, clear conversation, idle scheme panel + example cards; still no `localStorage` / `sessionStorage`.

**Goal:** One server-rendered page with disclaimer, examples, and in-memory-only results.

### Deliverables

- `app/web/routes.py`, `templates/index.html`, `static/app.js`, `static/styles.css` per architecture Section 11.

### Verification

- `tests/test_web.py`; browser checks deferred to Phase 9.

---

## Phase 9 — End-to-End Verification

**Status: Done.** Chroma signed off (46 chunks, `BAAI/bge-small-en-v1.5`), live API/browser product cases passed, `README.md` written. Live Groq path uses `reasoning_effort=low` for gpt-oss; sentence guard splits joined multi-sentence array items.

**Goal:** Confirm Chroma migration, product promises, and docs.

### Steps (completed)

1. Confirm artifacts without unnecessary rebuild:
   - Reused existing `data/facts.parquet` and embedded/Chroma index from 2E–2F (no re-fetch/re-parse/re-chunk).
   - Confirmed `corpus.meta.json` records `BAAI/bge-small-en-v1.5` and collection `mf_faq_chunks`.
   - Confirmed collection count matches chunk count (46); filtered cosine retrieval for ELSS and statements passes.
   - Kept `chunks.parquet` as an optional audit mirror; documented in `README.md`.
2. Start the app:
   ```bash
   uvicorn app.main:app --reload
   ```
   With facts or Chroma missing, startup prints the rebuild command and refuses to serve.
3. API checks (same product cases as before): Mid Cap expense ratio, scheme lock-in, ELSS lock-in, capital-gains statement, refusals, performance → factsheet only.
4. Browser checks: disclaimer, examples, citation, footer, threaded layout (`max-width: 820px`), no `localStorage`.
5. Write `README.md` (setup, AMC/schemes, hybrid facts+Chroma architecture, limitations, disclaimer).
6. Offline suite:
   ```bash
   pytest
   ruff check app tests
   ```

---

## Definition of Done

The project is complete when all of the following hold:

- A user can ask a factual scheme question and receive at most three sentences, one official citation, the last-updated footer, and the disclaimer.
- Advice, comparisons, other AMCs, ambiguous schemes, and unsupported topics receive the fixed refusal and the SEBI education link.
- A performance question receives the HDFC factsheet link and no return figure.
- A question containing PAN, Aadhaar, a phone number, an email address, an OTP, or an account or folio reference is refused without being embedded, sent to the model, or written to the log.
- The five Groww URLs exist only as registry keys. They are not fetched, chunked, or returned as citations.
- The request path does not fetch the web. Ingest/index/refresh are separate offline commands (including the GitHub Actions corpus-refresh workflow).
- Canonical attributes come from `facts.parquet`; semantic retrieval for general docs uses ChromaDB cosine search; embeddings are produced locally with FastEmbed `bge-small-en-v1.5`.
- No LangChain (or equivalent) and no manual NumPy Parquet vector search on the request path.
- Canonical attribute answers still succeed from the fact row when the model is unconfigured or ungrounded.
- `pytest` and `ruff check app tests` pass with no network access to HDFC, AMFI, SEBI, or Groq.
- Live verification in Phase 9 has been run against the current allowlist and Chroma index.
