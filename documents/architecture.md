# Architecture

Facts-only mutual fund FAQ assistant. A closed corpus of official pages answers a closed set of scheme questions. The server decides what may be answered, retrieves the source text, and attaches the citation. A language model only phrases a factual answer from that text.

This document is the build contract for the system described in [problemStatement.md](./problemStatement.md).

## 1. Goals and constraints

The application must:

- Answer factual questions about five HDFC Mutual Fund Direct Growth schemes, using Groww as the product context.
- Ground every factual answer in one official public source.
- Refuse advice, comparisons, and return calculations.
- Keep each factual answer to at most three sentences, with exactly one citation and the footer `Last updated from sources: <date>`.
- Show the disclaimer `Facts-only. No investment advice.`
- Reject questions that contain PAN, Aadhaar, account numbers, OTPs, email addresses, or phone numbers, without storing or forwarding them.

Constraints that shape the design:

| Fact | Implication |
| --- | --- |
| The brief names five Groww scheme URLs as the corpus source | Those URLs are fetched, chunked, and cited for scheme facts. Section 3 is the source policy. |
| Groww pages mix facts with return calculators and peer ranks | Ingest keeps labeled facts (including snapshot NAV/AUM) and holdings/sectors; return charts, ranks, and calculators stay denylisted. The performance path never quotes return figures. |
| None of the five schemes is an ELSS fund | “What is the ELSS lock-in?” is a general SEBI fact. “What is the lock-in of HDFC Mid Cap Fund?” is a scheme fact and the answer is that the scheme has no lock-in. |
| Expense ratio, exit load, and minimum SIP differ by scheme, and Direct differs from Regular | The corpus contains the Direct plan only. Silver ETF FoF’s exit load window is 15 days; the equity schemes use one year. Each scheme has its own row. |
| A performance question must not quote returns | Returns / CAGR / XIRR / ranks → fixed copy citing the named scheme’s Groww page (or SEBI education if no scheme). Snapshot NAV is a separate factual attribute. |
| Every answer has exactly one citation | One request is allowed to use chunks from only one URL. The server sets that URL. The model cannot add a link. |
| The corpus is a handful of pages, not a document library | Ingest offline into a local facts table and a local ChromaDB collection. The request path does not fetch the web. |
| Personal identifiers must not be collected, stored, or processed | A local pattern check runs before logging, embedding, retrieval, and the model call. A hit skips every later stage. |

## 2. Design principle

The server owns the decision. The model owns the wording.

```text
question
  → privacy check
  → intent
  → one source
  → short wording
  → number and sentence guard
  → citation and footer attached by the server
```

Retrieval is limited to an allowlist. Generation may use only the text the retriever returned. Display fields that the product promises — the citation URL, the last-updated date, the disclaimer, and the refusal copy — are written by the server.

A canonical attribute question (expense ratio, exit load, minimum SIP, riskometer, benchmark, lock-in, NAV, AUM, fund manager, inception) is answered from a fact row extracted at ingest. Holdings, sector allocation, and objective use exact Chroma section chunks. Vector search is reserved for the two longer official documents: the ELSS lock-in page and the capital-gains statement page. All paths still pass the same guards.

## 3. Source policy

The five Groww scheme URLs are both the registry keys and the citable scheme corpus. SEBI and AMFI cover two general topics.

| Role | What is allowed | What happens to the page |
| --- | --- | --- |
| Scheme facts | The five Groww Direct Growth URLs | Fetched (prefer `__NEXT_DATA__` / `mfServerSideData`), reduced to kept sections, and cited. |
| General facts | One SEBI ELSS page and one AMFI statement page | Fetched, chunked, and cited for those two topics. |
| Performance citation | The matched scheme’s Groww URL when a scheme was named | Not parsed for returns. Fixed copy only; no return figures. |
| Refusal pointer | One SEBI investor-education page | Stored as a URL. It is the citation for every refusal. |

Pages that stay out of the allowlist include Value Research, Moneycontrol, ET Money, fund blogs, HDFC AMC scheme pages (scheme facts come from Groww for this project), Regular-plan pages, and monthly factsheet PDFs.

`data/sources.yaml` is the allowlist. Ingest rejects a URL that is not in that file. The API rejects a citation that is not in that file. Scheme `source_url` must equal `groww_url`.

## 4. System context

```mermaid
flowchart LR
    User[User] --> Web[Web UI]
    Web --> API[Ask API]
    API --> Gate[Privacy and intent gate]
    Gate --> Facts[Fact table]
    Gate --> Chroma[ChromaDB chunks]
    Gate --> LLM[LLM provider]
    Ingest[Ingestion job] --> FactsCache[(facts.parquet)]
    Ingest --> ChromaDir[(data/chroma_db)]
    FactsCache --> Facts
    ChromaDir --> Chroma
    Groww[Groww scheme pages] --> Ingest
    Official[SEBI and AMFI pages] --> Ingest
```

Runtime pieces:

- **Web UI** is a threaded conversation desk: sticky composer, in-memory turn history for the session, clear conversation, and per-turn answer / refusal / error panels.
- **Ask API** validates the question, runs the gate, retrieves one source, and returns a stable response.
- **Fact table** (`facts.parquet`) holds one row per scheme for the six canonical attributes. Loaded with Polars for deterministic lookups.
- **ChromaDB** holds text chunks, embeddings, unique chunk IDs, and source metadata. Semantic retrieval uses cosine similarity via a local `PersistentClient`.
- **LLM provider** is Groq, called through its OpenAI-compatible chat API (`https://api.groq.com/openai/v1`). The default model is `openai/gpt-oss-120b`. The base URL and model name come from environment variables.
- **Ingestion job** runs when the cache is missing. It is not on the request path.

There is no account and no server-side chat history. The browser keeps the current session thread in memory only (no `localStorage`). There is no application database beyond the local facts Parquet file and the Chroma persistence directory. Each `/api/ask` call remains stateless.

LangChain and similar orchestration frameworks are not used. The stack stays FastAPI + Polars + FastEmbed + ChromaDB + an OpenAI-compatible HTTP client.

## 5. Runtime stack

| Layer | Choice | Why |
| --- | --- | --- |
| Language | Python 3.12 | Ingest, API, and the page run in one process. |
| API | FastAPI | Typed request and response models. |
| Structured facts | Parquet via Polars | Exact scheme attributes reload in milliseconds without approximate search. |
| Vector store | ChromaDB `PersistentClient` at `data/chroma_db/` | Stores chunk text, embeddings, IDs, and metadata. Cosine space. No separate DB service. |
| Embeddings | `BAAI/bge-small-en-v1.5` through FastEmbed | Runs locally. A question is not sent to an embedding API. Sufficient for this corpus size (see Section 5.1). |
| Similarity | Cosine similarity inside ChromaDB | Collection configured with cosine space (`hnsw:space = cosine`). |
| HTTP server | Uvicorn | Local development and a single-process deploy. |
| Page fetch | `httpx` during ingest | Downloads the allowlisted HTML once. |
| HTML extract | Trafilatura, with a BeautifulSoup fallback for labeled fact rows | Drops navigation and keeps the section text. |
| UI | Server-rendered page plus a small client script | One deployable app. The form posts to the API. |
| LLM | Groq via OpenAI-compatible Chat Completions, JSON object response | Structured output keeps the sentence list parseable. |
| Config | Environment variables, `.env` locally | Model name, API key, and paths stay out of code. |

### 5.1 Embedding model: `bge-small`, not `bge-large`

**Decision: keep `BAAI/bge-small-en-v1.5`.** Do not switch to `bge-large-en-v1.5`.

| Criterion | This project | Implication |
| --- | --- | --- |
| Semantic corpus size | Six general-document chunks after ingest; scheme attributes use the fact table, not ANN search | Ranking noise from a small model is negligible. |
| Domain | Short English FAQ prose (ELSS lock-in, statement download) | Small BGE already separates these topics. |
| Latency / footprint | Local FastEmbed on the request path for query embedding | Small is faster and lighter; large adds cost with no product requirement. |
| Consistency | Existing config, meta, and plan already pin small | Changing mid-build would force a full re-embed for no gain. |

`bge-large` would only be reconsidered if the semantic corpus grew by orders of magnitude or retrieval quality tests failed at the configured `RETRIEVAL_MIN_SCORE`. Neither applies here.

## 6. Logical components

```text
app/
  main.py                 # load facts + Chroma, mount routes, refuse to start if cache is missing
  config.py               # settings
  api/
    ask.py                # POST /api/ask
    meta.py               # GET /api/meta
  corpus/
    sources.py            # load data/sources.yaml and reject unknown URLs
    fetch.py              # allowlisted HTML → data/raw/
    extract.py            # labeled fact rows and kept sections
    chunk.py              # scheme sections + heading-aware article chunks
    embed.py              # FastEmbed wrapper (document + query)
    chroma_store.py       # PersistentClient upsert / query / metadata filters
    ingest.py             # orchestrate facts.parquet + chunks.parquet
    refresh.py            # scheduled fetch → facts; embed/index when holdings change
    store.py              # load facts, open Chroma, scheme lookup, semantic search
    schema.py             # scheme, fact, and chunk models
  gate/
    pii.py                # local identifier patterns
    intent.py             # ordered intent rules
    schemes.py            # alias match against the five schemes
  answer/
    retrieve.py           # fact row or one-source chunks
    prompt.py             # system prompt and source payload
    llm.py                # provider client, timeout, one retry
    guard.py              # sentence count, allowlisted URL, number check
    compose.py            # citation, footer, disclaimer, fallbacks
    service.py            # gate → retrieve → phrase → guard
  web/
    templates/
    static/
data/
  sources.yaml            # committed allowlist
  facts.parquet           # built by ingest/refresh; gitignored locally, force-committed by Actions
  chunks.parquet          # text + embeddings audit mirror; same commit policy as facts
  chroma_db/              # Chroma PersistentClient directory; force-committed by Actions on refresh
  corpus.meta.json        # row counts, embedding model, chroma ids, optional refresh audit stamps
  raw/                    # fetched HTML audit copies (always gitignored)
```

### 6.1 Scheme registry

Five schemes. The Groww URL is both the registry key from the brief and the citable scheme source.

| `scheme_id` | Display name | Groww URL (fetch + cite) |
| --- | --- | --- |
| `hdfc-mid-cap` | HDFC Mid Cap Fund Direct Growth | `https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth` |
| `hdfc-small-cap` | HDFC Small Cap Fund Direct Growth | `https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth` |
| `hdfc-large-cap` | HDFC Large Cap Fund Direct Growth | `https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth` |
| `hdfc-silver-etf-fof` | HDFC Silver ETF FoF Direct Growth | `https://groww.in/mutual-funds/hdfc-silver-etf-fof-direct-growth` |
| `hdfc-multi-cap` | HDFC Multi Cap Fund Direct Growth | `https://groww.in/mutual-funds/hdfc-multi-cap-fund-direct-growth` |

Aliases are matched case-insensitively after collapsing spaces and hyphens:

| Scheme | Aliases that select it |
| --- | --- |
| `hdfc-mid-cap` | `mid cap`, `midcap`. A match also requires that `small`, `large`, and `multi` are absent. |
| `hdfc-small-cap` | `small cap`, `smallcap` |
| `hdfc-large-cap` | `large cap`, `largecap` |
| `hdfc-silver-etf-fof` | `silver` |
| `hdfc-multi-cap` | `multi cap`, `multicap` |

`HDFC` alone matches no scheme. Two alias hits on one question make the scheme ambiguous.

### 6.2 General sources and fixed links

| `doc_id` / link | Use | URL |
| --- | --- | --- |
| `elss-lock-in` | General ELSS lock-in question, when no in-scope scheme was named | `https://investor.sebi.gov.in/elss.html` |
| `capital-gains-statement` | How to download a capital-gains statement or account statement | `https://www.mutualfundssahihai.com/en/how-get-capital-gain-statement-mutual-funds` |
| `refusal-education` | Citation for every refusal (and performance when no scheme was named) | `https://investor.sebi.gov.in/understanding_mf.html` |

Performance questions cite the matched scheme’s Groww URL when a scheme was named. `mutualfundssahihai.com` is AMFI’s investor-awareness site for capital-gains statements.

### 6.3 Ingestion

`corpus/ingest.py` runs as `python -m app.corpus.ingest`. Fetch, parse, clean, and chunk are separate earlier stages; embedding and Chroma upsert are later stages in the same offline job family.

**Scheduled refresh** uses `python -m app.corpus.refresh` (see §6.3.1). The ask path still never fetches the web.

1. Load `data/sources.yaml`. Refuse to run if a scheme is missing Groww `source_url` / `groww_url`, or if they disagree.
2. Fetch each citable HTML page with a 20-second timeout. Save the raw body under `data/raw/` for audit. That directory is gitignored.
3. For each Groww scheme page, extract facts from `__NEXT_DATA__` / `mfServerSideData` when present (section 7). Read the Direct plan only.
4. Drop return calculators, ranks, tax-advice chrome, and peer-comparison blocks. Keep NAV / AUM / managers / holdings / sectors as facts or chunks.
5. Keep the sections listed below, in this order, and store each kept section as its own chunk on the scheme’s Groww URL:
   - expense ratio or TER
   - exit load
   - minimum SIP and minimum additional purchase
   - riskometer
   - benchmark
   - lock-in
   - category or scheme type
   - investment objective
6. For the two general documents, extract the main article and split it on headings. A chunk is 400 to 1,200 characters when content allows. A heading and its first paragraph stay in the same chunk.
7. Write `data/facts.parquet` (and, during the migration window, a text-only `data/chunks.parquet` without relying on it for request-path search).
8. Embed every chunk with FastEmbed `BAAI/bge-small-en-v1.5`.
9. Upsert into ChromaDB: unique `chunk_id`, document `text`, embedding vector, and metadata (`scheme_id`, `doc_id`, `section`, `source_url`, `title`, `as_of`). Collection uses cosine space.
10. Set `as_of` to the latest date printed in the kept text. If the kept text has no date, use the fetch date. Format stored is ISO `YYYY-MM-DD`.
11. Write `data/corpus.meta.json` with fact/chunk counts, embedding model id, Chroma path, and collection name. Publish meta after a successful Chroma upsert.

Ingest exits non-zero, and writes nothing durable for facts or Chroma, when any scheme is missing one of: expense ratio, exit load, minimum SIP, riskometer, benchmark, lock-in. A page that says lock-in is `NA` stores `None`. That is a present value. A page whose labels are missing from the static HTML fails the same way. The ingest command can be re-run with `--render` to load those pages through Playwright. Rendering stays inside the ingest job.

**Reuse of completed work.** Phases 2A–2D already produced `data/raw/*.html`, `data/facts.parquet`, and `data/chunks.parquet` (46 chunks: 40 scheme + 6 general; embeddings empty). Later embedding and Chroma stages must read those existing chunks and must not re-fetch or re-parse unless the allowlist or HTML changes. Keep `chunks.parquet` on disk until Chroma upsert and retrieval are verified; only then may the Parquet chunk mirror become optional.

The API refuses to start when `facts.parquet` is missing or the Chroma collection is empty / unreadable, and prints the ingest command.

### 6.3.1 Scheduled corpus refresh (GitHub Actions)

NAV, AUM, and similar figures remain **ingest snapshots**, not request-time market data. Freshness comes from an offline job:

| Cadence | Clock | Mode | Behaviour |
| --- | --- | --- | --- |
| Weekdays | 19:00 IST (`30 13 * * 1-5` UTC) | `daily` | Re-fetch allowlisted HTML → rebuild fact rows. If chunk **texts** are unchanged and embeddings already exist, **skip** embed + Chroma and only rewrite `facts.parquet` + refresh stamps in `corpus.meta.json`. If holdings/objective/document text changed, re-embed and reindex. |
| Sundays | 19:00 IST (`30 13 * * 0` UTC) | `weekly` | Same fetch + facts path, then **always** re-embed and republish Chroma (forced holdings/document pass). |

Workflow: `.github/workflows/corpus-refresh.yml` (`workflow_dispatch` also accepts `daily` / `weekly`). On success it force-adds `data/facts.parquet`, `data/chunks.parquet`, `data/corpus.meta.json`, and `data/chroma_db/` and commits them. `data/raw/` stays gitignored.

`corpus.meta.json` may record optional audit fields: `last_facts_refresh_at`, `last_chunks_reindex_at`, `last_refresh_mode`, `refresh_skipped_embed`. Restart the API after a successful refresh so it reloads Parquet/Chroma.

Local equivalents:

```bash
python -m app.corpus.refresh --mode daily
python -m app.corpus.refresh --mode weekly
```

### 6.4 Store

On startup, load `facts.parquet` and open ChromaDB at `CHROMA_PATH`. Check that `corpus.meta.json` records the same embedding model the process is configured to use. Build:

- A map from `scheme_id` to its fact row.
- A Chroma collection handle for cosine queries and metadata filters.
- The allowlisted citation URLs.

Startup fails if a fact row’s `source_url` is not on the allowlist, if any stored chunk host is `groww.in`, or if the embedding model id does not match.

Semantic search filters by `doc_id` metadata, queries with the embedded question vector, applies `RETRIEVAL_TOP_K` and `RETRIEVAL_MIN_SCORE`, and never widens to scheme pages for general topics. Attribute / objective passages are loaded by exact `chunk_id` or by `(scheme_id, section)` metadata — not by ANN ranking.

### 6.5 Privacy gate

`gate/pii.py` runs on the raw question before the question is logged, embedded, or sent anywhere.

A question is personal-identifier content when any of these match:

| Pattern | Rule |
| --- | --- |
| PAN | Five letters, four digits, one letter, as a whole token. |
| Aadhaar | Twelve digits, with optional single spaces or hyphens between groups of four. |
| Phone | Optional `+91`, then a ten-digit number starting with 6, 7, 8, or 9. |
| Email | A token containing `@` and a dot in the domain. |
| OTP | The word `otp` or the phrase `one time password`. |
| Account or folio | The phrase `account number`, `folio`, or `folio number`. |
| Named identifier | The words `aadhaar`, `aadhar`, `pan card`, or `permanent account number`. |

On a hit, the service returns the PII refusal in section 8. It does not call the embedder or the model. The access log records `intent=pii` and the request id. The question text is not written to the log, the cache, or the error report.

### 6.6 Intent gate

Rules run in this order. The first match wins. A question that mixes a factual attribute with advice or performance follows the earlier, stricter rule, so one answer cannot contain both an expense ratio and a return.

| Order | Intent | A match looks like | Result |
| --- | --- | --- | --- |
| 1 | `pii` | Section 6.5 | Refusal. Stop. |
| 2 | `advisory` | `should i`, `shall i`, `recommend`, `suggest`, `worth buying`, `good time`, `where should i put`, `can i invest` | Refusal. |
| 3 | `comparative` | `which fund`, `which is better`, `which scheme`, `vs`, `versus`, `compare`, `better than` | Refusal. |
| 4 | `performance` | `return`, `cagr`, `xirr`, `rank`, `ranking`, `calculator`, `how much will`, `would have become`, `performance` | Fixed reply citing the named scheme’s Groww page (no return figures). Bare `nav` is factual, not performance. |
| 5 | `out_of_scope` | Another AMC or product name: `sbi`, `axis`, `icici`, `nippon`, `parag parikh`, `motilal`, `zerodha`, `stock`, `share price`, `crypto`, `insurance` | Refusal. |
| 6 | `ambiguous` | Two in-scope scheme aliases, or a canonical attribute with no scheme and no general topic | Refusal that names the five schemes. |
| 7 | `factual` | One canonical attribute plus one scheme, or a general ELSS question, or a statement-download question | Retrieve. |
| 8 | `unsupported` | Anything else (including tax planning advice) | Refusal that lists the supported questions. |

Supported factual targets:

| Target id | Question it covers | Source |
| --- | --- | --- |
| `expense_ratio` | Expense ratio, TER, total expense ratio | That scheme’s fact row |
| `exit_load` | Exit load | That scheme’s fact row |
| `min_sip` | Minimum SIP, minimum investment, minimum lumpsum | That scheme’s fact row |
| `riskometer` | Riskometer, risk level | That scheme’s fact row |
| `benchmark` | Benchmark, benchmark index | That scheme’s fact row |
| `lock_in` | Lock-in of a named in-scope scheme | That scheme’s fact row |
| `category` | Scheme category, fund category | That scheme’s fact row + `category` chunk |
| `objective` | Investment objective, what the scheme invests in, trying to achieve | That scheme’s objective chunk |
| `elss_lock_in` | ELSS lock-in when no in-scope scheme was named | `elss-lock-in` chunks |
| `statements` | Capital-gains statement, account statement, CAS download | `capital-gains-statement` chunks |

“Lock-in of HDFC Mid Cap” matches `lock_in`, not `elss_lock_in`, because a scheme was named.

### 6.7 Retrieval

Canonical attribute (`expense_ratio`, `exit_load`, `min_sip`, `riskometer`, `benchmark`, `lock_in`):

- Load that scheme’s fact row from `facts.parquet`.
- Load the matching passage from Chroma by `chunk_id` `{scheme_id}:{section}` (or equivalent metadata filter).
- The prompt receives that row and the one chunk for the same attribute.
- Both already share one `source_url`.

Objective:

- The prompt receives the category line from the fact row and the investment-objective chunk for that scheme from Chroma.

General document (`elss_lock_in`, `statements`):

- Embed the question with the same FastEmbed model.
- Query Chroma with cosine similarity, filtered to that `doc_id`, `n_results = RETRIEVAL_TOP_K`.
- Keep results with similarity of at least `RETRIEVAL_MIN_SCORE` (default `0.45`). Chroma returns distances; convert so the threshold is applied on cosine similarity.
- If none qualify, return `unsupported`. Do not widen the search to scheme pages.
- The prompt receives those chunks and no others.

The prompt for a request contains one `source_url`. Retrieval that would need two URLs is `ambiguous` and stops before the model call.

### 6.8 Prompt and model

One chat call, and only on the factual path. Temperature `0`. Timeout 20 seconds. One retry on HTTP 429 or 5xx. Response format is a JSON object.

System instructions:

- Write a facts-only answer from the supplied source.
- Return JSON of the form `{"sentences": ["..."]}` with one, two, or three sentences.
- Use only figures, dates, and names that appear in the source.
- Leave the sentences empty when the source does not contain the answer.
- Do not recommend, compare schemes, estimate a return, or describe a scheme as suitable.
- Do not include a URL, a citation, or a last-updated line.

User payload:

```json
{
  "question": "What is the exit load of HDFC Small Cap Fund Direct Growth?",
  "source": {
    "scheme": "HDFC Small Cap Fund Direct Growth",
    "attribute": "exit_load",
    "value": "1% if units are redeemed within 1 year from allotment. No exit load after 1 year.",
    "passage": "In respect of each purchase / switch-in of Units, an Exit Load of 1.00% is payable if Units are redeemed / switched out within 1 year from the date of allotment."
  }
}
```

`recommend` is the wrong verb for this product. The client module is `answer/llm.py`.

If JSON parsing fails, retry once with a repair prompt that includes the parser error. A second failure uses the fallback in section 6.10. It does not show the raw model text.

### 6.9 Response assembly

`answer/service.py` builds every successful and refused body in the same shape.

1. Run the privacy gate and the intent gate.
2. On a refusal or a performance response, use the fixed copy in section 8. Attach the fixed citation for that path.
3. On a factual path, retrieve one source.
4. **Template-first (Path A).** When the target is a canonical attribute with a fact-row value, build the answer from `template_sentence` and skip the model entirely — even if `LLM_API_KEY` is configured. This covers expense ratio, NAV, category, and the other structured attributes.
5. **Model path (Path B / Path C).** For objective, holdings, sector allocation, and general-document questions, call the model, then run the guard in section 6.10.
6. Join the surviving sentences with a space. That string is `text`.
7. Set `citation.url` from the source row. Set `citation.label` from the source title.
8. Set `footer` to `Last updated from sources: ` plus `as_of` rendered as `30 November 2026`.
9. Set `disclaimer` to `Facts-only. No investment advice.`

The model output is discarded when the guard fails. The user never sees a sentence the guard rejected. When Groq returns a `usage` object, prompt / completion / total token counts are recorded on the ask access log only (never with the question or completion text).

### 6.10 Guards

**Sentence guard.** The JSON array must contain one to three items. Each item must be a single sentence. Empty strings are dropped. A fourth sentence is dropped rather than shown.

**URL guard.** The joined text must contain no `http`, `www.`, `.com`, `.in`, or `.org` token. The response citation must be equal to the source URL chosen before the model call, and that URL must be on the allowlist.

**Policy guard.** Generated answers must not introduce investment-advice or scheme-comparison phrasing (`should invest`, `recommend`, `better than`, and similar). The intent gate already refuses many of these in the question; this check catches the model inventing them.

**Label grounding.** If the answer asserts a discrete riskometer-style label (`Very High`, `Low`, …), that same label must appear as a whole phrase in the retrieved SOURCE text.

**Number guard.** Every number in the joined text must appear in the **relevant** source texts for this request.

- Match digit sequences with optional currency (`₹`, `Rs`, `INR`), grouping commas (Western or Indian), an optional decimal part, and an optional percent sign. Unicode digits and common punctuation variants are normalized before compare.
- Compare numerically, so `1%` equals `1.00%` and `100` equals `100.00`.
- Path A (canonical attribute): numbers may come from the fact-row fields for that attribute and from any attached passage.
- Path B / Path C: numbers may come only from retrieved passages and the section `value` / category text — not from unrelated fact-row fields (so a holdings answer cannot reuse the scheme TER or NAV).
- A number that appears only on a different scheme is rejected.
- Words (“three years”) are not treated as numbers. The prompt tells the model to copy figures as digits.

These guards verify numbers, URL tokens, advice/compare phrases, and discrete risk labels. They do **not** guarantee full semantic faithfulness, completeness, or resistance to every prompt-injection wording. See [evals.md](./evals.md) §9.

A guard failure on a canonical attribute uses the template sentence for that attribute, built only from the fact row (Path A is template-first and normally skips the model). A guard failure on Path B / Path C, or an empty sentence list, returns the `unsupported` refusal. The template path does not call the model again.

Template for a present fact:

```text
{display_name}: {attribute_label} is {value}.
```

Example shape, with the value taken from the fact row at request time:

```text
HDFC Mid Cap Fund Direct Growth: the total expense ratio is 0.73%.
```

The template is one sentence, so it passes the sentence guard. It cites the scheme’s Groww `source_url`.

## 7. Canonical fact row

One row per scheme. Values are extracted at ingest. This document does not freeze today’s expense ratios, because those figures change and the cache is the authority.

| Field | Type | Source | Notes |
| --- | --- | --- | --- |
| `scheme_id` | string | registry | One of the five ids. |
| `display_name` | string | registry | Direct Growth name from the brief. |
| `groww_url` | string | registry | Stored so the registry can be audited. Absent from API responses. |
| `source_url` | string | Groww Direct Growth page | The citation for scheme facts (equals `groww_url`). |
| `plan` | string | page | Must be `direct`. Ingest fails on a Regular page. |
| `option` | string | page | `growth`. |
| `category` | string | page | Example shape: open-ended equity scheme investing in mid-cap stocks. |
| `expense_ratio` | string | TER / expense ratio label | Direct-plan figure, stored as printed. |
| `exit_load` | string | Exit load section | Full condition, including the window. |
| `min_sip_inr` | int | Minimum SIP label | Rupee amount. |
| `min_lumpsum_inr` | int or null | Minimum first investment | Null when the page does not label it. |
| `riskometer` | string | Riskometer label | Example shape: `Very High`. |
| `benchmark` | string | Benchmark label | Index name as printed. |
| `lock_in` | string | Lock-in label | `None` when the page says NA. |
| `objective` | string | Investment objective | Truncated to 600 characters. Sentences containing `return` or `%` are removed. |
| `as_of` | date | latest date in kept text, else fetch date | Printed in the footer. |
| `fetched_on` | date | ingest clock | Audit only. |

Chunk record (logical model; persisted primarily in ChromaDB):

| Field | Type | Notes |
| --- | --- | --- |
| `chunk_id` | string | Unique id: `scheme_id` or `doc_id`, plus the section slug. Chroma document id. |
| `scheme_id` | string or null | Null for the two general documents. Stored as metadata. |
| `doc_id` | string or null | Set for general documents. Stored as metadata. |
| `section` | string | `exit_load`, `objective`, `elss`, `statements`, and so on. Metadata. |
| `source_url` | string | Allowlisted. Metadata. |
| `title` | string | Citation label. Metadata. |
| `text` | string | Kept section only. Chroma document body. |
| `as_of` | date | Same rule as the fact row. Metadata (ISO string). |
| `embedding` | float array | `bge-small-en-v1.5`. Stored by Chroma; not required in `facts.parquet`. |

During the Chroma migration, `data/chunks.parquet` may still hold the text fields (and an empty embedding column from Phase 2E). After Chroma upsert is verified, request-path retrieval reads Chroma, not Parquet embeddings. Do not implement manual NumPy cosine search over Parquet vectors.

Chroma collection contract:

| Item | Value |
| --- | --- |
| Client | `chromadb.PersistentClient(path=CHROMA_PATH)` |
| Default path | `data/chroma_db/` |
| Collection name | `mf_faq_chunks` (configurable via `CHROMA_COLLECTION`) |
| Distance / space | Cosine (`hnsw:space: cosine`) |
| Ids | `chunk_id` |
| Documents | chunk `text` |
| Embeddings | FastEmbed vectors for `BAAI/bge-small-en-v1.5` |
| Metadatas | `scheme_id`, `doc_id`, `section`, `source_url`, `title`, `as_of` (plus null-safe sentinels if the client requires non-null metadata values) |

## 8. Fixed responses

These bodies are assembled by the server. Each one still carries exactly one allowlisted citation, the footer, and the disclaimer. The footer date for a refusal or a performance response is the cache build date in `corpus.meta.json`, because those replies do not quote a scheme figure.

| Intent | Text | Citation |
| --- | --- | --- |
| `pii` | I can’t take PAN, Aadhaar, account numbers, OTPs, email addresses, or phone numbers. Ask a factual scheme question without those details. | `refusal-education` |
| `advisory` | I can answer factual questions about these schemes, and I can’t say whether you should invest. | `refusal-education` |
| `comparative` | I can’t compare schemes or say which one is better. Ask about one scheme’s expense ratio, exit load, minimum SIP, riskometer, benchmark, or lock-in. | `refusal-education` |
| `performance` | Return and performance figures change over time and are shown on the scheme page. I don’t calculate or quote returns. | Named scheme Groww URL (else `refusal-education`) |
| `out_of_scope` | This assistant covers five HDFC Mutual Fund Direct Growth schemes: Mid Cap, Small Cap, Large Cap, Silver ETF FoF, and Multi Cap. | `refusal-education` |
| `ambiguous` | Ask about one scheme at a time: HDFC Mid Cap, Small Cap, Large Cap, Silver ETF FoF, or Multi Cap. | `refusal-education` |
| `unsupported` | That isn’t something I can look up from the scheme documents. Try a factual question about one of the five HDFC Direct Growth schemes. | `refusal-education` |

Refusal and performance text is one or two sentences. It includes no scheme figures.

## 9. API

Base path `/api`. JSON in and out. No auth in this version. The app is a single-user local tool.

### `GET /api/meta`

Drives the page copy so the disclaimer and the examples have one source.

```json
{
  "amc": "HDFC Mutual Fund",
  "disclaimer": "Facts-only. No investment advice.",
  "welcome": "Ask a factual question about an HDFC mutual fund scheme. Answers stay within three sentences and include one official source.",
  "examples": [
    "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
    "What is the NAV of HDFC Small Cap Fund Direct Growth?",
    "What are the top holdings of HDFC Large Cap Fund Direct Growth?",
    "What is the exit load of HDFC Multi Cap Fund Direct Growth?",
    "What is the minimum SIP for HDFC Large Cap Fund Direct Growth?"
  ],
  "schemes": [
    { "id": "hdfc-mid-cap", "name": "HDFC Mid Cap Fund Direct Growth" }
  ],
  "corpus_as_of": "2026-11-30"
}
```

`schemes` lists all five. `corpus_as_of` is the latest fact-row `as_of`.

### `POST /api/ask`

Request:

```json
{
  "question": "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?"
}
```

Validation:

- `question` is required, after trim, between 3 and 500 characters.
- A body that fails validation returns 422 and does not run the PII patterns against a stored copy. The raw body is not logged.

Response `200`:

```json
{
  "type": "answer",
  "intent": "factual",
  "text": "HDFC Mid Cap Fund Direct Growth: the total expense ratio is 0.73%.",
  "sentences": [
    "HDFC Mid Cap Fund Direct Growth: the total expense ratio is 0.73%."
  ],
  "citation": {
    "label": "HDFC Mutual Fund — HDFC Mid Cap Fund Direct Plan",
    "url": "https://www.hdfcfund.com/explore/mutual-funds/hdfc-mid-cap-fund/direct"
  },
  "footer": "Last updated from sources: 30 November 2026",
  "disclaimer": "Facts-only. No investment advice."
}
```

The numbers above illustrate the shape. The served numbers come from the fact row.

A refusal uses the same fields with `type` set to `refusal` and `intent` set to the gate result. A performance reply uses `type` `answer` and `intent` `performance`, with the named scheme’s Groww URL and no return figure.

Errors:

| Status | When |
| --- | --- |
| 422 | The question is missing, shorter than 3 characters, or longer than 500. |
| 429 | The client exceeded the in-memory `POST /api/ask` rate limit (default 10 / 60s). |
| 503 | The corpus failed to load, facts are missing, Chroma is empty/unreadable, or the embedding model id does not match the cache. |
| 502 | The model failed twice and the request has no fact-row template to fall back to. |

A factual canonical attribute does not return 502 when the model fails, because the template is built from the fact row. General-document requests return 502 only when the model fails and the retrieved passage also has no sentence that contains the question’s target terms. Otherwise they return the `unsupported` refusal with 200.

### `GET /health`

Returns `{ "status": "ok", "corpus_loaded": true }`.

## 10. Request sequence

```mermaid
sequenceDiagram
    participant UI
    participant API
    participant Gate
    participant Store
    participant LLM

    UI->>API: POST /api/ask
    API->>Gate: PII patterns, then intent rules
    alt PII, advice, comparison, out of scope, ambiguous, unsupported
        API-->>UI: 200 refusal, education link, footer
    else Performance
        API-->>UI: 200 Groww scheme link, no figures
    else Factual Path A attribute
        API->>Store: Fact row (exact attribute)
        API-->>UI: 200 template sentence, citation, footer, disclaimer
    else Factual Path B or C
        API->>Store: Fact row and/or Chroma chunks from one URL
        API->>LLM: Source payload, temperature 0
        LLM-->>API: JSON sentences
        API->>API: Sentence, URL, and number guards
        API-->>UI: 200 text, one citation, footer, disclaimer
    end
```

## 11. User interface

One page.

**Always visible**

- Product line: `HDFC Mutual Fund FAQ`.
- Welcome text from `/api/meta`.
- Disclaimer `Facts-only. No investment advice.` above the input, in the same view as the form.

**Ask**

- One text field. Placeholder: `Ask about expense ratio, exit load, or minimum SIP`.
- Three buttons, one per example question. Choosing a button fills the field and submits.
- Submit label: `Ask`. The button is disabled while the request runs.

**Result**

- The answer or refusal text.
- One link, using `citation.label`, pointing at `citation.url`.
- The footer on its own line.
- The disclaimer repeated under the answer.

The page keeps the latest result in memory only. A new question replaces it. Nothing is written to `localStorage`. The layout stacks on a narrow viewport, and the input and the answer use the full width.

## 12. Configuration

| Variable | Required | Purpose |
| --- | --- | --- |
| `SOURCES_PATH` | no | Default `data/sources.yaml`. |
| `FACTS_PATH` | no | Default `data/facts.parquet`. |
| `CHUNKS_PATH` | no | Default `data/chunks.parquet`. Transitional text mirror; not the request-path vector index. |
| `CHROMA_PATH` | no | Default `data/chroma_db`. Chroma `PersistentClient` directory. |
| `CHROMA_COLLECTION` | no | Default `mf_faq_chunks`. |
| `CORPUS_META_PATH` | no | Default `data/corpus.meta.json`. |
| `EMBEDDING_MODEL` | no | Default `BAAI/bge-small-en-v1.5`. Must match the cache / Chroma embed run. |
| `RETRIEVAL_MIN_SCORE` | no | Default `0.45` (cosine similarity). |
| `RETRIEVAL_TOP_K` | no | Default `4`. |
| `LLM_BASE_URL` | yes, for factual answers | OpenAI-compatible base URL. For Groq: `https://api.groq.com/openai/v1`. |
| `LLM_API_KEY` | yes, for factual answers | Sent as a bearer token. Never logged. |
| `LLM_MODEL` | yes, for factual answers | Default model name `openai/gpt-oss-120b`. |
| `LLM_TIMEOUT_SECONDS` | no | Default `20`. |
| `LLM_MAX_TOKENS` | no | Default `512`. gpt-oss needs headroom for hidden reasoning before JSON (holdings-style answers). |
| `QUESTION_MAX_CHARS` | no | Default `500`. |
| `RATE_LIMIT_ASK_MAX_REQUESTS` | no | Default `10`. Max `POST /api/ask` calls per client per window. |
| `RATE_LIMIT_ASK_WINDOW_SECONDS` | no | Default `60`. In-memory sliding window length. |

`/api/meta`, `/health`, refusals, and performance replies work without LLM settings. A factual question returns 502 when those settings are missing and the request has no fact-row template. Canonical attributes still return the template when the key is missing, with `sentence_source` omitted from the public response. The log records `sentence_source=template`.

## 13. Failure and abuse limits

- The allowlist is the only fetch list and the only citation list.
- Performance sections are removed before embedding, so a later prompt cannot quote a return that the page also displayed.
- Personal-identifier questions are answered with a fixed refusal and are not embedded, sent to the model, or written to the log.
- The access log stores the request id, intent, scheme id when one was resolved, citation host, latency, whether the template was used, and Groq prompt/completion/total tokens when the provider returned `usage`. It does not store the question or the model completion.
- `question` is capped at 500 characters.
- Intent remains a **rule-based** ordered phrase gate (no LLM classifier). Regular plan / IDCW questions are `unsupported` (corpus is Direct Growth only). Related-articles chrome is `unsupported`. Foreign AMC names without `hdfc` do not bind mid/small/large/multi/silver aliases to HDFC schemes.
- `POST /api/ask` uses a **process-local in-memory** rate limit (default 10 requests / 60 seconds per client id). The check runs before retrieval, embedding, or the model. Exceeded calls return **429** with `Retry-After`. `GET /health` and `GET /api/meta` are not limited. Client id is the rightmost `X-Forwarded-For` hop when present, otherwise the direct peer — enough for a single reverse proxy on a portfolio deploy, not a commercial anti-abuse stack. Counters reset on process restart and are not coordinated across multiple workers or instances.
- Canonical attribute answers never call the model. Path B / Path C use one model call per request, plus one repair call when JSON parsing fails. The timeout bounds the wait.
- Facts Parquet and the Chroma directory are treated as read-only after startup. A new ingest or scheduled refresh is picked up by restarting the process.
- The Direct-plan URL is part of the scheme registry. Ingest checks the extracted plan label is Direct before it writes the row.
- No LangChain (or equivalent) agent loop. Retrieval and generation stay explicit server code.

## 14. Testing

| Test | What it locks |
| --- | --- |
| Source allowlist | Scheme `source_url` must be the Groww Direct Growth URL. An unknown host fails ingest. |
| Extractor fixtures | Direct expense ratio, exit load, minimum SIP, riskometer, benchmark, lock-in, NAV, AUM, managers, and inception are read from saved HTML. A Regular-plan fixture fails. Return charts/ranks stay denylisted. |
| Scheme aliases | `mid cap` selects Mid Cap and does not select Multi Cap. Two scheme names return `ambiguous`. |
| PII gate | PAN, Aadhaar, phone, email, and the word OTP return `pii` and do not call the embedder or the model. |
| Intent order | “Should I invest in HDFC Mid Cap for the returns?” is `advisory`, not `performance` and not `factual`. |
| Performance | “What is the 3 year return of HDFC Mid Cap?” cites that scheme’s Groww URL and the body contains no percent. |
| ELSS versus scheme lock-in | A general ELSS question uses the SEBI page. A named scheme uses that scheme’s lock-in row. |
| Chroma retrieval | Query embedding + cosine filter by `doc_id` returns only that document’s chunks. Scores below `0.45` are dropped. |
| Number guard | A sentence that uses another scheme’s expense ratio is rejected. The template built from the fact row passes. |
| Citation | The response URL equals the source URL, there is one URL, and the body contains no link of its own. |
| Sentence cap | A four-sentence model payload is reduced to three, or replaced by the template when a sentence also fails the number guard. |
| API | 422 on an empty question. 200 refusal for “Which fund is better?”. 429 when the ask rate limit is exceeded. |

Fixtures are saved HTML files in `tests/fixtures/`. Tests do not call Groww, AMFI, SEBI, or the model provider. Chroma tests use a temporary persistence directory. Embedding tests may use a fake embedder or precomputed vectors so CI does not require a model download unless explicitly opted in. Full retrieval benchmarks with real BGE are documented in [evals.md](./evals.md).

## 15. Build order

1. `data/sources.yaml`, the scheme registry, and the source-policy checks. *(done)*
2. Fetch → parse → clean → chunk into facts and text chunks. *(done; reuse artifacts)*
3. Document embedding with FastEmbed (`bge-small`), then Chroma upsert, then query-side semantic retrieval.
4. Corpus store bootstrap, `/health`, and `/api/meta` over facts + Chroma.
5. PII and intent gates, with the fixed refusal and performance bodies.
6. Fact-row answers and the template fallback.
7. LLM client, answer service, and guards (general-document path uses Chroma retrieval).
8. `POST /api/ask`.
9. The single page wired to both endpoints.
10. Verify Chroma migration, then end-to-end checks in the browser.

## 16. Out of scope

- Accounts, portfolios, order placement, and saved chats.
- Advice, scheme rankings, and return or SIP calculators.
- AMCs other than HDFC, and HDFC schemes other than the five Direct Growth schemes in the registry.
- Regular-plan figures.
- Parsing monthly factsheet PDFs.
- Live (request-time) NAV or AUM — only ingest snapshots, refreshed by the scheduled offline job (§6.3.1), not on `/api/ask`.
- Fetching the web on the request path.
- LangChain / LlamaIndex / similar frameworks.
- Manual NumPy cosine search over embeddings stored in Parquet (replaced by ChromaDB).
- Switching to `bge-large` without a measured retrieval failure on this corpus.
