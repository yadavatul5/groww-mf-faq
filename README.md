# HDFC Mutual Fund FAQ (facts-only)

A lightweight, facts-only FAQ assistant for **five HDFC Mutual Fund Direct Growth schemes**. Scheme facts are **fetched and cited from the five Groww scheme pages**. SEBI and AMFI pages remain for ELSS lock-in and capital-gains statement topics.

**Disclaimer:** Facts-only. No investment advice.

## What it answers

- Scheme attributes (from Groww ingest snapshot, refreshed on a schedule): expense ratio, exit load, minimum SIP, riskometer, benchmark, lock-in, NAV (with as-of), fund size / AUM, fund manager(s), inception date, investment objective
- Portfolio facts: top holdings and sector allocation (exact scheme chunks; reindexed when source text changes or on the weekly pass)
- General facts: ELSS lock-in (SEBI), how to download a capital-gains statement (AMFI)
- Refusals for advice, comparisons, other AMCs, and ambiguous schemes
- Performance / returns / CAGR / ranks → fixed reply citing the **named scheme’s Groww page** (no return figures quoted)
- PII (PAN, Aadhaar, phone, email, OTP, folio/account) → refused without embedding or model calls

Every factual reply is at most three sentences, with exactly one allowlisted citation, a `Last updated from sources:` footer, and the disclaimer above.

## Schemes in scope (Groww = source + citation)

| Scheme | Groww URL |
| --- | --- |
| HDFC Mid Cap Fund Direct Growth | `https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth` |
| HDFC Small Cap Fund Direct Growth | `https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth` |
| HDFC Large Cap Fund Direct Growth | `https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth` |
| HDFC Silver ETF FoF Direct Growth | `https://groww.in/mutual-funds/hdfc-silver-etf-fof-direct-growth` |
| HDFC Multi Cap Fund Direct Growth | `https://groww.in/mutual-funds/hdfc-multi-cap-fund-direct-growth` |

Allowlisted hosts: `groww.in` (schemes), `investor.sebi.gov.in`, `www.mutualfundssahihai.com`.

## Architecture (hybrid facts + Chroma)

```text
question
  → PII / intent gate (local)
  → Path A: fact row (canonical attributes including NAV / AUM / managers)
  → Path B: exact Chroma chunk (objective / holdings / sector allocation)
  → Path C: FastEmbed query + Chroma cosine search (ELSS / statements only)
  → optional Groq phrasing (Path B/C; SOURCE + question treated as untrusted)
  → sentence / number / URL / policy / label guards
  → server-owned citation, footer, disclaimer
```

- **Facts:** `data/facts.parquet` — five Direct-plan rows from Groww `__NEXT_DATA__` / page text at ingest.
- **Vectors:** local FastEmbed `BAAI/bge-small-en-v1.5` (384-d) in ChromaDB (`data/chroma_db`, collection `mf_faq_chunks`, **88** chunks after general-document body restoration).
- **Chunks mirror:** `data/chunks.parquet` is an optional audit copy; request-path retrieval does **not** scan Parquet with NumPy.
- No LangChain / LlamaIndex. The request path does not fetch the web.

See [architecture.md](./documents/architecture.md), [implementation-plan.md](./documents/implementation-plan.md), and [evals.md](./documents/evals.md).

## Setup

Requires Python 3.12+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# Optional: set LLM_API_KEY for Groq (needed for objective / holdings / ELSS /
# statements when there is no fact-row template). Canonical attributes still work without it.
```

Optional Playwright render support (SPA-thin pages):

```bash
pip install -e ".[render]"
playwright install chromium
```

### Corpus (offline)

One-shot rebuild:

```bash
python -m app.corpus.fetch          # Groww schemes + SEBI/AMFI docs → data/raw/
python -m app.corpus.ingest         # facts.parquet + chunks.parquet
python -m app.corpus.embed_chunks   # FastEmbed vectors into chunks.parquet
python -m app.corpus.index_chroma   # publish to data/chroma_db + corpus.meta.json
```

Scheduled refresh (preferred for keeping NAV / holdings current):

```bash
python -m app.corpus.refresh --mode daily   # facts every run; embed/index only if chunk text changed
python -m app.corpus.refresh --mode weekly  # always re-embed + Chroma publish
```

| Cadence | What updates | How |
| --- | --- | --- |
| **Weekdays ~19:00 IST** | NAV, AUM, managers, expense ratio, and other fact-row fields | GitHub Action `Corpus refresh` → `--mode daily` |
| **Same daily job, only when needed** | Holdings, sector allocation, objectives, SEBI/AMFI chunks | Daily mode re-embeds/indexes **only if** chunk text changed vs the previous snapshot |
| **Sundays ~19:00 IST** | Full holdings/document reindex (forced) | Same workflow → `--mode weekly` |

The workflow is [`.github/workflows/corpus-refresh.yml`](./.github/workflows/corpus-refresh.yml). On success it force-adds `data/facts.parquet`, `data/chunks.parquet`, `data/corpus.meta.json`, and `data/chroma_db/` and commits them (those paths stay gitignored for local work). Raw HTML under `data/raw/` is not committed. Manual runs: **Actions → Corpus refresh → Run workflow**.

Missing facts or an empty/invalid Chroma index refuse to start and print the rebuild commands. After a refresh, restart the API process so it reloads the new Parquet/Chroma files.

### Run

```bash
uvicorn app.main:app --reload
```

- UI: `http://127.0.0.1:8000/`
- Health: `GET /health`
- Meta: `GET /api/meta`
- Ask: `POST /api/ask` with `{"question":"..."}`

### Tests and evaluations

Offline only (fixtures; no live Groww / SEBI / AMFI / Groq):

```bash
pytest
ruff check app tests
```

Frozen retrieval benchmarks (real BGE + local Chroma copy) and reproduction commands: [documents/evals.md](./documents/evals.md).

## Deployed demo

- **URL:** [https://groww-mf-faq.onrender.com](https://groww-mf-faq.onrender.com)
- Health: `GET /health` · Meta: `GET /api/meta` · Ask: `POST /api/ask`
- Platform notes and env (no secrets): [documents/deployment-plan.md](./documents/deployment-plan.md)

The public service tracks the git branch Render deploys. After local corpus or Phase 10 code changes, **commit, push, and wait for redeploy** so production matches this tree (88 Chroma chunks, Regular/IDCW refusals, grounding guards).

## Docs

| Doc | Role |
| --- | --- |
| [documents/problemStatement.md](./documents/problemStatement.md) | Product problem and scope |
| [documents/architecture.md](./documents/architecture.md) | Technical design |
| [documents/implementation-plan.md](./documents/implementation-plan.md) | Phase status |
| [documents/evals.md](./documents/evals.md) | All evaluations and benchmarks |
| [documents/edge-cases.md](./documents/edge-cases.md) | Supported / unsupported scenarios |
| [documents/deployment-plan.md](./documents/deployment-plan.md) | Render + corpus refresh |
| [documents/project-walkthrough.md](./documents/project-walkthrough.md) | Learning / interview walkthrough |

## Limitations

- Only the five Direct Growth schemes above; Regular / IDCW options and other AMCs are refused (unsupported), not answered with Direct facts.
- No investment advice or comparisons. Returns / CAGR / ranks are not quoted — the reply points at the Groww scheme page.
- NAV, AUM, holdings, and similar figures are **ingest snapshots**, not live market data. The request path never fetches Groww. Use `python -m app.corpus.refresh` or the GitHub Action above to refresh on the daily/weekly cadence.
- Live phrasing for long sections / general documents needs a configured Groq key. Canonical attribute answers (expense ratio, NAV, category, etc.) use fact-row templates and never call Groq.
- The browser keeps a **session thread** in memory only (no `localStorage` / `sessionStorage`). Clear conversation resets the thread; each ask is still a stateless `/api/ask` call.
- `POST /api/ask` is rate-limited in process memory (default **10 requests / 60 seconds** per client). Limits reset when the process restarts and are not shared across multiple workers or instances — enough for a personal portfolio demo, not a commercial abuse-prevention system.
- Production hardening (multi-instance rate limits, Path C threshold retunes, container resource SLOs) is **deferred** — see [evals.md](./documents/evals.md) §13.

## License / compliance note

This project is an educational facts-only demo for interview use. It is not a SEBI-registered investment adviser. Always verify figures on the citation link before acting.
