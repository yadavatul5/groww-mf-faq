# Project walkthrough

A readable end-to-end account of the **HDFC Mutual Fund FAQ** portfolio project: a facts-only assistant for five Direct Growth schemes, grounded in Groww scheme pages plus SEBI/AMFI documents. Use this for learning and interview prep.

**Related docs (different roles):**

| Document | Role |
| --- | --- |
| [problemStatement.md](./problemStatement.md) | Original brief and scope |
| [architecture.md](./architecture.md) | Design contract (components, gates, API) |
| [implementation-plan.md](./implementation-plan.md) | Phase-by-phase build status |
| [evals.md](./evals.md) | Benchmarks, rubrics, and how to run evals |
| [edge-cases.md](./edge-cases.md) | Expected behavior on awkward inputs |
| [deployment-plan.md](./deployment-plan.md) | Deploy topology and ops |
| [README.md](../README.md) | Setup, corpus commands, API surface |

This file is **not** a substitute for those artifacts. It ties them together narratively.

---

## 1. Product problem

Retail investors and support teams ask the same factual questions about mutual funds repeatedly: expense ratio, exit load, minimum SIP, riskometer, benchmark, snapshot NAV, AUM, managers, holdings, sector mix, ELSS lock-in rules, and how to download statements. The answers exist on official pages, but they are scattered and mixed with charts, calculators, and editorial content. This project builds a **closed-corpus, facts-only FAQ** for **five HDFC Mutual Fund Direct Growth schemes** listed on Groww, plus two general topics from **SEBI** (ELSS lock-in) and **AMFI** (capital-gains statement). It answers objective questions with **one allowlisted citation**, a **last-updated footer**, and a fixed **“Facts-only. No investment advice.”** disclaimer. It **refuses** advice, comparisons, out-of-scope AMCs, ambiguous schemes, performance math, and any question containing PII. It does **not** register as an investment adviser and is **not** positioned as commercially hardened production software.

---

## 2. Why this architecture

The design follows one principle: **the server owns the decision; the model owns the wording** (see [architecture.md](./architecture.md) §2).

### Hybrid retrieval (Path A / B / C)

| Path | When | Mechanism | Groq? |
| --- | --- | --- | --- |
| **A** | Canonical scheme attributes (expense ratio, exit load, min SIP/lumpsum, riskometer, benchmark, lock-in, NAV, AUM, fund managers, inception, category) | Deterministic **fact row** from `data/facts.parquet` (+ optional matching Chroma passage for grounding) | **No** — **template-first** sentences built on the server |
| **B** | Long scheme sections: **investment objective**, **top holdings**, **sector allocation** | **Exact** Chroma lookup by `scheme_id` + section metadata (not approximate search) | **Yes** — phrasing only from retrieved SOURCE |
| **C** | General documents: **ELSS lock-in**, **capital-gains / statement** topics | Local **FastEmbed** query embedding + **Chroma** cosine search (`BAAI/bge-small-en-v1.5`, 384-d), `RETRIEVAL_TOP_K=4`, `RETRIEVAL_MIN_SCORE=0.45`, filtered by `doc_id` | **Yes** when passages qualify |

**Why not one RAG path for everything?** Scheme attributes are stable labeled fields parsed from Groww `__NEXT_DATA__` at ingest—exact lookup is faster, cheaper, and easier to guard than asking an LLM to paraphrase a table. Holdings and objectives are prose-like chunks where templating is impractical; exact section chunks avoid ranking noise on a tiny index. Vector search is reserved for the two longer regulatory/education pages where section boundaries matter and questions vary in wording.

**Why template-first Path A?** Canonical answers must not depend on provider uptime or token budgets. Even with `LLM_API_KEY` set, attribute questions **never** call Groq (Phase 10C). That cuts cost, latency, and hallucination risk for the highest-volume question shapes.

**Why Groq only on B/C?** Refusals, performance replies, and Path A templates are fixed server copy. The LLM is a **styling layer** over retrieved text, with temperature 0, JSON sentence output, timeout, and one repair retry—not an open-ended agent.

**Server-owned citations** — The citation URL is chosen **before** generation. The model is instructed not to emit links; guards reject URL-like tokens in body text. Users always see exactly one allowlisted link the server attached.

**No LangChain / LlamaIndex** — Retrieval, gates, prompts, and guards are explicit Python (`FastAPI`, `Polars`, `FastEmbed`, `ChromaDB`, OpenAI-compatible HTTP client). That keeps behavior inspectable for a portfolio demo and avoids framework magic that hides policy.

**Stack summary:** Python 3.12, offline corpus in Parquet + Chroma on local disk, request path **never fetches the web**.

---

## 3. End-to-end request path

```text
Browser (threaded UI, session memory only)
  → POST /api/ask  {"question": "..."}
  → Rate limit (in-memory, per client; see §5)
  → PII gate (local regex / phrases; no embed, no LLM, no question in logs)
  → Scheme alias resolution (five HDFC Direct Growth schemes)
  → Intent gate (ordered rules: advisory → comparative → performance → out_of_scope
                  → ambiguous → factual → unsupported)
  → Branch:
       refusal / performance / unsupported → fixed copy + SEBI education or Groww page
       factual → retrieve (Path A, B, or C) from loaded corpus
  → Answer assembly:
       Path A → template_sentence from fact row (no Groq)
       Path B/C → Groq chat (JSON sentences) if configured
  → Guards: sentence count (≤3), URL tokens, advice/compare phrases, label grounding,
            number grounding (path-specific SOURCE rules)
  → On guard failure: Path A falls back to template; B/C → unsupported or 502 if no template
  → Server sets citation.label, citation.url, footer, disclaimer
  → JSON response to UI
```

**Performance questions** are a special branch: `type=answer` with **fixed copy** that cites the **named scheme’s Groww URL** (or SEBI education if no scheme)—**no return, CAGR, rank, or calculator output** is quoted. Snapshot **NAV** remains a factual attribute (Path A), not performance intent.

**Privacy:** PII hits short-circuit before embedding, Chroma, or Groq. See [edge-cases.md](./edge-cases.md) §1.

**HTTP outcomes** (detail in [architecture.md](./architecture.md) §9): 422 validation, 429 rate limit, 502 model unavailable without template fallback, 503 missing/invalid corpus.

At startup, `app.main` loads `facts.parquet`, opens Chroma, validates `corpus.meta.json`, and **refuses to start** if the cache is missing or inconsistent—fail closed.

---

## 4. Corpus lifecycle

The **ask path is read-only** against baked-in artifacts. Freshness comes from **offline** jobs, then **restart or redeploy** so the process reloads files.

### One-shot pipeline (local)

```bash
python -m app.corpus.fetch          # Allowlisted Groww + SEBI/AMFI → data/raw/
python -m app.corpus.ingest         # facts.parquet + chunks.parquet
python -m app.corpus.embed_chunks   # FastEmbed vectors into chunks mirror
python -m app.corpus.index_chroma   # data/chroma_db/ + corpus.meta.json
```

### Scheduled refresh

```bash
python -m app.corpus.refresh --mode daily   # Facts every run; embed/index if chunk text changed
python -m app.corpus.refresh --mode weekly  # Force full re-embed + Chroma publish
```

**GitHub Actions** (`.github/workflows/corpus-refresh.yml`):

| Schedule | Mode | Behavior |
| --- | --- | --- |
| Weekdays ~19:00 IST | `daily` | Fetch → update `facts.parquet`; skip embed/Chroma when chunk text unchanged |
| Sundays ~19:00 IST | `weekly` | Fetch → always re-embed and publish Chroma |

On success, the workflow **force-commits** `data/facts.parquet`, `data/chunks.parquet`, `data/corpus.meta.json`, and `data/chroma_db/` (gitignored for local dev). `data/raw/` stays uncommitted.

**Production corpus after Phase 10G:** **88 chunks** (70 scheme sections + 18 answer-bearing general-document chunks), five Direct fact rows, embedding model **`BAAI/bge-small-en-v1.5`**. Pre-10G backups live under `data/backups/pre_10g_*` if you need to compare.

**Invariant:** Live `/api/ask` never calls Groww, SEBI, or AMFI. Stale NAV/AUM is a **product honesty** issue solved by refresh cadence, not live scraping at query time.

---

## 5. Key product decisions and tradeoffs

| Decision | Rationale | Tradeoff |
| --- | --- | --- |
| **Direct Growth only** | Brief and corpus are five Groww Direct URLs | Regular plan, IDCW, and other plans → `unsupported` |
| **Groww as scheme source + citation** | Product context; structured `__NEXT_DATA__` for facts | Not HDFC AMC factsheets; host allowlist is narrow |
| **Performance: no numbers** | Compliance and brief: no return advice | Users must open Groww for charts; assistant only points |
| **Chrome removal (10G)** | Calculators / “Related Articles” headings carried no answer text | Some Path C gold in the frozen 122 still references heading-era labels; corrected labels live in `evaluation/phase10g/path_c_gold.py` |
| **Template-first Path A** | Deterministic, no Groq for attributes | Less “natural” phrasing than a model; acceptable for facts |
| **`bge-small` not `bge-large`** | Tiny semantic corpus; local embed latency | Would not scale to a large doc library without re-evaluation |
| **Top K=4, min score 0.45** | Production defaults; Path C retune deferred (10E) | On heading-only corpora, floor tweaks did little; 10G body text changes the game |
| **Single-process Chroma** | Simplicity for portfolio deploy | Multiple Uvicorn workers sharing one writable Chroma path is unsafe; prefer **1 worker** |
| **In-memory rate limit** | Cheap abuse guard for demo (default 10 req / 60s) | Not shared across replicas or restarts; not enterprise DDoS protection |
| **Rule-based intent, no LLM classifier** | Predictable, testable, offline CI | Brittle to novel phrasing unless rules are extended (10D improved this) |
| **Guards on numbers/URLs, not full semantics** | Practical safety for a demo | Model could still misphrase; see Phase 10F limits |

Allowlisted hosts: `groww.in` (schemes), `investor.sebi.gov.in`, `www.mutualfundssahihai.com`. Full policy: [architecture.md](./architecture.md) §3.

---

## 6. Evaluation story (high level)

Quality work is layered: **contract tests** (intent, citation host, sentence cap, disclaimer) before **retrieval metrics**, and **data fixes** before **hyperparameter hunts**.

**Datasets:**

- **Frozen 122** — `evaluation/baseline/dataset.jsonl` (Phase 10A gold; sha256 pinned in [evals.md](./evals.md) §2.1). Human-labeled expected intent, path, scheme, and chunk ids from corpus snapshots—not from running the live gate.
- **Unseen 35** — `evaluation/phase10d/unseen.jsonl` (paraphrases and edge cases after intent improvements).
- **Path C corrected gold** — After Phase 10G corpus promotion, section-level labels for general-document questions are maintained in `evaluation/phase10g/path_c_gold.py` and mapping notes in `evaluation/phase10g/results/gold_chunk_id_mapping.md`. The frozen 122 file was intentionally **not** rewritten so regressions against the original benchmark remain comparable.

**Phases (status in [implementation-plan.md](./implementation-plan.md)):** 10A baseline harness, 10B rate limit, 10C template-first / zero Groq on Path A, 10D intent gate + unseen set, 10F grounding guards, 10G general-document extraction and 88-chunk promotion. **10E** (Path C retune), **10H** (resource monitoring), and **10I** (regression automation) remain specified but not finished.

**Do not trust summary numbers in this walkthrough for interviews.** Run or read the recorded artifacts:

- Rubric and case IDs: [evals.md](./evals.md)
- All tables and interpretation: [evals.md](./evals.md) (single source of truth)
- Reproduce: `pytest` (offline) and `python evaluation/baseline/run_baseline.py` (frozen 122 against loaded corpus)

**Ordering lesson from the project:** Phase 10 baseline showed many Path C “false retrievals” were **empty or chrome-only chunks**, not a bad similarity threshold. Phase 10G fixed **ingest/content** first; only then does retuning K or the 0.45 floor merit another scored pass (10E).

---

## 7. Interview talking points (PM ↔ engineering)

**Collaboration framing**

- **Shared contract first** — [problemStatement.md](./problemStatement.md) and [architecture.md](./architecture.md) defined non-negotiables: one citation, three sentences, no advice, PII refuse, performance without figures. Engineering could implement gates and templates without re-debating compliance on every PR.
- **Server vs model responsibilities** — PM cares that users never see ungrounded links or return figures; engineering enforces that with retrieval boundaries and guards, not prompt pleading.
- **Scope discipline** — Five schemes, Direct only, fixed refusal copy for unsupported topics—reduces “just one more source” creep that breaks eval comparability.

**How you measure before you optimize**

- Built a **frozen labeled set (122)** where labels come from the corpus, not from the current classifier—so gate and retrieval regressions are visible when you change rules or chunks.
- Added an **unseen 35** after 10D to catch overfitting intent regexes to the frozen set.
- Separated **offline CI** (`pytest`, fake embedder) from **optional live Groq** runs documented in [evals.md](./evals.md)—so PRs stay green without API spend.

**Fix data before retuning K/threshold**

- Baseline Path C metrics on heading-only AMFI/SEBI chunks showed high “false retrieval” because **relevant sets were empty** or headings did not contain answers—not because `0.45` was wrong ([evals.md](./evals.md) §4–§6).
- **10G** promoted answer-bearing chunks (88 total) before investing in 10E semantic retune.
- **10C** proved attribute traffic need not touch Groq—measure cost/latency **after** knowing which path actually calls the model.

**Honest limitations you can volunteer**

- Guards enforce **numeric and URL grounding**, not full semantic faithfulness (10F).
- Rate limits and single-worker assumptions are fine for a portfolio; they are explicit non-goals for commercial scale ([deployment-plan.md](./deployment-plan.md)).

---

## 8. Known limitations and deferred work

| Area | State |
| --- | --- |
| **10E Path C retune** | Not started; re-score with 88-chunk corpus and corrected Path C gold before changing K or `RETRIEVAL_MIN_SCORE` |
| **10H resource monitoring** | No production image size / cold-start SLO tracking in CI |
| **10I regression automation** | Optional frozen-dataset job + documented release check—not fully wired |
| **Multi-worker / multi-instance** | In-memory rate limits and Chroma write assumptions; horizontal scale needs per-replica corpus copy and external rate limiting |
| **Semantic faithfulness** | Number/label/URL guards only; no entailment model |
| **Frozen 122 vs 10G product** | GD11 and Path C ids may differ from heading-era gold; product behavior follows current gate + corpus; see gold mapping docs |
| **Render deploy** | Platform is [Render](https://render.com) per [deployment-plan.md](./deployment-plan.md); **service must be redeployed** after local Phase 10 code and the **88-chunk** corpus are on the branch the image builds from—otherwise production can lag the repo’s documented behavior |
| **Commercial hardening** | No WAF, no durable audit store, no formal SEBI registration—educational portfolio scope |

**LLM defaults:** Groq via OpenAI-compatible API; `LLM_MAX_TOKENS` defaults to **512** in `app/config.py` and `.env.example` (holdings/sector JSON needs headroom). Path B/C also use adaptive completion budgets capped by that setting.

---

## 9. How to run locally

Requires **Python 3.12+**. Full detail: [README.md](../README.md).

```bash
cd "/Users/atul/Groww Project"   # or your clone path
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# Set LLM_BASE_URL, LLM_API_KEY, LLM_MODEL for Groq if you want Path B/C live phrasing
```

Build or refresh corpus if `facts.parquet` / `chroma_db` are missing (commands in §4 or README).

```bash
uvicorn app.main:app --reload
```

- UI: `http://127.0.0.1:8000/`
- `GET /health`, `GET /api/meta`, `POST /api/ask`

**Tests (offline):**

```bash
pytest
ruff check app tests
```

---

## 10. Schemes in scope

| Scheme | Groww URL |
| --- | --- |
| HDFC Mid Cap Fund Direct Growth | `https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth` |
| HDFC Small Cap Fund Direct Growth | `https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth` |
| HDFC Large Cap Fund Direct Growth | `https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth` |
| HDFC Silver ETF FoF Direct Growth | `https://groww.in/mutual-funds/hdfc-silver-etf-fof-direct-growth` |
| HDFC Multi Cap Fund Direct Growth | `https://groww.in/mutual-funds/hdfc-multi-cap-fund-direct-growth` |

---

## Quick mental model

```text
Offline world                          Runtime world
─────────────                          ─────────────
fetch → ingest → embed → Chroma   →    load parquet + chroma_db (read-only)
GitHub Actions refresh            →    commit corpus → redeploy/restart API
labels in frozen 122 / unseen 35  →    pytest + run_baseline.py for scores
```

For anything numeric or version-specific about benchmarks, **evals.md and the evaluation markdown files win** over this narrative.