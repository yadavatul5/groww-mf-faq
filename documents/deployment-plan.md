# Deployment Plan

Deploy the facts-only HDFC Mutual Fund FAQ as a **single FastAPI + Uvicorn process** with a **baked-in offline corpus**. The ask path never fetches Groww / SEBI / AMFI; freshness comes from the existing GitHub Actions corpus refresh, then a redeploy or restart so the process reloads Parquet + Chroma.

Related docs: [README.md](../README.md), [architecture.md](./architecture.md), [`.github/workflows/corpus-refresh.yml`](../.github/workflows/corpus-refresh.yml).

---

## 1. What you are deploying

| Piece | Role in production |
| --- | --- |
| `uvicorn app.main:app` | HTTP API + server-rendered UI (`/`, `/api/ask`, `/api/meta`, `/health`) |
| `data/facts.parquet` | Five Direct-plan fact rows (NAV, AUM, expense ratio, …) |
| `data/chroma_db/` | Chroma `PersistentClient` collection `mf_faq_chunks` (**88** chunks after Phase 10G) |
| `data/corpus.meta.json` | Embedding model id, counts, refresh audit stamps |
| `data/sources.yaml` | Committed allowlist (always in the image / checkout) |
| FastEmbed `BAAI/bge-small-en-v1.5` | Local query embeddings on Path C (ELSS / statements) |
| Groq (`LLM_*`) | Optional at boot; required for objective / holdings / long-doc phrasing. Canonical attributes never call Groq (template-first). |

**Not deployed as services:** separate database, Redis, Celery, LangChain, Playwright (Playwright is for offline fetch/refresh only).

**Not on the request path:** `python -m app.corpus.fetch|ingest|refresh`. Those stay offline (local or Actions).

```text
                    ┌─────────────────────────────┐
  Browser ────────► │  Uvicorn / FastAPI          │
                    │  facts.parquet + chroma_db  │──► Groq (optional)
                    └─────────────────────────────┘
                              ▲
                              │ restart / redeploy after refresh
                    ┌─────────┴───────────────────┐
                    │ GitHub Action: corpus refresh│
                    │ commits facts / chroma / meta│
                    └─────────────────────────────┘
```

---

## 2. Constraints that shape the plan

1. **Fail closed at startup.** Missing or invalid `facts.parquet`, Chroma, or `corpus.meta.json` → process exits (see `CorpusStore.load` in `app/corpus/store.py`). Deploy artifacts must include a complete corpus **before** the first health check.
2. **Corpus is gitignored locally** but **force-committed by Actions** on successful refresh. A production build must either:
   - checkout a branch that already contains those force-added files, or
   - copy them into the image / volume at build or release time.
3. **Single-process, local disk.** Chroma is a directory on the filesystem. Do not run multiple workers that each open a writable Chroma path unless each worker has its own copy (read-mostly is fine with one worker). Prefer **1 Uvicorn worker**.
4. **FastEmbed cold start.** First boot may download the ONNX model into the FastEmbed cache. Bake the model into the image or warm the cache in the build step so production starts do not depend on Hugging Face at traffic time.
5. **Stateless HTTP.** No server-side chat history; UI thread is in-browser memory only. Horizontal scale of identical replicas is fine if each replica has the same corpus snapshot.
6. **Secrets.** Only `LLM_API_KEY` is sensitive. Never commit `.env`.

---

## 3. Recommended target shape

**Best fit for this repo:** one small Linux container (or VM) running:

```bash
uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1
```

| Resource | Starting point | Notes |
| --- | --- | --- |
| CPU | 1 vCPU | Enough for gate + fact lookup + occasional FastEmbed query |
| RAM | 1–2 GB | FastEmbed + Chroma + Polars; 512 MB is tight |
| Disk | ≥ 1 GB free | App + corpus (~few MB) + FastEmbed model cache (~tens of MB) |
| Port | `$PORT` or `8000` | Platform may inject `PORT` |

**Chosen platform: [Render](https://render.com) (free web service).**

| Artifact | Purpose |
| --- | --- |
| `Dockerfile` | Production image (corpus + warmed FastEmbed cache) — already at repo root |
| `render.yaml` | Blueprint: free plan, `/health`, Groq env placeholders |
| Service URL | `https://groww-mf-faq.onrender.com` |

Free-tier notes: spins down after ~15 minutes idle; ~512 MB RAM (watch for OOM on cold start); corpus must be in the git tree (force-add `data/facts.parquet`, `data/chroma_db/`, `data/corpus.meta.json`).

**Deploy freshness:** Render auto-deploys from the git branch. Local Phase 10 code (intent Regular/IDCW refusals, grounding, rate limit) and the **88**-chunk corpus must be **committed and pushed** before the public URL matches the local tree. Until then, `/health` may be healthy on an older snapshot (`chunk_count` 77 on `origin/main` as of the final verification).

Other platforms (Fly, Cloud Run, VPS) remain viable; this repo is wired for Render first.

---

## 4. Pre-deploy checklist

### 4.1 Corpus present and valid

On the machine or in CI that builds the release:

```bash
test -f data/facts.parquet
test -f data/corpus.meta.json
test -d data/chroma_db
python -c "from app.config import Settings; from app.corpus.store import CorpusStore; CorpusStore.load(Settings()); print('corpus ok')"
```

If anything is missing locally:

```bash
python -m app.corpus.refresh --mode weekly
# or the one-shot pipeline in README (fetch → ingest → embed_chunks → index_chroma)
```

Ensure the deploy branch includes the force-added artifacts (after a successful **Corpus refresh** Action), or that the image `COPY`s them from a known-good snapshot.

### 4.2 Config

Copy from [`.env.example`](../.env.example). Production minimum:

| Variable | Required? | Production guidance |
| --- | --- | --- |
| `LLM_BASE_URL` | For non-template answers | `https://api.groq.com/openai/v1` |
| `LLM_API_KEY` | Same | Platform secret store |
| `LLM_MODEL` | Same | e.g. `openai/gpt-oss-120b` |
| `LLM_TIMEOUT_SECONDS` | Optional | Default `20` |
| `LLM_MAX_TOKENS` | Optional | Default `512` (needed for holdings-style JSON) |
| `SOURCES_PATH` … `CORPUS_META_PATH` | Optional | Defaults under `data/` are correct if CWD is the app root |
| `EMBEDDING_MODEL` | Optional | Keep `BAAI/bge-small-en-v1.5` (must match indexed corpus) |
| `RETRIEVAL_MIN_SCORE` / `RETRIEVAL_TOP_K` | Optional | Defaults `0.45` / `4` |
| `QUESTION_MAX_CHARS` | Optional | Default `500` |
| `RATE_LIMIT_ASK_MAX_REQUESTS` | Optional | Default `10` (in-memory; per process) |
| `RATE_LIMIT_ASK_WINDOW_SECONDS` | Optional | Default `60` |

Paths must resolve relative to the **process working directory** (project root), or set absolute paths.

### 4.3 Tests (offline)

```bash
pip install -e ".[dev]"
pytest
ruff check app tests
```

Do not call live Groww / Groq in CI unit tests; fixtures already cover the ask path.

---

## 5. Deployment strategies

### Strategy A — Container with corpus baked in (recommended)

1. CI checks out the repo **including** committed corpus artifacts (post–Actions refresh), or downloads a release tarball of `data/facts.parquet` + `data/chroma_db` + `data/corpus.meta.json`.
2. Docker build:
   - Python 3.12 slim base
   - `pip install .` (no `[dev]`, no `[render]` unless the image also runs refresh)
   - `COPY` app + `data/sources.yaml` + corpus artifacts
   - Optional: warm FastEmbed in a `RUN` step so the layer caches the model
3. Runtime: one container, one worker, health check `GET /health`.
4. After weekday/Sunday corpus refresh commits land on the deploy branch → **redeploy** (pull new image / new commit) so the process loads new Parquet/Chroma.

**Pros:** Reproducible, no writable volume required for the corpus, matches “snapshot facts” product model.  
**Cons:** Redeploy required to pick up NAV/holdings updates (acceptable given daily/weekly cadence).

### Strategy B — Git deploy + restart (PaaS buildpack / VPS)

1. Deploy from a branch where Actions has force-pushed corpus files.
2. Build command: `pip install .`
3. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1`
4. On each corpus-refresh push: platform auto-deploys, or a webhook / `gh` workflow job triggers restart.

**Pros:** No Dockerfile required initially.  
**Cons:** Buildpack must tolerate Chroma/native wheels; first FastEmbed download still needs network unless cached.

### Strategy C — Persistent volume for `data/` (optional)

Mount a volume at `/app/data` (or only `chroma_db` + parquet). A separate job writes refreshed files into the volume; API restarts to reload.

**Use when:** you want to refresh without rebuilding the image.  
**Avoid when:** multiple replicas share one writable Chroma directory without coordination.

For this educational demo, **Strategy A** is enough.

---

## 6. Dockerfile (repo root)

The production image is the root [`Dockerfile`](../Dockerfile) (corpus + warmed FastEmbed cache). Keep `.dockerignore` aligned so secrets and local venvs are not copied.

Illustrative shape (see the file for the source of truth):

```dockerfile
FROM python:3.12-slim
WORKDIR /app
# … install deps, COPY app + sources.yaml + facts/chunks/meta + chroma_db …
# warm: FastEmbedEmbedder('BAAI/bge-small-en-v1.5')
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
```

Optional `.dockerignore` patterns already used in-repo:

```text
.venv
.git
.pytest_cache
.ruff_cache
tests
data/raw
.env
*.md
!README.md
stitch_hdfc_mutual_fund_faq*
```

---

## 7. Platform wiring (generic)

### Start / health

| Setting | Value |
| --- | --- |
| Start | `uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1` |
| Health check | `GET /health` → `{"status":"ok","corpus_loaded":true}` |
| Ready check (optional) | `GET /api/meta` → schemes list + `corpus_as_of` |

Fail the deploy if `/health` returns non-200 or `corpus_loaded` is false.

### Secrets

Set in the platform UI / secret manager (not in the image):

- `LLM_API_KEY`
- optionally override `LLM_BASE_URL`, `LLM_MODEL`

### Public URL

- UI: `https://<host>/`
- Ask: `POST https://<host>/api/ask` with `{"question":"..."}`

Put TLS termination on the platform or reverse proxy (Caddy / nginx). No app-level HTTPS required.

---

## 8. Corpus refresh ↔ production loop

Existing schedule ([`corpus-refresh.yml`](../.github/workflows/corpus-refresh.yml)):

| When | Mode | Effect |
| --- | --- | --- |
| Weekdays ~19:00 IST | `daily` | Update facts; re-embed/index only if chunk text changed |
| Sundays ~19:00 IST | `weekly` | Always re-embed + Chroma publish |
| Manual | `workflow_dispatch` | Same modes on demand |

**Production rule:** after a successful refresh commit is on the deploy branch, **redeploy or restart** the API. In-process memory keeps the old `CorpusStore` until restart.

Optional follow-up workflow (not in repo yet):

1. `workflow_run` after **Corpus refresh** succeeds.
2. Trigger platform deploy (Railway/Render/Fly deploy hook) or `ssh` restart.
3. Smoke-check `/health` and one `POST /api/ask` fact-row question (e.g. expense ratio for Mid Cap).

Refresh runners need network to Groww / SEBI / AMFI and `[render]` + Chromium only in **that** job — not in the API image.

---

## 9. Rollout steps (first production cut)

1. Confirm corpus on the deploy branch (`facts`, `chroma_db`, `meta`).
2. Add Dockerfile + `.dockerignore` (section 6) or configure the PaaS build/start commands (section 5B).
3. Create the service; set `LLM_*` secrets; set health check to `/health`.
4. Deploy; verify:
   - `GET /health` → `corpus_loaded: true`
   - `GET /api/meta` → five schemes, sensible `corpus_as_of`
   - UI loads disclaimer and examples
   - Fact-row ask (no LLM needed): expense ratio / NAV for a named scheme
   - LLM path (key set): holdings or investment objective
   - Refusal: advice / PII sample (confirm no upstream call for PII)
5. Document the public URL and who owns Groq key rotation.
6. Wire redeploy-on-refresh (section 8) or accept manual redeploy after Actions.

---

## 10. Operations

### Logging

Uvicorn access logs + stderr from startup (`CorpusMissingError` messages). Do not log raw questions if they might contain PII; the gate refuses PII before embedding/LLM, but access logs may still store request bodies depending on proxy config — prefer not logging `/api/ask` bodies in production.

### Metrics (lightweight)

| Signal | How |
| --- | --- |
| Liveness | `/health` |
| Freshness | `/api/meta` → `corpus_as_of`; compare to `data/corpus.meta.json` refresh stamps after pull |
| LLM errors | App returns safe fallbacks; watch 5xx rate and Groq dashboard |

### Scaling

- Scale **replicas** of the same image if traffic needs it (each with its own corpus copy).
- Keep **`--workers 1`** per container unless you give each worker an isolated Chroma copy.
- Do not put ingest/refresh in the same autoscaling service as the API.

### Rollback

Redeploy the previous image/commit (previous corpus snapshot included). No DB migration.

---

## 11. Security and compliance (deploy-relevant)

- Educational / interview demo — not a SEBI-registered adviser; keep the disclaimer on the UI.
- Allowlisted citations only; no user-supplied URLs in answers.
- PII patterns refused without embedding or model calls.
- Restrict egress from the API container if desired: allow Groq only (`api.groq.com`); corpus hosts are not needed at runtime.
- Do not expose `.env`, Groq keys, or writeable admin endpoints (none exist today).

---

## 12. Smoke test script (post-deploy)

```bash
BASE=https://groww-mf-faq.onrender.com

curl -sf "$BASE/health" | grep -q '"corpus_loaded":true'
curl -sf "$BASE/api/meta" | grep -q 'hdfc-mid-cap'

curl -sf -X POST "$BASE/api/ask" \
  -H 'content-type: application/json' \
  -d '{"question":"What is the expense ratio of HDFC Mid Cap Fund Direct Growth?"}'
```

Expect a short factual answer, one allowlisted Groww citation, footer, and disclaimer. Also spot-check Regular/IDCW → `unsupported` and (with Groq configured) a holdings or ELSS question.

### Local run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # set LLM_API_KEY for Path B/C
uvicorn app.main:app --reload
```

See [README.md](../README.md) for corpus rebuild / refresh commands.

---

## 13. Out of scope for v1 deploy

- Multi-region active-active with shared Chroma
- Online re-ingest on a schedule inside the API process
- Auth / API keys (this is a personal portfolio demo, not a multi-tenant product)
- Distributed rate limiting (Redis, edge WAF). The app already has a simple in-memory limit on `POST /api/ask` (10/min per client by default); it resets on restart and does not sync across replicas
- CDN for `/static` (nice-to-have only)
- Playwright in the API image

---

## 14. Decision summary

| Decision | Choice |
| --- | --- |
| Runtime | One FastAPI/Uvicorn process, 1 worker |
| Corpus | Snapshot baked into image or deploy checkout; refresh via Actions + redeploy |
| LLM | Groq via env; Path A attributes are template-only; required for Path B/C phrasing |
| Embeddings | Local FastEmbed; warm at build time |
| Health | `GET /health` with `corpus_loaded` |
| First platform | Render free web service (`groww-mf-faq.onrender.com`) |

**Done for this portfolio deploy:** root `Dockerfile` + `.dockerignore` + `render.yaml`. Keep Action-committed corpus files on the deploy branch; optionally add a post-refresh deploy hook later. Do not add Redis, extra workers, or new PaaS services for v1.
