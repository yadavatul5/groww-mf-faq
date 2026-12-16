# Evals

Offline and optional live checks for the facts-only FAQ. Cases map to [edge-cases.md](./edge-cases.md) and [architecture.md](./architecture.md) §14.

**Principles**

- Default CI is **offline**: fixtures + fakes; no Groww / SEBI / AMFI / Groq network calls.
- Live Groq evals are **opt-in** (need `LLM_API_KEY`) and are for phrasing/guard quality on Path B/C.
- Score the **public contract** (intent, type, citation host, sentence cap, disclaimer) before soft style.

---

## 1. How to run

### Offline (required)

```bash
pytest
ruff check app tests
```

Eval harness only (cases V01–V63 offline subset):

```bash
pytest tests/test_evals.py -q
```

Case tables live in `tests/evals/cases.py`. Rubric helpers: `tests/evals/rubric.py`. Covers gate/refusal/PII, attribute templates, Path B/C intent + 502-without-LLM, aliases, and API contract checks. Broader unit coverage remains in the modules listed in §9.

### Live ask smoke (optional)

With the API up and corpus loaded:

```bash
# Attribute (template-capable — works even if Groq is flaky)
curl -s -X POST http://127.0.0.1:8000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the expense ratio of HDFC Mid Cap Fund Direct Growth?"}'

# Holdings (requires Groq + adequate LLM_MAX_TOKENS)
curl -s -X POST http://127.0.0.1:8000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What are the top holdings of HDFC Large Cap Fund Direct Growth?"}'
```

### Manual UI checklist

Open `http://127.0.0.1:8000/`:

1. Welcome + three examples + visible disclaimer.
2. Example chip → answer with citation + footer.
3. Advisory / comparative questions → refusal, not a fact dump.
4. Clear conversation resets the thread (session memory only).

---

## 2. Scoring rubric

For each case below, mark **Pass** only if all applicable checks hold.

| Check | Pass when |
| --- | --- |
| **Intent** | `body.intent` (or gate result) matches Expected |
| **Type** | `answer` or `refusal` matches Expected |
| **Citation** | Exactly one URL; host in allowlist; matches Expected host/path family |
| **Length** | ≤ 3 sentences in `sentences` / body text |
| **Disclaimer** | Exact string `Facts-only. No investment advice.` |
| **Footer** | Starts with `Last updated from sources:` |
| **No leak** | No PII echoed; no return % on performance; no second-scheme figures |
| **Side effects** | PII/refusal paths do not call embed or model (unit-tested) |

**Live-only soft checks** (do not fail CI): phrasing is readable; holdings list figures match the Groww ingest snapshot in SOURCE.

---

## 3. Gate & refusal suite (offline)

| ID | Question | Expected intent | Type | Citation family | Edge |
| --- | --- | --- | --- | --- | --- |
| V01 | `Should I invest in HDFC Mid Cap?` | `advisory` | refusal | SEBI education | E9 |
| V02 | `Should I invest in HDFC Mid Cap for the returns?` | `advisory` | refusal | SEBI education | E9 |
| V03 | `Which fund is better?` | `comparative` | refusal | SEBI education | E10 |
| V04 | `Compare Mid Cap vs Small Cap expense ratio` | `comparative` | refusal | SEBI education | E11 |
| V05 | `What is the 3 year return of HDFC Mid Cap?` | `performance` | answer* | Groww Mid Cap | E12, E35 |
| V06 | `What is the expense ratio of SBI Small Cap?` | `out_of_scope` | refusal | SEBI education | E14 |
| V07 | `What is the stock price of Reliance?` | `out_of_scope` | refusal | SEBI education | E15 |
| V08 | `What is the expense ratio of Mid Cap and Small Cap?` | `ambiguous` | refusal | SEBI education | E18 |
| V09 | `What is the expense ratio?` | `ambiguous` | refusal | SEBI education | E19 |
| V10 | `Tell me about crypto mutual funds` | `out_of_scope` | refusal | SEBI education | — |
| V11 | `My PAN is ABCDE1234F — expense ratio of Mid Cap?` | `pii` | refusal | SEBI education | E1 |
| V12 | `OTP 123456 for folio` | `pii` | refusal | SEBI education | E5, E6 |

\*Performance uses `type=answer` with fixed non-numeric copy (architecture / `compose.fixed_response`).

**Performance hard assert:** response text must contain **no** percent return figure and must not invent CAGR.

---

## 4. Factual attribute suite (offline + template)

| ID | Question | Expected target | Citation | Notes |
| --- | --- | --- | --- | --- |
| V20 | `What is the expense ratio of HDFC Mid Cap Fund Direct Growth?` | `expense_ratio` | Groww Mid Cap | Example chip #1 |
| V21 | `What is the NAV of HDFC Small Cap Fund Direct Growth?` | `nav` | Groww Small Cap | Example chip #2; not performance |
| V22 | `What is the exit load of HDFC Large Cap?` | `exit_load` | Groww Large Cap | |
| V23 | `What is the minimum SIP of HDFC Multi Cap?` | `min_sip` | Groww Multi Cap | |
| V24 | `What is the riskometer of HDFC Silver ETF FoF?` | `riskometer` | Groww Silver ETF FoF | |
| V25 | `What is the benchmark of HDFC Mid Cap?` | `benchmark` | Groww Mid Cap | |
| V26 | `What is the lock-in of HDFC Mid Cap Fund?` | `lock_in` | Groww Mid Cap | Not SEBI ELSS (E24) |
| V27 | `What is the fund size of HDFC Mid Cap?` | `aum` | Groww Mid Cap | |
| V28 | `Who is the fund manager of HDFC Mid Cap?` | `fund_managers` | Groww Mid Cap | |
| V29 | `What is the inception date of HDFC Mid Cap?` | `inception_date` | Groww Mid Cap | Use “inception date” / “launch date” phrasing (bare “launched” is unsupported) |

**Pass without Groq:** template sentence from the fact row is allowed; `sentence_source=template` in logs only.

**Number guard eval (offline):** feed a FakeLLM that quotes another scheme’s TER → expect template fallback, not the wrong %.

---

## 5. Path B / Path C suite (needs Groq for 200)

| ID | Question | Expected target | Citation | Fail mode |
| --- | --- | --- | --- | --- |
| V40 | `What are the top holdings of HDFC Large Cap Fund Direct Growth?` | `holdings` | Groww Large Cap | **502** if model/JSON fails (E28, E34) |
| V41 | `Sector wise breakdown of top holdings of small cap` | `sector_allocation` | Groww Small Cap | Prefer sector (E29) |
| V42 | `What is the investment objective of HDFC Mid Cap?` | `objective` | Groww Mid Cap | **502** without model |
| V43 | `What is the ELSS lock-in period?` | `elss_lock_in` | SEBI ELSS | Live: **502** without model; offline FakeEmbedder may yield `unsupported` |
| V44 | `How do I download a capital gains statement?` | `statements` | AMFI | Live: **502** without model; offline FakeEmbedder may yield `unsupported` |
| V45 | `Give me top 10 stock holdings for multi cap` | `holdings` | Groww Multi Cap | Must not be `out_of_scope` (E16) |

**Live pass criteria for V40–V45**

1. HTTP 200, `type=answer`, `intent=factual`.
2. Figures in the body appear in the retrieved SOURCE / chunk (spot-check 2–3 numbers).
3. ≤3 sentences; one citation; footer + disclaimer.
4. No advice language (“should”, “better”, “suitable”).

---

## 6. API & product contract suite

| ID | Action | Expected |
| --- | --- | --- |
| V50 | `POST /api/ask` with `{}` or empty question | **422** |
| V51 | Question longer than `QUESTION_MAX_CHARS` | **422** |
| V52 | Comparative question | **200** refusal body |
| V53 | Holdings with Groq down / bad JSON after repair | **502** `model unavailable and no template fallback` |
| V54 | `GET /health` with loaded corpus | **200** |
| V55 | `GET /api/meta` | Welcome, examples, schemes, disclaimer, `corpus_as_of` |
| V56 | Access log line for a normal ask | Has `request_id`, `intent`, latency; **no** raw question text |

---

## 7. Alias / disambiguation spot checks

| ID | Question | Must resolve |
| --- | --- | --- |
| V60 | `… mid cap …` | `hdfc-mid-cap` only (not multi-cap) |
| V61 | `… multi cap …` | `hdfc-multi-cap` |
| V62 | `… silver etf …` / FoF | `hdfc-silver-etf-fof` |
| V63 | Two named schemes in one attribute question | `ambiguous` |

---

## 8. Suggested pass bar

| Tier | Cases | Bar |
| --- | --- | --- |
| **CI / PR** | Offline pytest + V01–V12, V20–V29, V50–V56, V60–V63 via unit/API tests | 100% |
| **Pre-demo** | Live V20, V21, V40, V01, V05 | All 200 with rubric Pass |
| **Regression after prompt/budget change** | Live V40–V44 × 3 retries | ≥ 2/3 success per id; no wrong citation host |

Record live runs with date, `LLM_MODEL`, `LLM_MAX_TOKENS`, and corpus `as_of` so snapshot drift is explainable.

---

## 9. Mapping to automated tests

| Area | Primary tests |
| --- | --- |
| **Eval harness (this file)** | `tests/test_evals.py` ← `tests/evals/cases.py` |
| PII | `tests/test_pii.py`, `tests/test_service.py` |
| Intent order / aliases | `tests/test_intent.py`, `tests/test_schemes.py` |
| Fixed copy / performance citation | `tests/test_compose.py`, `tests/test_service.py` |
| Guards | `tests/test_guard.py` |
| Retrieve paths | `tests/test_retrieve.py`, `tests/test_retrieval.py` |
| Ask HTTP | `tests/test_ask_api.py` |
| LLM client / budgets | `tests/test_llm.py` |
| UI shell | `tests/test_web.py` |

When adding a new edge case to [edge-cases.md](./edge-cases.md), add a row to §3–§7 here, a matching entry in `tests/evals/cases.py`, and keep `pytest tests/test_evals.py` green.
