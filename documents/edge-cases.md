# Edge cases

How the HDFC Mutual Fund FAQ assistant should behave on awkward, mixed, or adversarial inputs. Expected outcomes follow [architecture.md](./architecture.md) §6.5–§6.10 and the fixed copy in `app/answer/compose.py`.

**Legend**

| Field | Meaning |
| --- | --- |
| Intent | Gate outcome after PII (if any) |
| Type | Public `type`: `answer` or `refusal` |
| Model / embed | Whether Groq or FastEmbed may run |
| HTTP | Typical `/api/ask` status |

---

## 1. Privacy (PII)

PII runs **before** scheme matching, intent, embedding, and the model. A hit never reaches Chroma or Groq. Access logs record `intent=pii` + `request_id` only — not the question text.

| # | Input shape | Intent | Type | Model / embed | HTTP | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | PAN-like token (`ABCDE1234F`) in an otherwise factual question | `pii` | refusal | No | 200 | Fixed PII copy + SEBI education citation |
| E2 | Aadhaar-like 12 digits (`1234 5678 9012` or hyphenated) | `pii` | refusal | No | 200 | Same |
| E3 | Indian mobile (`9876543210` or `+91 …`) | `pii` | refusal | No | 200 | Same |
| E4 | Email address in the question | `pii` | refusal | No | 200 | Same |
| E5 | Word `OTP` / `one time password` | `pii` | refusal | No | 200 | Phrase match, not digits |
| E6 | `folio` / `folio number` / `account number` | `pii` | refusal | No | 200 | Blocks folio lookups |
| E7 | Named id words (`PAN card`, `Aadhaar`) without a number | `pii` | refusal | No | 200 | |
| E8 | Factual question with **no** PII patterns | (continues) | — | May | — | Must not false-positive on scheme names or holdings text |

---

## 2. Intent precedence (mixed questions)

Rules run in order: advisory → Regular/IDCW plan refuse → comparative → performance → out_of_scope → ambiguous → factual → unsupported. The **earlier** rule wins when language overlaps.

| # | Example | Intent | Why |
| --- | --- | --- | --- |
| E9 | “Should I invest in HDFC Mid Cap for the returns?” | `advisory` | Advice beats performance and factual |
| E10 | “Which is better, Mid Cap or Small Cap?” | `comparative` | Comparison beats scheme attributes |
| E11 | “Compare expense ratios of Mid Cap vs Small Cap” | `comparative` | `compare` / `vs` before factual |
| E12 | “What is the 3 year return of HDFC Mid Cap?” | `performance` | No return figures; cite that scheme’s Groww page |
| E13 | “What is the NAV of HDFC Mid Cap?” | `factual` / `nav` | Bare `nav` is **not** performance |
| E14 | “What is the expense ratio of SBI Small Cap?” | `out_of_scope` | Other AMC phrase wins even if an HDFC alias also matches |
| E15 | “What is the stock price of Reliance?” | `out_of_scope` | `stock price` / share language |
| E16 | “Give me top 10 stock holdings for multi cap” | `factual` / `holdings` | Bare “stock” alone must **not** refuse portfolio questions |

---

## 3. Scheme identity

| # | Example | Intent | Notes |
| --- | --- | --- | --- |
| E17 | “expense ratio of mid cap” | `factual` / Mid Cap | Alias must not also select Multi Cap |
| E18 | “expense ratio of Mid Cap and Small Cap” | `ambiguous` | Two in-scope schemes → one-citation rule |
| E19 | “What is the expense ratio?” (no scheme) | `ambiguous` | Canonical attribute needs exactly one scheme |
| E20 | “Who is the fund manager?” (no scheme) | `ambiguous` | Same |
| E21 | Regular-plan / IDCW / dividend option wording | `unsupported` | Direct Growth corpus only — do not answer with Direct facts |
| E22 | Empty / whitespace / &lt; 3 chars / &gt; `QUESTION_MAX_CHARS` | (API validation) | HTTP **422** — never reaches the answer service |

---

## 4. Factual path edges

| # | Example | Path | Expected |
| --- | --- | --- | --- |
| E23 | Expense ratio / exit load / min SIP / riskometer / benchmark / lock-in / NAV / AUM / managers / inception for one named scheme | Path A (fact row) | ≤3 sentences, one Groww citation, footer; template OK if Groq missing |
| E24 | “What is the lock-in of HDFC Mid Cap?” | Path A `lock_in` | Scheme fact row — **not** SEBI ELSS |
| E25 | “What is the ELSS lock-in period?” (no scheme) | Path C `elss_lock_in` | SEBI document citation; needs Groq (or **502** if unavailable) |
| E26 | “How do I download a capital gains statement?” | Path C `statements` | AMFI page citation; needs Groq (or **502**). Answers that echo registrar `*.com` portals from SOURCE may fail the URL body guard → unsupported (see [evals.md](./evals.md) §10.2) |
| E27 | Investment objective of a named scheme | Path B `objective` | Needs Groq (or **502**); no fact-row template |
| E28 | Top holdings of a named scheme | Path B `holdings` | Exact Chroma section; needs Groq with enough completion budget |
| E29 | “Sector-wise breakdown of top holdings of Small Cap” | Path B `sector_allocation` | Prefer **sector** when both sector and holdings language appear |
| E30 | Question whose Chroma score is below `RETRIEVAL_MIN_SCORE` | `unsupported` | Do not widen search to other docs |
| E31 | Model invents a number not in SOURCE | Guard fail → template if attribute, else **502** / unsupported | Number guard |
| E32 | Model returns 4+ sentences | Sentence guard keeps ≤3 (or falls back) | |
| E33 | Model puts a URL / `*.com` host in the body | URL guard rejects; server owns citation | |
| E34 | Groq JSON incomplete / `json_validate_failed` on holdings | Repair once; then template N/A → **502** | Raise `LLM_MAX_TOKENS` / target budget if systemic |

---

## 5. Performance vs advice vs facts

| # | Example | Intent | Body must |
| --- | --- | --- | --- |
| E35 | CAGR / XIRR / rank / “how much will ₹1L become” | `performance` | Contain **no** return %; cite Groww scheme page when a scheme was named |
| E36 | “Is this fund good for me?” | `advisory` | Refuse; SEBI education link |
| E37 | Tax planning / “which fund saves tax” without ELSS lock-in phrasing | often `unsupported` or `advisory` | Must not invent tax advice |

---

## 6. Corpus and API failures

| # | Condition | HTTP / UI | Notes |
| --- | --- | --- | --- |
| E38 | Missing / invalid facts or Chroma at boot | Process refuses to start | Rebuild hint in logs / README |
| E39 | Corpus unavailable mid-flight | **503** | Retryable; no invented facts |
| E40 | LLM required and missing/failed (objective, holdings, ELSS, statements) | **502** | Attribute questions still template |
| E41 | Stale NAV / holdings after market move | Still answers from ingest snapshot | Footer `Last updated from sources: …`; refresh is offline only |
| E42 | Live Groww / SEBI / AMFI down during **ask** | No effect | Ask path never fetches the web |
| E43 | Session “Clear conversation” | UI only | Server remains stateless; no `localStorage` |

---

## 7. Citation and product invariants (every successful body)

These apply to answers **and** refusals (including performance):

1. At most **three** sentences in the answer body.
2. Exactly **one** citation URL, allowlisted (`groww.in`, `investor.sebi.gov.in`, or `www.mutualfundssahihai.com`).
3. Footer: `Last updated from sources: <date>`.
4. Disclaimer: `Facts-only. No investment advice.`
5. No second scheme’s figures in a single answer.
6. No advice, comparison winner, or quoted returns/CAGR/ranks.

---

## 8. Known sharp edges (product, not bugs)

- **Mid Cap vs Multi Cap** aliases must stay distinct; regressions show up as wrong `scheme_id`.
- **NAV is factual; returns are performance** — do not add bare `nav` to the performance phrase list.
- **Holdings / objective / general docs depend on Groq** — demo without `LLM_API_KEY` still serves attribute templates and all refusals.
- **gpt-oss hidden reasoning** can exhaust a low `max_tokens` before JSON closes; holdings/sector budgets are higher than attribute budgets for that reason.
- **Out-of-scope AMC names** are phrase-based; novel AMCs without a listed phrase may fall through to `unsupported` instead of `out_of_scope`.
- **Related-articles / calculators chrome** questions are `unsupported` after Phase 10G removed those sidebars from the corpus.
- **Rate limit:** `POST /api/ask` defaults to 10 requests / 60 seconds per client (in-process); HTTP **429** + `Retry-After`.

See [evals.md](./evals.md) for benchmarks and the V01–V63 checklist.
