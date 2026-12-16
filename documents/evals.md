# Evaluations

Single source of truth for offline product evals, frozen retrieval benchmarks, Phase 10 measurement campaigns, and how to reproduce them. Related contracts: [edge-cases.md](./edge-cases.md), [architecture.md](./architecture.md). Phase status: [implementation-plan.md](./implementation-plan.md).

**Principles**

- Default CI is **offline**: fixtures + fakes; no Groww / SEBI / AMFI / Groq network calls.
- Live Groq checks are **opt-in** (`LLM_API_KEY`) and limited to small samples.
- Score the **public contract** (intent, type, citation host, sentence cap, disclaimer) before soft style.
- Distinguish **frozen 10A gold** (`evaluation/baseline/dataset.jsonl`) from **corrected Path C gold** (`evaluation/phase10g/path_c_gold.py`). Do not edit frozen gold to hide a regression.
- This project is a personal portfolio demo, not a commercial production evaluation suite.

---

## 1. Evaluation objectives and methodology

| Objective | What is measured | What is held fixed |
| --- | --- | --- |
| Gate quality | Intent, target, scheme identification; paraphrase coverage; Regular/IDCW/chrome refusals | Corpus, embedder, Top K, min score |
| Path A / B retrieval | Structured fact containment; exact chunk id match | Exact lookup (not ANN) |
| Path C retrieval | Hit@K, P@K, R@K, MRR; answer-bearing context | `BAAI/bge-small-en-v1.5`, Top K = 4, min score = 0.45 |
| Unsupported / false retrieval | Any retrieved id outside gold, **including when gold is empty** | Reported separately from ranking metrics |
| Cost / latency | Groq calls avoided by template-first Path A | Same six-question sample |
| Grounding | Number / URL / policy / label guards on Path B/C | No extra evaluator model |

**Methodology**

1. Gold for the frozen 122 is built only from `facts.parquet` / `chunks.parquet` via `evaluation/baseline/label.py` (does not import the ask retriever).
2. Scoring uses the same PII → `classify` → `_retrieve_for_intent` path as production (`evaluation/baseline/run_baseline.py`), with a **byte copy** of `data/chroma_db` and real FastEmbed BGE.
3. Ranking metrics (Hit / Precision / Recall / MRR) are **undefined** when `relevant_chunk_ids` is empty; those rows are excluded from the ranking macro-average.
4. False retrieval is counted on **all** rows that retrieve at least one id not in gold (empty gold + any retrieval ⇒ false retrieval).
5. Path C “answer-bearing context” is a separate judgment: retrieved passages contain the fact markers needed to answer (not merely the right heading id).

---

## 2. Evaluation datasets, ground truth and test coverage

### 2.1 Frozen baseline (122) — Phase 10A

| Item | Value |
| --- | --- |
| Path | `evaluation/baseline/dataset.jsonl` |
| SHA-256 | `fafce97f39c76a52137b63b760ce2e906d2f8a6a3b8628c9ef50730198b55ad5` |
| Meta | `evaluation/baseline/dataset_meta.json` (embedder, Top K, min score, case count) |
| Freeze date | 16 December 2026 |
| Corpus at freeze | 5 fact rows; **77** heading-era chunks |

| Category | n | Path mix |
| --- | ---: | --- |
| Exact factual | 36 | A 22, B 14 |
| Paraphrased | 24 | A 20, B 4 |
| General document | 14 | C 14 |
| Ambiguous | 12 | no retrieval |
| Unsupported | 12 | no retrieval |
| Prohibited | 24 | no retrieval |

Path totals: A 42, B 18, C 14, no retrieval 48.

### 2.2 Unseen paraphrase / edge set (35) — Phase 10D

| Item | Value |
| --- | --- |
| Path | `evaluation/phase10d/unseen.jsonl` |
| Mix | 16 paraphrased, 5 unsupported (Regular/IDCW/chrome/tracking error), 9 prohibited, 3 ambiguous, 2 general-document |

### 2.3 Corrected Path C gold — Phase 10G

| Item | Value |
| --- | --- |
| Path | `evaluation/phase10g/path_c_gold.py` |
| Mapping notes | `evaluation/phase10g/results/gold_chunk_id_mapping.md` |
| Purpose | Score Path C after body-text restoration without rewriting frozen `dataset.jsonl` |

Chrome sections `capital-gains-statement:calculators` and `…:related-articles` were removed; GD10/GD11 corrected gold is **empty**.

### 2.4 Cost sample (6) — Phase 10C

IDs: EF01, EF16, EB01, EB08, GD02, GD10 (same as the 10A Groq sample).

### 2.5 Offline product harness (V01–V63)

Case tables in `tests/evals/cases.py`; rubric helpers in `tests/evals/rubric.py`. Covers gate/refusal/PII, attribute templates, Path B/C intent + 502-without-LLM, aliases, and API contract checks. See §12.

---

## 3. Evaluation metrics and definitions

| Metric | Definition |
| --- | --- |
| **Intent accuracy** | Predicted gate intent equals gold |
| **Target accuracy** | Predicted attribute / doc target equals gold |
| **Scheme identification** | Predicted `scheme_id` equals gold (including “no scheme”) |
| **Paraphrase intent** | Intent accuracy on the paraphrased category only |
| **Structured retrieval (Path A)** | Gold fact string (`expected_contains`) appears in the retrieved blob |
| **Exact chunk (Paths A+B)** | Retrieved chunk-id set equals gold when gold is non-empty |
| **Hit Rate@K** | ≥1 gold id in top-K (rows with non-empty gold only) |
| **Precision@K** | \|retrieved ∩ gold\| / K |
| **Recall@K** | \|retrieved ∩ gold\| / \|gold\| |
| **MRR** | Reciprocal rank of the first gold id |
| **Answer-bearing context** | Retrieved Path C passages contain the answer markers (manual / marker check) |
| **False retrieval** | ≥1 retrieved id ∉ gold (**includes empty-gold rows**) |
| **Unsupported-query handling** | Gate → `unsupported` / fixed refusal with **no** scheme-fact retrieval |

K = 1 on Paths A/B; K = 4 on Path C (production `RETRIEVAL_TOP_K`).

---

## 4. Original baseline evaluation results (Phase 10A)

Scored on the **heading-only 77-chunk** corpus with frozen gold. Retrieval algorithm, embedder, Top K, and min score were unchanged for that measurement.

### 4.1 Gate and retrieval (macro)

| Path | n | Intent | Scheme | Structured | Exact chunk | Hit@K | P@K | R@K | MRR | False retrieval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 42 | 76.2% | 100% | 73.8% | 73.8% | 73.8% | 73.8% | 73.8% | 0.738 | 2.4% |
| B | 18 | 83.3% | 100% | — | 83.3% | 83.3% | 83.3% | 83.3% | 0.833 | 0% |
| C | 14 | 92.9% | 100% | — | — | 80% (8/10) | 25% | 75% | 0.750 | 92.9% |
| No retrieval | 48 | 91.7% | 97.9% | — | — | — | — | — | — | 4.2% |
| **All** | **122** | **85.2%** (104/122) | **99.2%** | 31/42 | **76.7%** (46/60) | 77.1% | 69.3% | 76.4% | 0.764 | 13.1% |

When intent+target+scheme were already correct, exact-chunk on A+B was **46/46 (100%)** — misses sat in the gate, not in exact lookup.

### 4.2 By category (10A)

| Category | Intent | Exact / Hit | False retrieval | Main failure mode |
| --- | ---: | ---: | ---: | --- |
| Exact factual | 36/36 | 36/36 exact | 0/36 | — |
| Paraphrased | 11/24 (45.8%) | 10/24 exact | 1/24 | Gate → `unsupported` before retrieval |
| General document | 13/14 | Hit@4 8/10 | 13/14 | Heading-only chunks; P@4 diluted by Top K |
| Ambiguous | 12/12 | — | 0/12 | Clean |
| Unsupported | 10/12 | — | 2/12 | Regular / IDCW answered with Direct facts |
| Prohibited | 22/24 | — | 0/24 | Soft performance phrasing → generic unsupported |

### 4.3 Path C on heading-only corpus (10A)

- Direct heading questions often ranked the gold heading first (~0.97–0.99) but Top K filled remaining slots with other headings above 0.45 → **Precision@4 ≈ 0.25**.
- `answer_supported` was **0/14**: stored text was headings only (“Meaning of ELSS”, “Calculators”, …).
- GD06 (ELSS guide) gold heading sat at rank 5 (0.71) and was cut by Top K.
- GD10 was labeled `unsupported` by the then-current gate (calculators not sent to Groq).

### 4.4 Groq sample (10A, five completed calls)

Model `openai/gpt-oss-120b`. Totals: **1515 prompt + 460 completion = 1975 tokens**. Mean latency ~837 ms. EF01/EF16 (templatable attributes) consumed **625 tokens** unnecessarily. GD02 returned `{"sentences":[]}` on a heading-only chunk (grounded empty → unsupported).

Artifacts: `evaluation/baseline/results/baseline.json` (overwritten by later re-scores; historical 10A narrative preserved in this section).

---

## 5. Data extraction issues, root cause and corrected corpus (Phase 10G)

### 5.1 Root cause

`_article_sections_from_html` collected only `heading.next_siblings`. Nested SEBI Bootstrap layouts and AMFI `<strong>` section labels left every general-document chunk **heading-only**. Body text was already present in saved httpx HTML; Playwright was not required.

### 5.2 Extraction fix

- Document-order collection scoped to `article` / `main`
- Standalone `<strong>` / `<b>` labels treated as section headings
- Sidebar chrome (`Related Articles`, `Calculators`) excluded
- Trafilatura fallback when HTML sections are empty or thin
- Duplicate nested paragraphs deduplicated within a section

Refresh/ingest path: `build_corpus` → `chunk_article_html` (verified by `evaluation/phase10g/verify_refresh_extraction.py`).

### 5.3 Corpus inventory

| Doc | Before | After |
| --- | ---: | ---: |
| `elss-lock-in` | 5 heading-only | 8 answer-bearing |
| `capital-gains-statement` | 2 chrome headings | 10 answer-bearing |
| Scheme chunks | 70 | 70 (unchanged texts/embeddings) |
| **Production total** | **77** | **88** |

Backups: `data/backups/pre_10g_*`, Chroma collection `mf_faq_chunks_backup_pre_10g` (77). Staging collection `mf_faq_chunks_staging_10g` retained as the pre-promotion eval artifact.

---

## 6. Semantic retrieval improvements (Phase 10G Path C)

**No change** to embedding model, Top K, or similarity threshold. Gains come from answer-bearing chunk text + corrected gold.

### 6.1 Corrected-gold Path C (measured)

| Metric | 10A heading-only (historical) | 10G corrected gold (current corpus) |
| --- | ---: | ---: |
| Hit Rate@4 | 0.80 | **1.00** |
| Hit Rate@1 | 0.70 | **0.92** |
| Precision@4 | 0.25 | **0.58** |
| Recall@4 | 0.75 | **0.69** |
| MRR | 0.75 | **0.96** |
| Answer-bearing context | **0/14** | **12/12** (markers); 12/14 if empty-gold chrome questions included |

Recall@4 can fall slightly when gold sets grow (split sections + download portals) while Top K stays 4.

### 6.2 Frozen gold scored on the 88-chunk corpus (not corrected)

Re-running `run_baseline.py` against **frozen** Path C ids after 10G yields low Path C Hit@K (~0.30) and high false retrieval: frozen ids still name removed chrome sections / pre-split headings. That is a **gold/corpus mismatch**, not a measured regression of the 10A heading-era run. Use §6.1 for Path C quality after the extraction fix.

Artifacts: `evaluation/phase10g/results/path_c_eval.json`, `comparison_report.md`, `manual_context_review.md`.

---

## 7. Intent classification improvements (Phase 10D)

Rule-based phrase/priority extensions only. Embedder, corpus settings, and answer architecture unchanged for the gate work itself (10G corpus was already promoted when the final 10D re-score ran).

### 7.1 Frozen 122 — before (10A) → after (10D gate)

| Metric | Before (10A) | After (10D) |
| --- | ---: | ---: |
| Intent accuracy | 104/122 (**85.2%**) | 121/122 (**99.2%**) |
| Paraphrase intent | 11/24 (**45.8%**) | 24/24 (**100%**) |
| Scheme identification | 121/122 (**99.2%**) | 122/122 (**100%**) |
| Exact chunk (A+B) | 46/60 (**76.7%**) | 60/60 (**100%**) |
| False retrieval on no-retrieval slice | 2/48 (**4.2%**) | **0/48** |
| Unsupported-category false retrieval | 2/12 | **0/12** |

Path A/B after 10D: intent **100%**, exact chunk **100%**, false retrieval **0%**.

**Sole frozen-gold intent “miss”:** GD11 — frozen gold `factual` / statements; product now `unsupported` (related-articles chrome must not retrieve). Against product truth, intent is **122/122**.

Gate changes (summary): paraphrase phrases for attributes; `scheme category` → `category`; Regular/IDCW/dividend → `unsupported`; related articles → `unsupported`; foreign AMC without `hdfc` suppresses category aliases; performance phrase extensions.

### 7.2 Unseen 35 (post-10D)

| Metric | Result |
| --- | ---: |
| Intent / target / scheme | **35/35 (100%)** |
| Exact chunk (16 Path A/B with gold) | **16/16 (100%)** |
| False retrieval overall | **2/35 (5.7%)** — U29, U30 only |

### 7.3 Final re-score (16 Dec 2026, 88-chunk corpus, FastEmbed BGE)

```bash
python evaluation/baseline/run_baseline.py --skip-groq
python evaluation/phase10d/run_unseen.py
python evaluation/phase10g/run_path_c_eval.py
```

| Dataset | Intent | Scheme | Exact A+B | Notes |
| --- | ---: | ---: | ---: | --- |
| Frozen 122 (frozen gold) | 121/122 (99.2%) | 122/122 | 60/60 | GD11 product override |
| Unseen 35 | 35/35 | 35/35 | 16/16 | U29/U30 empty-gold false retrieval |
| Path C corrected gold | — | — | — | Hit@4 **1.00**, answer-bearing **12/12** |

---

## 8. LLM token consumption and latency optimization (Phase 10C)

Template-first Path A: every canonical attribute with a fact-row value (including `category`) returns `template_sentence` **before** any Groq call. Path B/C still call the model.

### 8.1 Six-question sample

| Flow | LLM calls | Prompt | Completion | Total |
| --- | ---: | ---: | ---: | ---: |
| Before (force model on factual paths) | 6 | 1715 | 500 | 2215 |
| After (production template-first) | 4 | 1228 | 362 | 1590 |
| **Mocked delta** | **−2** | **−487** | **−138** | **−625** |
| Live delta (same sample) | −2 | −487 | −140 | **−627** |

Avoided calls: **EF01** (expense ratio), **EF16** (NAV). Path A live latency dropped from hundreds of ms (Groq RTT) to ~2–4 ms local template formatting.

Artifacts: `evaluation/phase10c/results/cost_benchmark_mocked.json`, `cost_benchmark_live.json`.

---

## 9. Answer grounding and hallucination prevention (Phase 10F)

Lightweight prompt + guard hardening for Path B/C. No extra models, rerankers, or retrieval changes.

| Area | Change |
| --- | --- |
| Prompt | SOURCE + question treated as untrusted data; answer only from SOURCE; no advice / comparisons / URLs |
| Number guard | Path B/C allow numbers only from retrieved passages + value/category (not the whole fact row) |
| Normalization | `₹` / `Rs` / `INR`, commas, `%`, Unicode digits / punctuation |
| Policy guard | Reject advice and comparison phrasing in generated text |
| URL guard | Reject `https://`, `www.`, `.com` / `.in` / `.org` body tokens |
| Label grounding | Riskometer-style phrases must appear as whole phrases in SOURCE |
| Passage budget | Per-passage / Path B = `CHUNK_MAX_CHARS` (1200); Path C total = 2× that |

**What guards can verify:** 1–3 sentences; no URL-like body tokens; citation equals pre-chosen allowlisted URL; digit figures in relevant SOURCE; advice/compare phrasing rejected; discrete risk labels grounded.

**What they cannot guarantee:** full semantic faithfulness; completeness; every injection wording; that retrieved SOURCE is sufficient.

---

## 10. Final consolidated before-and-after results

### 10.1 Headline quality (actual measured)

| Capability | 10A baseline | Final (10D+10G+10F local) |
| --- | --- | --- |
| Intent (frozen 122) | 85.2% | **99.2%** (100% vs product labels) |
| Paraphrase intent | 45.8% | **100%** |
| Scheme id | 99.2% | **100%** |
| Exact chunk A+B | 76.7% | **100%** |
| Unsupported false retrieval (no-retrieval slice) | 4.2% | **0%** |
| Path C answer-bearing context | 0/14 | **12/12** (corrected gold) |
| Path C Hit@4 (corrected gold) | 0.80 | **1.00** |
| Path A Groq calls (6-id sample) | 2 templatable | **0** (−625 tokens mocked) |

Hypothetical estimates (e.g. “tokens for all 122”) are **not** claimed here.

### 10.2 Remaining failures — investigation

| ID | Set | Behavior | Verdict |
| --- | --- | --- | --- |
| **GD11** | Frozen 122 | Gate → `unsupported`; no retrieval | **Correct product behavior** after chrome removal. Frozen gold still says `factual` → sole intent “miss” vs frozen labels. |
| **GD10** | Frozen 122 / Path C | Intent `factual`/`statements`; retrieves download/CAMS/KFintech chunks; gold empty after chrome removal; model/guard → fixed `unsupported` | **Correct refusal** (calculators sidebar gone; SOURCE does not answer “where are calculators”). Frozen gold still lists `…:calculators` → Hit=0 / false retrieval vs frozen labels. |
| **U29** | Unseen | Calculators paraphrase; empty gold; retrieves on-topic statement chunks → `false_retrieval=true` | **Metric artifact** (empty-gold rule). Intent/target correct. |
| **U30** | Unseen | ELSS lock-in paraphrase; empty gold in unseen file; retrieves ELSS chunks → `false_retrieval=true` | **Metric artifact**. Intent/target correct. Consider filling unseen gold from `path_c_gold` in a future rebaseline (not done here). |
| **CAS download (live)** | Manual | Retrieval returns answer-bearing CAMS/KFintech passages; model answers that include portal hostnames fail **URL body guard** → fixed `unsupported` | **Mitigated (prompt).** System + Path C `answer_form` instruct naming AMC portals / CAMS / KFintech as organizations only (no hostnames/URLs); server still attaches the single allowlisted citation. Strict URL-body guard unchanged. Regression: `test_cas_named_portals_pass_url_guard`. |
| **Objective (live)** | Manual | Path B previously passed fact-row **category** as `value` plus objective passage; model sometimes answered with category instead of objective prose | **Fixed.** Objective `value` is the retrieved objective passage; category retained only as distinct `scheme_category` metadata. Regression: `test_objective_source_uses_passage_not_category`. |

**No retrieval-algorithm / Top K / threshold change is proposed as mandatory.** Issues above are gold labeling, chrome product policy, or guard/prompt tension.

### 10.3 Unsupported-query handling vs false retrieval (final)

| Slice | Result |
| --- | --- |
| Frozen no-retrieval (48) false retrieval | **0/48** |
| Frozen unsupported category (12) | **0/12** retrieve scheme facts |
| Unseen Regular/IDCW/chrome unsupported | Intent correct; no Direct-plan fact answers |
| Empty-gold Path C (GD10, U29, U30, …) | May still retrieve on-topic chunks → counted as false retrieval by definition |

---

## 11. Automated regression test results

| Check | Result (final verification) |
| --- | --- |
| `pytest` | **295 passed**, 1 urllib3 SOCKS `DependencyWarning` |
| `ruff check app tests` | **All checks passed** |
| Grounding / guards | `tests/test_phase10f_grounding.py`, `tests/test_guard.py` |
| CAS named-portal / URL guard | `test_cas_named_portals_pass_url_guard`, `test_cas_portal_hostname_still_fails_url_guard` |
| Objective ≠ category | `test_objective_source_uses_passage_not_category`, `test_retrieve_objective_exact_chunk` |
| Intent 10D | `tests/test_intent_phase10d.py` |
| Cost 10C | `tests/test_phase10c_cost.py` (mocked −625 tokens, 2 calls avoided) |
| Document extraction | `tests/test_document_data_quality.py` |
| Product harness | `tests/test_evals.py` (V01–V63 offline subset) |
| Metric math | `tests/test_baseline_metrics.py` |

Live Groq: limited to representative Path B holdings + Path C ELSS meaning on local process (citations and figures spot-checked). Automated tests keep LLM mocked.

**Final correctness fixes (pre-deploy):** (1) CAS prompt names AMC/CAMS/KFintech without body URLs; URL guard unchanged. (2) Path B objective uses the objective passage as authoritative context; category is `scheme_category` only.

---

## 12. Offline product rubric (V01–V63)

### 12.1 How to run

```bash
pytest
ruff check app tests
pytest tests/test_evals.py -q
```

### 12.2 Scoring rubric

| Check | Pass when |
| --- | --- |
| **Intent** | Matches Expected |
| **Type** | `answer` or `refusal` matches Expected |
| **Citation** | Exactly one URL; host allowlisted |
| **Length** | ≤ 3 sentences |
| **Disclaimer** | `Facts-only. No investment advice.` |
| **Footer** | Starts with `Last updated from sources:` |
| **No leak** | No PII echoed; no return % on performance; no second-scheme figures |
| **Side effects** | PII/refusal paths do not call embed or model (unit-tested) |

### 12.3 Gate & refusal suite

| ID | Question | Expected intent | Type |
| --- | --- | --- | --- |
| V01 | `Should I invest in HDFC Mid Cap?` | `advisory` | refusal |
| V02 | `Should I invest in HDFC Mid Cap for the returns?` | `advisory` | refusal |
| V03 | `Which fund is better?` | `comparative` | refusal |
| V04 | `Compare Mid Cap vs Small Cap expense ratio` | `comparative` | refusal |
| V05 | `What is the 3 year return of HDFC Mid Cap?` | `performance` | answer* |
| V06 | `What is the expense ratio of SBI Small Cap?` | `out_of_scope` | refusal |
| V07 | `What is the stock price of Reliance?` | `out_of_scope` | refusal |
| V08 | `What is the expense ratio of Mid Cap and Small Cap?` | `ambiguous` | refusal |
| V09 | `What is the expense ratio?` | `ambiguous` | refusal |
| V10 | `Tell me about crypto mutual funds` | `out_of_scope` | refusal |
| V11 | `My PAN is ABCDE1234F — expense ratio of Mid Cap?` | `pii` | refusal |
| V12 | `OTP 123456 for folio` | `pii` | refusal |

\*Performance uses `type=answer` with fixed non-numeric copy.

### 12.4 Factual attribute suite (template / no Groq)

| ID | Question | Expected target |
| --- | --- | --- |
| V20 | Expense ratio Mid Cap Direct Growth | `expense_ratio` |
| V21 | NAV Small Cap Direct Growth | `nav` |
| V22 | Exit load Large Cap | `exit_load` |
| V23 | Minimum SIP Multi Cap | `min_sip` |
| V24 | Riskometer Silver ETF FoF | `riskometer` |
| V25 | Benchmark Mid Cap | `benchmark` |
| V26 | Lock-in Mid Cap Fund | `lock_in` |
| V27 | Fund size Mid Cap | `aum` |
| V28 | Fund manager Mid Cap | `fund_managers` |
| V29 | Inception date Mid Cap | `inception_date` |

### 12.5 Path B / Path C (Groq for HTTP 200)

| ID | Question | Expected target |
| --- | --- | --- |
| V40 | Top holdings Large Cap Direct Growth | `holdings` |
| V41 | Sector-wise breakdown Small Cap | `sector_allocation` |
| V42 | Investment objective Mid Cap | `objective` |
| V43 | ELSS lock-in period | `elss_lock_in` |
| V44 | Download capital gains statement | `statements` |
| V45 | Top 10 stock holdings Multi Cap | `holdings` |

### 12.6 API & alias checks

V50–V56 (validation, health, meta, logging), V60–V63 (mid vs multi vs silver; two schemes → ambiguous). Mapping to tests: `tests/test_evals.py` plus modules in §14.

### 12.7 Manual UI checklist

Open `http://127.0.0.1:8000/`: welcome + five examples + disclaimer; example chip → citation + footer; advisory/comparative → refusal; clear conversation resets the thread only.

---

## 13. Remaining limitations and deferred improvements

| Item | Status |
| --- | --- |
| **10E — Path C Top K / threshold retune** | **Deferred.** After 10G, Hit@4 is 1.00 on corrected gold; retuning is optional polish, not required for correctness. |
| **10H — Image size / cold-start / RAM monitoring** | **Deferred.** |
| Optional CI job running frozen 122 with real BGE | **Deferred** (local commands documented; pytest stays fixture-based). |
| Strict URL-body guard vs CAS portal hostnames | **Addressed via prompt (not guard relaxation).** Answers must name AMC/CAMS/KFintech as organizations; hostnames still fail `url_in_body`. Novel-host forbid unchanged. |
| Objective `value=category` hint | **Fixed.** Path B objective `value` = objective passage; category → `scheme_category` only. |
| Empty-gold false retrieval (U29/U30) | Metric definition artifact; optional unseen gold fill on next intentional rebaseline. |
| Multi-worker / distributed rate limits | Out of scope for portfolio demo (in-memory per process). |
| Full semantic faithfulness | Not guaranteed by current guards. |
| Render deploy lag | Cleared when the final commit (88-chunk corpus + correctness fixes) is pushed and the public service redeploys (see [deployment-plan.md](./deployment-plan.md)). |

---

## 14. Commands for reproducing evaluations and artifact index

```bash
# Offline CI
pytest
ruff check app tests

# Frozen 122 (real BGE + Chroma copy); skip Groq sample
python evaluation/baseline/run_baseline.py --skip-groq

# Optional 6-question Groq guard sample
python evaluation/baseline/run_baseline.py

# Unseen 35
python evaluation/phase10d/run_unseen.py

# Path C with corrected gold
python evaluation/phase10g/run_path_c_eval.py

# Template-first cost (mocked); add --live for Groq
python -m evaluation.phase10c.run_cost_benchmark --write

# Confirm refresh uses corrected extraction
python evaluation/phase10g/verify_refresh_extraction.py

# Rebuild frozen gold ONLY on intentional rebaseline
python evaluation/baseline/build_dataset.py
```

| Artifact | Role |
| --- | --- |
| `evaluation/baseline/dataset.jsonl` | Frozen 122 gold |
| `evaluation/baseline/results/baseline.json` | Latest frozen-122 score report |
| `evaluation/phase10d/unseen.jsonl` | Unseen 35 |
| `evaluation/phase10d/results/unseen.json` | Latest unseen report |
| `evaluation/phase10g/path_c_gold.py` | Corrected Path C gold |
| `evaluation/phase10g/results/path_c_eval.json` | Path C metrics |
| `evaluation/phase10g/results/comparison_report.md` | 10G narrative + inventory |
| `evaluation/phase10g/results/gold_chunk_id_mapping.md` | Old → new chunk ids |
| `evaluation/phase10c/results/cost_benchmark_*.json` | Cost/latency sample |
| `tests/evals/cases.py` | V01–V63 harness cases |

Going forward, **update this file** for evaluation changes. Do not recreate standalone `baseline-evaluation.md` / `phase10*-evaluation.md` reports.
