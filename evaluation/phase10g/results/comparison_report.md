# Phase 10G — Corrected general-document corpus

**Production status: promoted.** `mf_faq_chunks` now holds the corrected **88** chunks.
Previous production (77) is recoverable from `data/backups/pre_10g_*` and Chroma
collection `mf_faq_chunks_backup_pre_10g`. Frozen Phase 10A `dataset.jsonl` is unchanged.

Staging collection `mf_faq_chunks_staging_10g` remains as the eval artifact that was
approved before promotion.

## Root cause (confirmed)

`_article_sections_from_html` collected only `heading.next_siblings`. Nested SEBI Bootstrap
layouts and AMFI `<strong>` section labels left every general-document chunk heading-only.
Body text was present in the saved httpx HTML; Playwright was not required.

## Extraction fix

- Document-order collection scoped to `article` / `main`
- Standalone `<strong>` / `<b>` labels treated as section headings
- Sidebar chrome (`Related Articles`, `Calculators`) excluded
- Trafilatura fallback when HTML sections are empty or thin vs recoverable article text
- Duplicate nested paragraphs deduplicated within a section

## Before / after chunk inventory

| Doc | Before | After | Notes |
| --- | ---: | ---: | --- |
| `elss-lock-in` | 5 heading-only | 8 answer-bearing | Same section slugs; some split `:0`/`:1` |
| `capital-gains-statement` | 2 heading-only (chrome) | 10 answer-bearing | Chrome removed; AMC/CAMS/KFintech/Online added |
| Scheme chunks | 70 | 70 | Texts + embeddings preserved |

Production collection count is now **88** (70 scheme + 18 general). Pre-promotion backup collection count is **77**.

### SEBI `elss-lock-in`

| Stage | chunk_id | chars | heading_only |
| --- | --- | ---: | --- |
| Before | `elss-lock-in:a-guide-to-elss-equity-linked-savings-scheme` | 46 | yes |
| Before | `elss-lock-in:meaning-of-elss` | 15 | yes |
| Before | `elss-lock-in:how-elss-works` | 14 | yes |
| Before | `elss-lock-in:benefits-of-elss` | 16 | yes |
| Before | `elss-lock-in:key-features-of-elss` | 20 | yes |
| After | `elss-lock-in:a-guide-to-elss-equity-linked-savings-scheme` | 616 | no |
| After | `elss-lock-in:meaning-of-elss` | 408 | no |
| After | `elss-lock-in:how-elss-works:0` | 426 | no |
| After | `elss-lock-in:how-elss-works:1` | 243 | no |
| After | `elss-lock-in:benefits-of-elss:0` | 430 | no |
| After | `elss-lock-in:benefits-of-elss:1` | 114 | no |
| After | `elss-lock-in:key-features-of-elss:0` | 413 | no |
| After | `elss-lock-in:key-features-of-elss:1` | 93 | no |

Source URL preserved: `https://investor.sebi.gov.in/elss.html`

Lock-in answer text is present in `meaning-of-elss` and `how-elss-works:0` (“lock-in period of three years”).

### AMFI `capital-gains-statement`

| Stage | chunk_id | chars | heading_only |
| --- | --- | ---: | --- |
| Before | `capital-gains-statement:calculators` | 11 | yes |
| Before | `capital-gains-statement:related-articles` | 16 | yes |
| After | `…:how-to-get-capital-gain-statement-for-mutual-funds:0` | 422 | no |
| After | `…:how-to-get-capital-gain-statement-for-mutual-funds:1` | 177 | no |
| After | `capital-gains-statement:mutual-fund-houses` | 251 | no |
| After | `capital-gains-statement:cams-portal:0` | 474 | no |
| After | `capital-gains-statement:cams-portal:1` | 233 | no |
| After | `capital-gains-statement:kfintech-portal:0` | 488 | no |
| After | `capital-gains-statement:kfintech-portal:1` | 78 | no |
| After | `capital-gains-statement:online-platforms:0` | 442 | no |
| After | `capital-gains-statement:online-platforms:1` | 96 | no |
| After | `capital-gains-statement:disclaimer` | 109 | no |

Source URL preserved: `https://www.mutualfundssahihai.com/en/how-get-capital-gain-statement-mutual-funds`

Download instructions are present under Mutual Fund Houses / CAMS / KFintech / Online Platforms.

Removed chrome ids (no body on source page beyond sidebar labels):
`capital-gains-statement:calculators`, `capital-gains-statement:related-articles`.

## Chunk ID mapping (10A → 10G)

| Old id | New ids |
| --- | --- |
| `elss-lock-in:a-guide-to-elss-…` | same id (body restored) |
| `elss-lock-in:meaning-of-elss` | same id (body restored) |
| `elss-lock-in:how-elss-works` | `how-elss-works:0`, `how-elss-works:1` |
| `elss-lock-in:benefits-of-elss` | `benefits-of-elss:0`, `benefits-of-elss:1` |
| `elss-lock-in:key-features-of-elss` | `key-features-of-elss:0`, `key-features-of-elss:1` |
| `capital-gains-statement:calculators` | removed (chrome) |
| `capital-gains-statement:related-articles` | removed (chrome) |
| — | new AMFI section ids listed above |

Updated Path C gold lives in `evaluation/phase10g/path_c_gold.py` (validated against staging chunk text). Frozen `evaluation/baseline/dataset.jsonl` was not rewritten.

## Path C evaluation (Top K = 4, min score = 0.45, BGE-small)

| Metric | 10A (heading-only) | 10G staging |
| --- | ---: | ---: |
| Hit Rate@4 | 0.80 (8/10 with gold) | **1.00** |
| Hit Rate@1 | 0.70 | **0.92** |
| Precision@4 | 0.25 | **0.58** |
| Recall@4 | 0.75 | **0.69** |
| MRR | 0.75 | **0.96** |
| Answer-bearing context | **0.00** (0/14 supported) | **1.00** (12/12 with markers) |

Recall@4 can fall slightly when gold sets grow (split sections + download portals) while Top K stays 4.

### Remaining failure

- **GD11** — “What related articles are listed…?” Gold is empty after chrome removal; retrieval still returns on-topic download chunks (false retrieval on empty gold). **Tracked for Phase 10D** as unsupported-query routing (do not restore chrome chunks).

Full per-question rows: `evaluation/phase10g/results/path_c_eval.json`.
Side-by-side source text + chunks: `evaluation/phase10g/results/staging_corpus.json`.
Promotion report: `evaluation/phase10g/results/promotion_report.json`.

## Regression suite (post-promotion)

```text
237 passed
```

`test_eval_v55_meta` now asserts `GET /api/meta` returns the full 5-question `EXAMPLES` tuple.

## Artifacts

| Path | Purpose |
| --- | --- |
| `evaluation/phase10g/results/staging_chunks.parquet` | 70 scheme + 18 corrected general chunks |
| `evaluation/phase10g/results/staging_corpus.json` | mapping + original text + chunks |
| `evaluation/phase10g/results/path_c_eval.json` | Path C metrics |
| Chroma collection `mf_faq_chunks_staging_10g` | staging index (production untouched) |
