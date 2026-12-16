# Phase 10G — Manual retrieved-context review

Reviewed the full retrieved passages (Top K = 4) for every Path C case that
has answer markers, without relying only on keyword hits. Staging collection
`mf_faq_chunks_staging_10g`; embedding model / Top K / min score unchanged.

| ID | Question | Sufficient & accurate? | Notes |
| --- | --- | --- | --- |
| GD01 | ELSS lock-in period | Yes | Rank-1 How ELSS Works states lock-in of three years; Meaning repeats it. |
| GD02 | Meaning of ELSS | Yes | Rank-1 Meaning defines 80% equity + Section 80C + three-year lock-in. |
| GD03 | How ELSS works | Yes | Guide + Meaning cover equity, 80C, and lock-in mechanism (primary How section also in gold). |
| GD04 | Benefits of ELSS | Yes | Rank-1 Benefits lists tax savings, wealth creation, discipline, flexibility. |
| GD05 | Key features of ELSS | Yes | Rank-1 Features covers equity exposure, ₹500 minimum, risk, growth/dividend. |
| GD06 | Guide to ELSS | Yes | Rank-1 Guide chunk is the Section 80C overview body (no longer heading-only). |
| GD07 | Lock-in paraphrase | Yes | Meaning + How ELSS Works both state three-year lock-in. |
| GD08 | Download capital gains statement | Yes | CAMS / KFintech / intro chunks include concrete download steps. |
| GD09 | Get capital gain statement | Yes | Same download portals with form + email delivery steps. |
| GD12 | CAS download | Yes | CAMS portal steps + AMC folio download path present. |
| GD13 | Explain ELSS | Yes | Guide + Meaning provide a complete definitional answer. |
| GD14 | Account statement process | Yes | KFintech / CAMS capital-gain statement steps answer the process question. |

Empty-gold cases (not answer-bearing by design after chrome removal):

| ID | Outcome |
| --- | --- |
| GD10 | Calculators sidebar removed; no gold chunk. |
| GD11 | Related Articles sidebar removed; retrieval still returns on-topic download chunks (false retrieval). Tracked for Phase 10D unsupported-query routing. |

**Verdict:** 12/12 answer-bearing cases have sufficient, accurate retrieved context to answer the question.
