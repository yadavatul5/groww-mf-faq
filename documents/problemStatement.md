# Problem Statement: Mutual Fund FAQ Assistant (Facts-Only Q&A)

The objective of this project is to build a facts-only FAQ assistant for mutual fund schemes, using **Groww** as the reference product context. The assistant answers objective, verifiable queries related to mutual funds by retrieving information exclusively from official public sources, such as AMC (Asset Management Company) websites, AMFI, and SEBI.

The system must strictly avoid providing investment advice, opinions, or recommendations. Every response must include a single, clear source link and adhere to defined constraints around clarity, accuracy, and compliance.

## Overview

Retail investors and support teams repeatedly ask factual questions about mutual fund schemes. Those answers exist in official documents, but they are scattered across AMC sites, AMFI, SEBI materials, and scheme pages.

This project builds a lightweight Retrieval-Augmented Generation (RAG) assistant that:

- Answers only factual, verifiable mutual fund queries
- Grounds every answer in a curated official corpus
- Cites a source on every response
- Refuses advisory, comparative, and performance-advice questions
- Stays within explicit privacy and compliance limits

Groww is the product context for how retail investors look up scheme details. The assistant is designed around that journey: a user asks a factual scheme question and receives a short, source-backed answer, or a clear refusal when the question asks for advice.

## Objective

Design and implement a lightweight RAG-based assistant that:

- Answers factual queries about mutual fund schemes
- Uses a curated corpus of official documents
- Provides concise, source-backed responses

## Target Users

- **Retail investors** comparing mutual fund schemes
- **Customer support and content teams** handling repetitive mutual fund queries

## Scope of Work

### 1. Corpus Definition

- Select **one** Asset Management Company (AMC)
- Use the Groww scheme URLs below as the corpus source (covering categories such as large-cap, flexi-cap, and ELSS)
- The listed schemes are HDFC mutual fund schemes:

| # | Scheme (as listed on Groww) | Source URL |
| --- | --- | --- |
| 1 | HDFC Mid Cap Fund Direct Growth | [https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth](https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth) |
| 2 | HDFC Small Cap Fund Direct Growth | [https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth](https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth) |
| 3 | HDFC Large Cap Fund Direct Growth | [https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth](https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth) |
| 4 | HDFC Silver ETF FoF Direct Growth | [https://groww.in/mutual-funds/hdfc-silver-etf-fof-direct-growth](https://groww.in/mutual-funds/hdfc-silver-etf-fof-direct-growth) |
| 5 | HDFC Multi Cap Fund Direct Growth | [https://groww.in/mutual-funds/hdfc-multi-cap-fund-direct-growth](https://groww.in/mutual-funds/hdfc-multi-cap-fund-direct-growth) |

The selected AMC is therefore **HDFC Mutual Fund**. The in-scope schemes are the five listed above.

### 2. FAQ Assistant Requirements

The assistant must answer facts-only queries, such as:

- Expense ratio of a scheme
- Exit load details
- Minimum SIP amount
- ELSS lock-in period
- Riskometer classification
- Benchmark index
- NAV (snapshot from last scheduled refresh, with as-of date; weekday corpus job)
- Fund size / AUM
- Fund manager(s)
- Inception / launch date
- Top holdings and sector-wise allocation (reindexed when source text changes or on the weekly force pass)
- Process to download statements or capital gains reports

Each factual response must:

- Be limited to a maximum of **3 sentences**
- Include **exactly one** citation link
- Include the footer: `Last updated from sources: <date>`

### 3. Refusal Handling

The assistant must refuse non-factual or advisory queries, such as:

- “Should I invest in this fund?”
- “Which fund is better?”

Refusal responses should:

- Be polite and clearly worded
- Reinforce the facts-only limitation
- Provide a relevant educational link (for example, an AMFI or SEBI resource)

### 4. User Interface (Minimal)

The solution should include a simple interface with:

- A welcome message
- Three example questions
- A visible disclaimer: `Facts-only. No investment advice.`

## Constraints

### Data and Sources

- Use the five Groww scheme URLs above as the **scheme corpus** (fetch + cite)
- Keep SEBI / AMFI pages for ELSS lock-in and capital-gains statement topics
- Do not use blogs, Value Research, Moneycontrol, or similar third-party sites
- Do not quote returns / CAGR / ranks; refuse advice and comparisons

The five Groww scheme URLs are the required scheme source list for this project.

### Privacy and Security

Do not collect, store, or process:

- PAN or Aadhaar numbers
- Account numbers
- OTPs
- Email addresses or phone numbers

### Content Restrictions

- No investment advice or recommendations
- No performance comparisons or return calculations
- For performance-related queries, cite the named scheme’s Groww page only (no return figures)

### Transparency

- Responses must be short, factual, and verifiable
- Every answer must include a source link and last updated date

## Expected Deliverables

### README Document

The README must include:

- Setup instructions
- Selected AMC and schemes
- Architecture overview (RAG approach)
- Known limitations

### Disclaimer Snippet

`Facts-only. No investment advice.`

## Success Criteria

- Accurate retrieval of factual mutual fund information
- Strict adherence to facts-only responses
- Consistent inclusion of valid source citations
- Proper refusal of advisory queries
- Clean, minimal, and user-friendly interface

## End-to-End Flow

```text
User query (Groww-style mutual fund FAQ)
        │
        ▼
Privacy check: reject PAN, Aadhaar, account numbers, OTPs, email, phone
        │
        ▼
Intent check
        │
        ├── Advisory / comparative / performance-advice
        │       │
        │       ▼
        │   Polite refusal + facts-only reminder + AMFI/SEBI educational link
        │
        └── Factual scheme question
                │
                ▼
        Retrieve from curated official corpus
        (HDFC schemes on the listed Groww URLs, plus AMC / AMFI / SEBI sources)
                │
                ▼
        Generate a short factual answer (max 3 sentences)
                │
                ▼
        Return answer + exactly one citation + “Last updated from sources: <date>”
```

## Project Context Summary

| Item | Project decision |
| --- | --- |
| Product context | Groww |
| System type | Facts-only mutual fund FAQ assistant |
| Approach | Lightweight RAG over a curated official corpus |
| Selected AMC | HDFC Mutual Fund |
| In-scope schemes | HDFC Mid Cap, Small Cap, Large Cap, Silver ETF FoF, and Multi Cap (Direct Growth) |
| Answer format | Maximum 3 sentences, exactly one citation, last-updated footer |
| Out of scope | Investment advice, fund rankings, performance comparisons, return calculations |
| Corpus freshness | Offline GitHub Actions refresh: weekday facts (NAV/attrs); holdings reindex on text change or weekly |
| Performance queries | Cite the named scheme’s Groww page only (no return figures) |
| Privacy | No PII collection, storage, or processing |
| UI | Welcome message, three example questions, visible disclaimer |
| Required disclaimer | `Facts-only. No investment advice.` |

## Summary

The goal is to build a trustworthy, transparent, and compliant mutual fund FAQ assistant that prioritizes accuracy over intelligence. The system should ensure that users receive only verified, source-backed financial information, without any advisory bias or speculative content.
