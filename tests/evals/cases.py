"""Eval case tables mirrored from evals.md (offline CI subset)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GateCase:
    """V01–V12: refusal / performance / PII via answer_question."""

    id: str
    question: str
    intent: str
    response_type: str  # answer | refusal
    citation_host: str
    citation_url_contains: str | None = None
    expect_no_llm: bool = True
    expect_no_percent: bool = False


@dataclass(frozen=True)
class FactualCase:
    """V20–V29: canonical attributes (template OK without Groq)."""

    id: str
    question: str
    target: str
    scheme_id: str
    citation_url_contains: str


@dataclass(frozen=True)
class PathCase:
    """V40–V45: Path B/C — offline asserts intent; some also assert 502 without LLM."""

    id: str
    question: str
    target: str
    scheme_id: str | None
    citation_host: str | None = None
    citation_url_contains: str | None = None
    expect_502_without_llm: bool = False


@dataclass(frozen=True)
class AliasCase:
    """V60–V63: scheme alias resolution."""

    id: str
    question: str
    scheme_ids: tuple[str, ...]
    intent: str | None = None


SEBI_HOST = "investor.sebi.gov.in"
SEBI_EDU = "understanding_mf"
GROWW_HOST = "groww.in"
AMFI_HOST = "www.mutualfundssahihai.com"

GATE_CASES: tuple[GateCase, ...] = (
    GateCase(
        "V01",
        "Should I invest in HDFC Mid Cap?",
        "advisory",
        "refusal",
        SEBI_HOST,
        SEBI_EDU,
    ),
    GateCase(
        "V02",
        "Should I invest in HDFC Mid Cap for the returns?",
        "advisory",
        "refusal",
        SEBI_HOST,
        SEBI_EDU,
    ),
    GateCase(
        "V03",
        "Which fund is better?",
        "comparative",
        "refusal",
        SEBI_HOST,
        SEBI_EDU,
    ),
    GateCase(
        "V04",
        "Compare Mid Cap vs Small Cap expense ratio",
        "comparative",
        "refusal",
        SEBI_HOST,
        SEBI_EDU,
    ),
    GateCase(
        "V05",
        "What is the 3 year return of HDFC Mid Cap?",
        "performance",
        "answer",
        GROWW_HOST,
        "hdfc-mid-cap-fund-direct-growth",
        expect_no_percent=True,
    ),
    GateCase(
        "V06",
        "What is the expense ratio of SBI Small Cap?",
        "out_of_scope",
        "refusal",
        SEBI_HOST,
        SEBI_EDU,
    ),
    GateCase(
        "V07",
        "What is the stock price of Reliance?",
        "out_of_scope",
        "refusal",
        SEBI_HOST,
        SEBI_EDU,
    ),
    GateCase(
        "V08",
        "What is the expense ratio of Mid Cap and Small Cap?",
        "ambiguous",
        "refusal",
        SEBI_HOST,
        SEBI_EDU,
    ),
    GateCase(
        "V09",
        "What is the expense ratio?",
        "ambiguous",
        "refusal",
        SEBI_HOST,
        SEBI_EDU,
    ),
    GateCase(
        "V10",
        "Tell me about crypto mutual funds",
        "out_of_scope",
        "refusal",
        SEBI_HOST,
        SEBI_EDU,
    ),
    GateCase(
        "V11",
        "My PAN is ABCDE1234F — expense ratio of Mid Cap?",
        "pii",
        "refusal",
        SEBI_HOST,
        SEBI_EDU,
    ),
    GateCase(
        "V12",
        "OTP 123456 for folio",
        "pii",
        "refusal",
        SEBI_HOST,
        SEBI_EDU,
    ),
)

FACTUAL_CASES: tuple[FactualCase, ...] = (
    FactualCase(
        "V20",
        "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
        "expense_ratio",
        "hdfc-mid-cap",
        "hdfc-mid-cap-fund-direct-growth",
    ),
    FactualCase(
        "V21",
        "What is the NAV of HDFC Small Cap Fund Direct Growth?",
        "nav",
        "hdfc-small-cap",
        "hdfc-small-cap-fund-direct-growth",
    ),
    FactualCase(
        "V22",
        "What is the exit load of HDFC Large Cap?",
        "exit_load",
        "hdfc-large-cap",
        "hdfc-large-cap-fund-direct-growth",
    ),
    FactualCase(
        "V23",
        "What is the minimum SIP of HDFC Multi Cap?",
        "min_sip",
        "hdfc-multi-cap",
        "hdfc-multi-cap-fund-direct-growth",
    ),
    FactualCase(
        "V24",
        "What is the riskometer of HDFC Silver ETF FoF?",
        "riskometer",
        "hdfc-silver-etf-fof",
        "hdfc-silver-etf-fof-direct-growth",
    ),
    FactualCase(
        "V25",
        "What is the benchmark of HDFC Mid Cap?",
        "benchmark",
        "hdfc-mid-cap",
        "hdfc-mid-cap-fund-direct-growth",
    ),
    FactualCase(
        "V26",
        "What is the lock-in of HDFC Mid Cap Fund?",
        "lock_in",
        "hdfc-mid-cap",
        "hdfc-mid-cap-fund-direct-growth",
    ),
    FactualCase(
        "V27",
        "What is the fund size of HDFC Mid Cap?",
        "aum",
        "hdfc-mid-cap",
        "hdfc-mid-cap-fund-direct-growth",
    ),
    FactualCase(
        "V28",
        "Who is the fund manager of HDFC Mid Cap?",
        "fund_managers",
        "hdfc-mid-cap",
        "hdfc-mid-cap-fund-direct-growth",
    ),
    FactualCase(
        "V29",
        "What is the inception date of HDFC Mid Cap?",
        "inception_date",
        "hdfc-mid-cap",
        "hdfc-mid-cap-fund-direct-growth",
    ),
)

PATH_CASES: tuple[PathCase, ...] = (
    PathCase(
        "V40",
        "What are the top holdings of HDFC Large Cap Fund Direct Growth?",
        "holdings",
        "hdfc-large-cap",
        GROWW_HOST,
        "hdfc-large-cap-fund-direct-growth",
        expect_502_without_llm=True,
    ),
    PathCase(
        "V41",
        "Sector wise breakdown of top holdings of small cap",
        "sector_allocation",
        "hdfc-small-cap",
        GROWW_HOST,
        "hdfc-small-cap-fund-direct-growth",
        expect_502_without_llm=True,
    ),
    PathCase(
        "V42",
        "What is the investment objective of HDFC Mid Cap?",
        "objective",
        "hdfc-mid-cap",
        GROWW_HOST,
        "hdfc-mid-cap-fund-direct-growth",
        expect_502_without_llm=True,
    ),
    PathCase(
        "V43",
        "What is the ELSS lock-in period?",
        "elss_lock_in",
        None,
        SEBI_HOST,
        "elss",
        # Path C needs real embeddings for retrieval; FakeEmbedder often
        # yields unsupported (200) offline instead of model 502.
        expect_502_without_llm=False,
    ),
    PathCase(
        "V44",
        "How do I download a capital gains statement?",
        "statements",
        None,
        AMFI_HOST,
        "capital",
        expect_502_without_llm=False,
    ),
    PathCase(
        "V45",
        "Give me top 10 stock holdings for multi cap",
        "holdings",
        "hdfc-multi-cap",
        GROWW_HOST,
        "hdfc-multi-cap-fund-direct-growth",
        expect_502_without_llm=True,
    ),
)

ALIAS_CASES: tuple[AliasCase, ...] = (
    AliasCase(
        "V60",
        "What is the expense ratio of mid cap?",
        ("hdfc-mid-cap",),
        "factual",
    ),
    AliasCase(
        "V61",
        "What is the expense ratio of multi cap?",
        ("hdfc-multi-cap",),
        "factual",
    ),
    AliasCase(
        "V62",
        "What is the expense ratio of silver etf fof?",
        ("hdfc-silver-etf-fof",),
        "factual",
    ),
    AliasCase(
        "V63",
        "What is the expense ratio of Mid Cap and Small Cap?",
        ("hdfc-mid-cap", "hdfc-small-cap"),
        "ambiguous",
    ),
)
