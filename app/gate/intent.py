"""Ordered intent classification (architecture §6.6).

PII is handled by ``find_pii`` before this module is called.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.gate.schemes import normalize

# Phrase lists from architecture §6.6 (matched on the normalized question).
_ADVISORY_PHRASES: tuple[str, ...] = (
    "should i",
    "shall i",
    "should we",
    "recommend",
    "suggest",
    "advice",
    "worth buying",
    "good time",
    "where should i put",
    "can i invest",
    "is it good",
    "best fund for",
)

_COMPARATIVE_PHRASES: tuple[str, ...] = (
    "which fund",
    "which is better",
    "which scheme",
    "vs",
    "versus",
    "compare",
    "better than",
    "difference between",
    "prefer over",
)

# NAV is a cached fact — do not put bare "nav" here.
_PERFORMANCE_PHRASES: tuple[str, ...] = (
    "return",
    "returns",
    "cagr",
    "xirr",
    "rank",
    "ranking",
    "calculator",
    "how much will",
    "would have become",
    "have become",
    "performed",
    "performance",
    "past returns",
    "historical returns",
    "how much money",
)

_OUT_OF_SCOPE_PHRASES: tuple[str, ...] = (
    "sbi",
    "axis",
    "icici",
    "nippon",
    "parag parikh",
    "motilal",
    "zerodha",
    # Avoid bare "stock" — it false-positives on "stock holdings" / portfolio queries.
    "stock price",
    "share price",
    "buy stock",
    "buy stocks",
    "which stock",
    "stocks to buy",
    "crypto",
    "insurance",
)

# Corpus is Direct Growth only — do not answer Regular / IDCW with Direct facts.
_UNSUPPORTED_PLAN_PHRASES: tuple[str, ...] = (
    "regular plan",
    "regular option",
    "idcw",
    "dividend option",
    "payout option",
)

# Navigation / chrome queries that should not trigger Path C retrieval.
_UNSUPPORTED_CHROME_PHRASES: tuple[str, ...] = (
    "related articles",
    "related article",
)

# Scheme-bound attributes (need exactly one scheme for factual).
# Longer phrases first within each target.
_SCHEME_ATTRIBUTE_PHRASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "expense_ratio",
        (
            "total expense ratio",
            "expense ratio",
            "how expensive",
            "how costly",
            "expensive",
            "costly",
            "ter",
        ),
    ),
    (
        "exit_load",
        (
            "exit load",
            "exit penalty",
            "redemption fee",
            "redemption charge",
            "charge applies if i redeem",
            "charge if i redeem",
            "if i redeem",
        ),
    ),
    (
        "min_lumpsum",
        (
            "one time investment",
            "onetime investment",
            "one time invest",
            "lump sum",
            "lumpsum",
        ),
    ),
    (
        "min_sip",
        (
            "minimum amount to invest",
            "min amount to invest",
            "smallest monthly investment",
            "smallest monthly",
            "lowest monthly",
            "minimum investment",
            "minimum lumpsum",
            "minimum amount",
            "minimum sip",
            "min investment",
            "min sip",
        ),
    ),
    (
        "riskometer",
        (
            "riskometer",
            "risk level",
            "risk rating",
            "how risky",
            "how much risk",
            "what is the risk",
            "risky",
        ),
    ),
    (
        "benchmark",
        (
            "benchmark index",
            "which index",
            "index does",
            "does it track",
            "benchmark",
        ),
    ),
    (
        "lock_in",
        ("lock in", "lockin", "lockup"),
    ),
    (
        "nav",
        ("net asset value", "price per unit", "unit price", "nav"),
    ),
    (
        "aum",
        ("assets under management", "fund size", "how big", "how large", "aum"),
    ),
    (
        "fund_managers",
        (
            "fund managers",
            "fund manager",
            "who manages",
            "who is running",
            "who runs",
        ),
    ),
    (
        "inception_date",
        (
            "inception date",
            "launch date",
            "started on",
            "when was",
            "when did",
            "launched",
            "inception",
        ),
    ),
    (
        "category",
        (
            "scheme category",
            "fund category",
            "what category",
            "category is",
            "category of",
        ),
    ),
    (
        "holdings",
        (
            "top holdings",
            "portfolio holdings",
            "stocks held inside",
            "stocks inside",
            "stocks held",
            "stock holdings",
            "holdings",
        ),
    ),
    (
        "sector_allocation",
        (
            "sector allocation",
            "sector wise",
            "sector breakdown",
            "across industries",
            "split across",
            "industry allocation",
            "industries",
            "sectors",
        ),
    ),
    (
        "objective",
        (
            "investment objective",
            "what the scheme invests in",
            "trying to achieve",
            "invests in",
        ),
    ),
)

_ELSS_PHRASES: tuple[str, ...] = (
    "elss",
    "equity linked savings",
    "equity linked saving",
)

_STATEMENT_PHRASES: tuple[str, ...] = (
    "capital gains statement",
    "capital gain statement",
    "capital gains calculator",
    "capital gain calculator",
    "capital gains calculators",
    "capital gain calculators",
    "account statement",
    "cas download",
    "download a capital",
    "download capital gains",
)

_PHRASE_RE_CACHE: dict[str, re.Pattern[str]] = {}


@dataclass(frozen=True)
class Intent:
    """Gate decision for one question (after PII has already been cleared)."""

    name: str
    target: str | None = None
    scheme_id: str | None = None


def _phrase_re(phrase: str) -> re.Pattern[str]:
    cached = _PHRASE_RE_CACHE.get(phrase)
    if cached is not None:
        return cached
    # Normalize already turned hyphens into spaces; match whole phrases.
    pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
    _PHRASE_RE_CACHE[phrase] = pattern
    return pattern


def _has_phrase(normalized: str, phrase: str) -> bool:
    return _phrase_re(phrase).search(normalized) is not None


def _any_phrase(normalized: str, phrases: tuple[str, ...]) -> bool:
    return any(_has_phrase(normalized, phrase) for phrase in phrases)


def detect_scheme_attribute(normalized: str) -> str | None:
    """Return the matching scheme-bound attribute target, if any.

    When both sector and holdings language appear (e.g. "sector-wise breakdown
    of top holdings"), prefer ``sector_allocation``.
    """
    matches: list[str] = []
    for target, phrases in _SCHEME_ATTRIBUTE_PHRASES:
        if _any_phrase(normalized, phrases):
            matches.append(target)
    if not matches:
        return None
    if "sector_allocation" in matches and "holdings" in matches:
        return "sector_allocation"
    return matches[0]


def detect_elss(normalized: str) -> bool:
    return _any_phrase(normalized, _ELSS_PHRASES)


def detect_statements(normalized: str) -> bool:
    return _any_phrase(normalized, _STATEMENT_PHRASES)


def classify(question: str, scheme_ids: list[str]) -> Intent:
    """Classify intent. First matching rule wins (architecture §6.6 order 2–8).

    Callers must run ``find_pii`` first and skip ``classify`` on a hit.
    """
    normalized = normalize(question)
    unique_schemes = list(dict.fromkeys(scheme_ids))

    if _any_phrase(normalized, _ADVISORY_PHRASES):
        return Intent(name="advisory")

    # Direct Growth corpus only — refuse Regular / IDCW before compare / attributes.
    if _any_phrase(normalized, _UNSUPPORTED_PLAN_PHRASES):
        return Intent(name="unsupported")

    if _any_phrase(normalized, _COMPARATIVE_PHRASES):
        return Intent(name="comparative")

    if _any_phrase(normalized, _PERFORMANCE_PHRASES):
        return Intent(name="performance")

    if _any_phrase(normalized, _OUT_OF_SCOPE_PHRASES):
        return Intent(name="out_of_scope")

    # Sidebar / related-article chrome — do not retrieve general-doc chunks.
    if _any_phrase(normalized, _UNSUPPORTED_CHROME_PHRASES):
        return Intent(name="unsupported")

    attribute = detect_scheme_attribute(normalized)
    is_elss = detect_elss(normalized)
    is_statements = detect_statements(normalized)
    general_topic = is_elss or is_statements

    if len(unique_schemes) >= 2:
        return Intent(name="ambiguous")

    # Canonical attribute with no scheme and no general topic → ambiguous.
    if attribute is not None and not unique_schemes and not general_topic:
        return Intent(name="ambiguous")

    if len(unique_schemes) == 1 and attribute is not None:
        # Named scheme + lock-in is scheme lock_in, not ELSS.
        return Intent(
            name="factual",
            target=attribute,
            scheme_id=unique_schemes[0],
        )

    if is_statements and not unique_schemes:
        return Intent(name="factual", target="statements")

    if is_elss and not unique_schemes:
        return Intent(name="factual", target="elss_lock_in")

    # Statement / ELSS language with a named scheme: still the general topic
    # when no scheme attribute was requested (one citation URL).
    if is_statements and attribute is None:
        return Intent(name="factual", target="statements")
    if is_elss and attribute is None and not unique_schemes:
        return Intent(name="factual", target="elss_lock_in")

    return Intent(name="unsupported")
