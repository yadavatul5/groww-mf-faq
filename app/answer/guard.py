"""Answer guards and fact-row template sentences (architecture §6.10)."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import urlparse

from app.corpus.schema import FactRow
from app.corpus.sources import host_allowed

# Digit sequences with optional decimals and optional trailing %.
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?%?")

# URL-ish tokens that must not appear in the answer body.
_URL_BODY_RE = re.compile(r"(?i)(https?://|www\.|\.com\b)")


ATTRIBUTE_LABELS: dict[str, str] = {
    "expense_ratio": "the total expense ratio",
    "exit_load": "the exit load",
    "min_sip": "the minimum SIP amount",
    "min_lumpsum": "the minimum one-time investment",
    "riskometer": "the riskometer rating",
    "benchmark": "the benchmark",
    "lock_in": "the lock-in",
    "nav": "the NAV",
    "aum": "the fund size (AUM)",
    "fund_managers": "the fund manager",
    "inception_date": "the inception date",
}


@dataclass(frozen=True)
class GuardResult:
    """Outcome of running sentence / number / URL guards on model sentences."""

    ok: bool
    sentences: list[str]
    reason: str | None = None


def parse_number_token(token: str) -> float:
    """Parse a matched number token to a float (``1%`` and ``1.00%`` → ``1.0``)."""
    raw = token.strip()
    if raw.endswith("%"):
        raw = raw[:-1]
    return float(raw)


def extract_numbers(text: str) -> list[float]:
    """Return every numeric value found in ``text`` (order preserved, duplicates kept)."""
    return [parse_number_token(m.group(0)) for m in _NUMBER_RE.finditer(text)]


def number_set(text: str) -> set[float]:
    return set(extract_numbers(text))


def fact_row_source_text(fact: FactRow, attribute: str | None = None) -> str:
    """Concatenate fact fields that may legally supply numbers for the guard."""
    parts: list[str] = [
        fact.display_name,
        fact.category,
        fact.expense_ratio,
        fact.exit_load,
        str(fact.min_sip_inr),
        fact.riskometer,
        fact.benchmark,
        fact.lock_in,
        fact.objective,
        fact.nav,
        fact.nav_as_of or "",
        fact.aum,
        fact.aum_as_of or "",
        fact.fund_managers,
        fact.inception_date or "",
    ]
    if fact.min_lumpsum_inr is not None:
        parts.append(str(fact.min_lumpsum_inr))
    if attribute == "min_sip":
        parts.append(f"₹{fact.min_sip_inr}")
    if attribute == "min_lumpsum":
        lumpsum = (
            fact.min_lumpsum_inr
            if fact.min_lumpsum_inr is not None
            else fact.min_sip_inr
        )
        parts.append(f"₹{lumpsum}")
    if attribute == "nav" and fact.nav_as_of:
        parts.append(fact.nav_as_of)
    return " ".join(parts)


def allowed_numbers(
    *,
    fact: FactRow | None = None,
    attribute: str | None = None,
    passages: Iterable[str] = (),
    extra_texts: Iterable[str] = (),
) -> set[float]:
    """Numeric values present in the retrieval payload for this request."""
    allowed: set[float] = set()
    if fact is not None:
        allowed |= number_set(fact_row_source_text(fact, attribute))
    for passage in passages:
        allowed |= number_set(passage)
    for text in extra_texts:
        allowed |= number_set(text)
    return allowed


def _split_into_sentences(text: str) -> list[str]:
    """Split a model item that joined multiple sentences into separate ones."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [" ".join(part.split()).strip() for part in parts if part.strip()]


_EMPTY_SENTINELS = frozenset({"[]", "{}", "null", "none", "n/a", "na"})


def sentence_guard(raw_sentences: list[str] | None) -> GuardResult:
    """Keep one to three non-empty single sentences; drop a fourth rather than fail.

    If the model packs two sentences into one array item, split them rather than
    failing the whole answer (public body still shows at most three sentences).
    Treat placeholder sentinels such as ``[]`` as empty (models sometimes echo
    the “use empty array” instruction as a literal sentence).
    """
    if not raw_sentences:
        return GuardResult(ok=False, sentences=[], reason="empty_sentences")

    cleaned: list[str] = []
    for item in raw_sentences:
        if not isinstance(item, str):
            return GuardResult(ok=False, sentences=[], reason="non_string_sentence")
        sentence = " ".join(item.split()).strip()
        if not sentence or sentence.lower() in _EMPTY_SENTINELS:
            continue
        pieces = _split_into_sentences(sentence)
        for piece in pieces:
            if piece.lower() in _EMPTY_SENTINELS:
                continue
            cleaned.append(piece)
            if len(cleaned) == 3:
                break
        if len(cleaned) == 3:
            break

    if not cleaned:
        return GuardResult(ok=False, sentences=[], reason="empty_sentences")
    return GuardResult(ok=True, sentences=cleaned)


def body_contains_url_token(text: str) -> bool:
    return bool(_URL_BODY_RE.search(text))


def _host(url: str) -> str:
    return urlparse(url).hostname or ""


def citation_url_allowed(url: str) -> bool:
    """True when ``url`` is an allowlisted citation (Groww schemes or SEBI/AMFI)."""
    return host_allowed(_host(url))


def url_guard(text: str, citation_url: str, *, expected_source_url: str) -> GuardResult:
    """Reject URL tokens in the body or a citation that is not the pre-chosen source."""
    if body_contains_url_token(text):
        return GuardResult(ok=False, sentences=[], reason="url_in_body")
    if citation_url != expected_source_url:
        return GuardResult(ok=False, sentences=[], reason="citation_mismatch")
    if not citation_url_allowed(citation_url):
        return GuardResult(ok=False, sentences=[], reason="citation_not_allowlisted")
    return GuardResult(ok=True, sentences=[text] if text else [])


def number_guard(
    text: str,
    *,
    fact: FactRow | None = None,
    attribute: str | None = None,
    passages: Iterable[str] = (),
    extra_texts: Iterable[str] = (),
) -> GuardResult:
    """Every number in ``text`` must appear numerically in the source payload."""
    allowed = allowed_numbers(
        fact=fact,
        attribute=attribute,
        passages=passages,
        extra_texts=extra_texts,
    )
    for value in extract_numbers(text):
        if value not in allowed:
            return GuardResult(ok=False, sentences=[], reason="number_not_in_source")
    return GuardResult(ok=True, sentences=[text] if text else [])


def guard_sentences(
    raw_sentences: list[str] | None,
    *,
    citation_url: str,
    expected_source_url: str,
    fact: FactRow | None = None,
    attribute: str | None = None,
    passages: Iterable[str] = (),
) -> GuardResult:
    """Run sentence → join → URL → number guards in order."""
    sentences = sentence_guard(raw_sentences)
    if not sentences.ok:
        return sentences

    text = " ".join(sentences.sentences)
    urls = url_guard(text, citation_url, expected_source_url=expected_source_url)
    if not urls.ok:
        return urls

    numbers = number_guard(
        text,
        fact=fact,
        attribute=attribute,
        passages=passages,
    )
    if not numbers.ok:
        return numbers

    return GuardResult(ok=True, sentences=sentences.sentences)


def format_attribute_value(fact: FactRow, attribute: str) -> str:
    """Render the fact-row value used in templates and prompts."""
    if attribute == "expense_ratio":
        return fact.expense_ratio
    if attribute == "exit_load":
        return fact.exit_load
    if attribute == "min_sip":
        return f"₹{fact.min_sip_inr}"
    if attribute == "min_lumpsum":
        lumpsum = (
            fact.min_lumpsum_inr
            if fact.min_lumpsum_inr is not None
            else fact.min_sip_inr
        )
        return f"₹{lumpsum}"
    if attribute == "riskometer":
        return fact.riskometer
    if attribute == "benchmark":
        return fact.benchmark
    if attribute == "lock_in":
        return fact.lock_in
    if attribute == "nav":
        if fact.nav_as_of:
            return f"{fact.nav} (as of {fact.nav_as_of})"
        return fact.nav
    if attribute == "aum":
        if fact.aum_as_of:
            return f"{fact.aum} (as of {fact.aum_as_of})"
        return fact.aum
    if attribute == "fund_managers":
        return fact.fund_managers
    if attribute == "inception_date":
        if not fact.inception_date:
            raise KeyError("inception_date is missing on the fact row")
        return fact.inception_date
    raise KeyError(f"unknown canonical attribute: {attribute!r}")


def template_sentence(fact: FactRow, attribute: str) -> str:
    """One-sentence fallback built only from the fact row (architecture §6.10)."""
    if attribute not in ATTRIBUTE_LABELS:
        raise KeyError(f"unknown canonical attribute: {attribute!r}")
    if attribute == "min_lumpsum":
        value = format_attribute_value(fact, attribute)
        return f"Yes. The minimum amount is {value}."
    label = ATTRIBUTE_LABELS[attribute]
    value = format_attribute_value(fact, attribute)
    return f"{fact.display_name}: {label} is {value}."
