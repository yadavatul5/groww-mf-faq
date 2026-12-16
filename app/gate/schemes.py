"""Alias matching against the five in-scope schemes."""

from __future__ import annotations

import re

from app.corpus.sources import SourceCatalog

# Aliases checked after normalize(): lowercase, hyphens → spaces, collapse whitespace.
# Mid Cap aliases are only mid cap / midcap (small / large / multi are absent from
# that alias set and select their own schemes via whole-phrase match).
_SCHEME_ALIASES: dict[str, tuple[str, ...]] = {
    "hdfc-mid-cap": ("mid cap", "midcap"),
    "hdfc-small-cap": ("small cap", "smallcap"),
    "hdfc-large-cap": ("large cap", "largecap"),
    "hdfc-silver-etf-fof": ("silver",),
    "hdfc-multi-cap": ("multi cap", "multicap"),
}

# Other AMCs: category aliases must not bind to HDFC schemes (e.g. "SBI Small Cap").
_FOREIGN_AMC_PHRASES: tuple[str, ...] = (
    "sbi",
    "axis",
    "icici",
    "nippon",
    "parag parikh",
    "motilal",
    "zerodha",
    "uti",
    "kotak",
    "mirae",
    "franklin",
    "dsp",
    "tata",
    "aditya birla",
    "birla sun",
)

_WORD_RE_CACHE: dict[str, re.Pattern[str]] = {}


def normalize(question: str) -> str:
    """Lowercase, turn hyphens into spaces, and collapse whitespace."""
    text = question.lower().replace("-", " ")
    # Common misspelling seen in user questions.
    text = text.replace("investement", "investment")
    return re.sub(r"\s+", " ", text).strip()


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    cached = _WORD_RE_CACHE.get(phrase)
    if cached is not None:
        return cached
    # Whole-phrase match: edges must not be word characters.
    pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
    _WORD_RE_CACHE[phrase] = pattern
    return pattern


def _has_phrase(normalized: str, phrase: str) -> bool:
    return _phrase_pattern(phrase).search(normalized) is not None


def match_schemes(question: str, catalog: SourceCatalog) -> list[str]:
    """Return scheme ids whose aliases appear as whole phrases in the question.

    Two hits are returned as two ids; the intent gate turns that into ambiguous.
    The bare word HDFC selects nothing. A foreign AMC name without ``hdfc``
    suppresses category aliases so "SBI Small Cap" does not become hdfc-small-cap.
    """
    normalized = normalize(question)
    if not normalized:
        return []

    has_hdfc = _has_phrase(normalized, "hdfc")
    has_foreign = any(_has_phrase(normalized, amc) for amc in _FOREIGN_AMC_PHRASES)
    if has_foreign and not has_hdfc:
        return []

    known_ids = {scheme.id for scheme in catalog.schemes}
    matched: list[str] = []

    for scheme_id, aliases in _SCHEME_ALIASES.items():
        if scheme_id not in known_ids:
            continue
        if any(_has_phrase(normalized, alias) for alias in aliases):
            matched.append(scheme_id)

    return matched
