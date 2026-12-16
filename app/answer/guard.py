"""Answer guards and fact-row template sentences (architecture §6.10).

What these guards **can** verify on model output (Path B / Path C):

- Sentence count (1–3 non-empty sentences).
- No URL-like tokens in the answer body; citation host must match the
  pre-chosen allowlisted source URL.
- Every numeric figure in the answer appears in the **relevant** source
  texts for this request (retrieved passages / value; for Path A attribute
  answers that still hit the guard, the fact-row fields for that attribute).
- Currency symbols, thousands separators, percent signs, and common Unicode
  digit / punctuation variants normalize to the same float before compare.
- Generated text must not contain investment-advice or scheme-comparison
  phrasing, even if those phrases appear in SOURCE or the question.
- Discrete riskometer-style labels mentioned in the answer must also appear
  in the retrieved source text (catches “Low risk” when SOURCE says
  “Very High”).

What they **cannot** reliably guarantee:

- Full semantic faithfulness — paraphrases that invent non-numeric claims
  without using a watched label or a new number can still pass.
- Completeness — an answer may omit material facts from SOURCE.
- Prompt-injection resistance beyond instruction text + policy phrases;
  adversarial wording without advice/compare/URL/number tells can slip through.
- That SOURCE itself is correct or sufficient (insufficient retrieval still
  correctly falls through to the fixed unsupported reply when the model
  returns an empty list or the guard rejects).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import urlparse

from app.corpus.schema import FactRow
from app.corpus.sources import host_allowed

# Digits with optional grouping commas, decimals, trailing %, optional currency.
_NUMBER_RE = re.compile(
    r"(?i)(?:₹|rs\.?|inr)?\s*"
    r"(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)(%?)"
)

# URL-ish tokens that must not appear in the answer body.
_URL_BODY_RE = re.compile(r"(?i)(https?://|www\.|\.com\b|\.in\b|\.org\b)")

# Advice / recommendation language in *generated* answers (gate already
# blocks many of these in the question; the model must not introduce them).
_ADVICE_RE = re.compile(
    r"(?i)\b("
    r"should\s+(?:you\s+)?invest|shall\s+i\s+invest|"
    r"recommend(?:ed|ation)?|suggest(?:ion|ed)?|"
    r"worth\s+buying|good\s+time\s+to\s+buy|must\s+buy|"
    r"buy\s+this\s+fund|suitable\s+for\s+you|ideal\s+for\s+you|"
    r"you\s+should\s+buy|investment\s+advice"
    r")\b"
)

_COMPARISON_RE = re.compile(
    r"(?i)\b("
    r"better\s+than|worse\s+than|superior\s+to|inferior\s+to|"
    r"prefer\s+over|outperform(?:s|ed)?|which\s+is\s+better|"
    r"best\s+fund|stronger\s+than|weaker\s+than"
    r")\b"
)

# Discrete labels: if the answer asserts one, SOURCE must contain it.
_RISK_LABELS: tuple[str, ...] = (
    "very high",
    "moderately high",
    "moderate low",
    "moderately low",
    "low to moderate",
    "moderate",
    "high",
    "low",
)

# Map fullwidth / Arabic-Indic digits and common Unicode punctuation.
_DIGIT_TRANSLATION = str.maketrans(
    {
        "０": "0",
        "１": "1",
        "２": "2",
        "３": "3",
        "４": "4",
        "５": "5",
        "６": "6",
        "７": "7",
        "８": "8",
        "９": "9",
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
        "％": "%",
        "，": ",",
        "､": ",",
        "٫": ".",
        "−": "-",
        "–": "-",
        "—": "-",
        "‑": "-",
        "\u00a0": " ",
        "\u202f": " ",
        "\u2009": " ",
    }
)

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
    "category": "the scheme category",
}

# Groww/excerpt text often already starts with "Exit load of …"; strip that
# so templates do not read "the exit load is Exit load of …".
_EXIT_LOAD_VALUE_PREFIX_RE = re.compile(r"(?i)^exit\s*loads?\s*(?:of|:)?\s*")


@dataclass(frozen=True)
class GuardResult:
    """Outcome of running sentence / number / URL guards on model sentences."""

    ok: bool
    sentences: list[str]
    reason: str | None = None


def normalize_numeric_text(text: str) -> str:
    """Normalize Unicode digits/punctuation so number extraction is stable."""
    folded = unicodedata.normalize("NFKC", text)
    return folded.translate(_DIGIT_TRANSLATION)


def parse_number_token(token: str) -> float:
    """Parse a matched number token to a float (``1%`` and ``1.00%`` → ``1.0``)."""
    raw = normalize_numeric_text(token).strip()
    raw = re.sub(r"(?i)^(?:₹|rs\.?|inr)\s*", "", raw)
    if raw.endswith("%"):
        raw = raw[:-1]
    raw = raw.replace(",", "")
    return float(raw)


def extract_numbers(text: str) -> list[float]:
    """Return every numeric value found in ``text`` (order preserved, duplicates kept)."""
    normalized = normalize_numeric_text(text)
    values: list[float] = []
    for match in _NUMBER_RE.finditer(normalized):
        number, percent = match.group(1), match.group(2) or ""
        values.append(parse_number_token(number + percent))
    return values


def number_set(text: str) -> set[float]:
    return set(extract_numbers(text))


def fact_row_source_text(fact: FactRow, attribute: str | None = None) -> str:
    """Concatenate fact fields that may legally supply numbers for the guard.

    When ``attribute`` is set (Path A), include the full row plus attribute
    formatting helpers. Callers for Path B/C should prefer passages instead of
    this helper so unrelated NAV/AUM/TER figures cannot launder a hallucination.
    """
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
    """Numeric values present in the **relevant** retrieval payload.

    Path A (``attribute`` set): fact-row fields for that request plus passages.
    Path B / Path C (no attribute): passages and ``extra_texts`` only — not the
    whole scheme row — so an objective/holdings answer cannot reuse an unrelated
    TER or NAV digit from the fact row.
    """
    allowed: set[float] = set()
    for passage in passages:
        allowed |= number_set(passage)
    for text in extra_texts:
        allowed |= number_set(text)
    if fact is not None and attribute is not None:
        allowed |= number_set(fact_row_source_text(fact, attribute))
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


def policy_guard(text: str) -> GuardResult:
    """Reject investment advice or scheme-comparison wording in generated answers."""
    if _ADVICE_RE.search(text):
        return GuardResult(ok=False, sentences=[], reason="advice_language")
    if _COMPARISON_RE.search(text):
        return GuardResult(ok=False, sentences=[], reason="comparison_language")
    return GuardResult(ok=True, sentences=[text] if text else [])


def _normalize_for_label_match(text: str) -> str:
    folded = normalize_numeric_text(text).lower()
    folded = re.sub(r"[^a-z0-9]+", " ", folded)
    return f" {' '.join(folded.split())} "


def _has_label(normalized_padded: str, label: str) -> bool:
    """Whole-phrase match so ``low`` does not hit inside ``follow``."""
    return f" {label} " in normalized_padded


def label_grounding_guard(
    text: str,
    *,
    passages: Iterable[str] = (),
    extra_texts: Iterable[str] = (),
) -> GuardResult:
    """If the answer asserts a discrete risk label, require it in SOURCE text."""
    source = _normalize_for_label_match(" ".join([*passages, *extra_texts]))
    answer = _normalize_for_label_match(text)
    if answer == "  ":
        return GuardResult(ok=True, sentences=[text] if text else [])

    # Longer labels first so "very high" wins over "high".
    matched: str | None = None
    for label in sorted(_RISK_LABELS, key=len, reverse=True):
        if _has_label(answer, label):
            matched = label
            break
    if matched is not None and not _has_label(source, matched):
        return GuardResult(ok=False, sentences=[], reason="label_not_in_source")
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
    extra_texts: Iterable[str] = (),
) -> GuardResult:
    """Run sentence → join → URL → policy → label → number guards in order."""
    sentences = sentence_guard(raw_sentences)
    if not sentences.ok:
        return sentences

    text = " ".join(sentences.sentences)
    urls = url_guard(text, citation_url, expected_source_url=expected_source_url)
    if not urls.ok:
        return urls

    policy = policy_guard(text)
    if not policy.ok:
        return policy

    labels = label_grounding_guard(
        text,
        passages=passages,
        extra_texts=extra_texts,
    )
    if not labels.ok:
        return labels

    numbers = number_guard(
        text,
        fact=fact,
        attribute=attribute,
        passages=passages,
        extra_texts=extra_texts,
    )
    if not numbers.ok:
        return numbers

    return GuardResult(ok=True, sentences=sentences.sentences)


def format_attribute_value(fact: FactRow, attribute: str) -> str:
    """Render the fact-row value used in templates and prompts."""
    if attribute == "expense_ratio":
        return fact.expense_ratio
    if attribute == "exit_load":
        value = _EXIT_LOAD_VALUE_PREFIX_RE.sub("", fact.exit_load.strip()).strip()
        if not value:
            return fact.exit_load.strip()
        if value[0].islower():
            value = value[0].upper() + value[1:]
        return value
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
    if attribute == "category":
        return fact.category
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
