"""Shared public response strings and fixed refusal / performance bodies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal, Protocol, runtime_checkable

from app.corpus.schema import FixedLink, SchemeRecord
from app.corpus.sources import SourceCatalog

DISCLAIMER = "Facts-only. No investment advice."

AMC_NAME = "HDFC Mutual Fund"

WELCOME = "Official scheme facts from Groww, SEBI, and AMFI. No advice."

EXAMPLES: tuple[str, ...] = (
    "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
    "What is the NAV of HDFC Small Cap Fund Direct Growth?",
    "What are the top holdings of HDFC Large Cap Fund Direct Growth?",
    "What is the exit load of HDFC Multi Cap Fund Direct Growth?",
    "What is the minimum SIP for HDFC Large Cap Fund Direct Growth?",
)

# Shown when the corpus cache is missing or invalid at startup / 503.
CORPUS_REBUILD_HINT = (
    "Rebuild the corpus with: "
    "python -m app.corpus.ingest "
    "&& python -m app.corpus.embed_chunks "
    "&& python -m app.corpus.index_chroma"
)

FIXED_TEXTS: dict[str, str] = {
    "pii": (
        "I can’t take PAN, Aadhaar, account numbers, OTPs, email addresses, "
        "or phone numbers. Ask a factual scheme question without those details."
    ),
    "advisory": (
        "I can answer factual questions about these schemes, and I can’t say "
        "whether you should invest."
    ),
    "comparative": (
        "I can’t compare schemes or say which one is better. Ask about one "
        "scheme’s expense ratio, NAV, fund size, holdings, or other published facts."
    ),
    "performance": (
        "Return and performance figures change over time and are shown on the "
        "scheme page. I don’t calculate or quote returns."
    ),
    "out_of_scope": (
        "This assistant covers five HDFC Mutual Fund Direct Growth schemes: "
        "Mid Cap, Small Cap, Large Cap, Silver ETF FoF, and Multi Cap."
    ),
    "ambiguous": (
        "Ask about one scheme at a time: HDFC Mid Cap, Small Cap, Large Cap, "
        "Silver ETF FoF, or Multi Cap."
    ),
    "unsupported": (
        "That isn’t something I can look up from the scheme documents. Try a "
        "factual question about one of the five HDFC Direct Growth schemes."
    ),
}

# Intent → fixed_links id in sources.yaml (refusals). Performance uses the
# matched scheme’s Groww URL when available.
_FIXED_CITATION_IDS: dict[str, str] = {
    "pii": "refusal-education",
    "advisory": "refusal-education",
    "comparative": "refusal-education",
    "performance": "refusal-education",
    "out_of_scope": "refusal-education",
    "ambiguous": "refusal-education",
    "unsupported": "refusal-education",
}


@dataclass(frozen=True)
class Citation:
    label: str
    url: str


@dataclass(frozen=True)
class AnswerBody:
    """Public Ask response shape (architecture §9)."""

    type: Literal["answer", "refusal"]
    intent: str
    text: str
    sentences: list[str]
    citation: Citation
    footer: str
    disclaimer: str

    def to_dict(self) -> dict[str, object]:
        return {
            "type": self.type,
            "intent": self.intent,
            "text": self.text,
            "sentences": list(self.sentences),
            "citation": {"label": self.citation.label, "url": self.citation.url},
            "footer": self.footer,
            "disclaimer": self.disclaimer,
        }


@runtime_checkable
class FixedResponseStore(Protocol):
    """Minimum surface for fixed replies: build date + fixed link lookup."""

    built_at: datetime

    def fixed_link(self, link_id: str) -> FixedLink: ...


@dataclass(frozen=True)
class SimpleFixedStore:
    """Test helper that holds built_at and fixed links by id."""

    built_at: datetime
    links: Mapping[str, FixedLink]
    catalog: SourceCatalog | None = None

    def fixed_link(self, link_id: str) -> FixedLink:
        try:
            return self.links[link_id]
        except KeyError as exc:
            raise KeyError(f"unknown fixed link id: {link_id!r}") from exc


def format_footer(as_of: date) -> str:
    """Product footer: ``Last updated from sources: 30 November 2026``."""
    return f"Last updated from sources: {as_of.day} {as_of.strftime('%B %Y')}"


def _sentences_from_text(text: str) -> list[str]:
    """Split fixed copy into at most two trimmed sentences."""
    parts = [p.strip() for p in text.replace("?", ".").split(".") if p.strip()]
    # Restore terminal period for each sentence body from FIXED_TEXTS.
    sentences = [f"{part}." for part in parts]
    return sentences[:2]


def _performance_citation(
    store: FixedResponseStore,
    scheme_id: str | None,
) -> Citation:
    """Cite the named scheme’s Groww page; otherwise SEBI education."""
    catalog = getattr(store, "catalog", None)
    if scheme_id and isinstance(catalog, SourceCatalog):
        scheme: SchemeRecord | None = catalog.scheme_by_id(scheme_id)
        if scheme is not None:
            return Citation(label=scheme.citation_label, url=scheme.source_url)
    link = store.fixed_link("refusal-education")
    return Citation(label=link.title, url=link.url)


def fixed_response(
    intent: str,
    store: FixedResponseStore,
    *,
    scheme_id: str | None = None,
) -> AnswerBody:
    """Assemble a refusal or performance body from Section 8 copy."""
    if intent not in FIXED_TEXTS:
        raise KeyError(f"no fixed response for intent: {intent!r}")

    text = FIXED_TEXTS[intent]
    if intent == "performance":
        citation = _performance_citation(store, scheme_id)
    else:
        link_id = _FIXED_CITATION_IDS[intent]
        link = store.fixed_link(link_id)
        citation = Citation(label=link.title, url=link.url)

    footer_date = (
        store.built_at.date() if isinstance(store.built_at, datetime) else store.built_at
    )
    response_type: Literal["answer", "refusal"] = (
        "answer" if intent == "performance" else "refusal"
    )
    return AnswerBody(
        type=response_type,
        intent=intent,
        text=text,
        sentences=_sentences_from_text(text),
        citation=citation,
        footer=format_footer(footer_date),
        disclaimer=DISCLAIMER,
    )
