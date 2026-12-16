"""Hybrid retrieval: fact rows + exact Chroma ids + filtered semantic search."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Literal, Protocol, runtime_checkable

from chromadb.api.models.Collection import Collection

from app.answer.guard import citation_url_allowed, format_attribute_value
from app.corpus.chroma_store import (
    get_chunk_by_id,
    get_chunk_by_scheme_section,
    search_question,
)
from app.corpus.embed import Embedder
from app.corpus.schema import ChunkRecord, FactRow

CanonicalAttribute = Literal[
    "expense_ratio",
    "exit_load",
    "min_sip",
    "min_lumpsum",
    "riskometer",
    "benchmark",
    "lock_in",
    "nav",
    "aum",
    "fund_managers",
    "inception_date",
    "category",
]

CANONICAL_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "expense_ratio",
        "exit_load",
        "min_sip",
        "min_lumpsum",
        "riskometer",
        "benchmark",
        "lock_in",
        "nav",
        "aum",
        "fund_managers",
        "inception_date",
        "category",
    }
)

# Exact Chroma section lookups (not ANN) — long table-like scheme passages.
SCHEME_SECTION_TARGETS: frozenset[str] = frozenset(
    {
        "objective",
        "holdings",
        "sector_allocation",
    }
)

# Intent target → Chroma ``doc_id`` for Path C.
GENERAL_DOC_IDS: dict[str, str] = {
    "elss_lock_in": "elss-lock-in",
    "statements": "capital-gains-statement",
    "elss-lock-in": "elss-lock-in",
    "capital-gains-statement": "capital-gains-statement",
}

# Canonical attribute → chunk section slug (chunk_id = ``{scheme_id}:{section}``).
ATTRIBUTE_SECTION: dict[str, str] = {
    "expense_ratio": "expense_ratio",
    "exit_load": "exit_load",
    "min_sip": "min_sip",
    # Groww publishes lumpsum under min investment; reuse the min_sip passage.
    "min_lumpsum": "min_sip",
    "riskometer": "riskometer",
    "benchmark": "benchmark",
    "lock_in": "lock_in",
    "nav": "nav",
    "aum": "aum",
    "fund_managers": "fund_managers",
    "inception_date": "inception_date",
    "category": "category",
}


class RetrievalError(Exception):
    """Base class for retrieval failures the service maps to fixed replies."""


class SchemeNotFound(RetrievalError):
    """No fact row for the requested scheme_id."""


class UnknownAttribute(RetrievalError):
    """Attribute is not one of the six canonical fact targets."""


class SourceConflict(RetrievalError):
    """Fact row and chunk disagree on citation URL, or URL is off-allowlist."""


class UnsupportedRetrieval(RetrievalError):
    """General-document search returned nothing above the score floor."""


@runtime_checkable
class RetrievalStore(Protocol):
    """Minimum surface Phase 5 needs; Phase 3 ``CorpusStore`` will satisfy this."""

    facts_by_scheme: Mapping[str, FactRow]
    collection: Collection
    embedder: Embedder
    retrieval_top_k: int
    retrieval_min_score: float


@dataclass(frozen=True)
class RetrievalResult:
    """One-source payload for prompting, templates, and guards."""

    target: str
    source_url: str
    title: str
    as_of: date
    scheme_id: str | None = None
    doc_id: str | None = None
    attribute: str | None = None
    fact: FactRow | None = None
    value: str | None = None
    category: str | None = None
    passages: list[ChunkRecord] = field(default_factory=list)

    @property
    def passage_texts(self) -> list[str]:
        return [chunk.text for chunk in self.passages]


@dataclass(frozen=True)
class SimpleRetrievalStore:
    """Test / interim store that holds facts + an open Chroma collection."""

    facts_by_scheme: Mapping[str, FactRow]
    collection: Collection
    embedder: Embedder
    retrieval_top_k: int = 4
    retrieval_min_score: float = 0.45


def _require_citation_url(url: str, *, context: str) -> str:
    if not url:
        raise SourceConflict(f"missing source_url ({context})")
    if not citation_url_allowed(url):
        raise SourceConflict(f"source_url not allowlisted ({context}): {url!r}")
    return url


def _assert_urls_agree(fact_url: str, chunk: ChunkRecord | None, *, context: str) -> str:
    source = _require_citation_url(fact_url, context=context)
    if chunk is None:
        return source
    chunk_url = _require_citation_url(chunk.source_url, context=f"{context} chunk")
    if chunk_url != source:
        raise SourceConflict(
            f"fact source_url {source!r} != chunk source_url {chunk_url!r} ({context})"
        )
    return source


def _get_fact(store: RetrievalStore, scheme_id: str) -> FactRow:
    try:
        return store.facts_by_scheme[scheme_id]
    except KeyError as exc:
        raise SchemeNotFound(f"unknown scheme_id: {scheme_id!r}") from exc


def retrieve_attribute(
    store: RetrievalStore,
    scheme_id: str,
    attribute: str,
) -> RetrievalResult:
    """Path A: fact row + exact Chroma passage (no query embedding)."""
    if attribute not in CANONICAL_ATTRIBUTES:
        raise UnknownAttribute(f"not a canonical attribute: {attribute!r}")

    fact = _get_fact(store, scheme_id)
    if attribute == "inception_date" and not fact.inception_date:
        raise UnsupportedRetrieval(
            f"inception_date missing for scheme_id={scheme_id!r}"
        )
    section = ATTRIBUTE_SECTION[attribute]
    chunk_id = f"{scheme_id}:{section}"
    chunk = get_chunk_by_id(store.collection, chunk_id)
    source_url = _assert_urls_agree(
        fact.source_url,
        chunk,
        context=f"attribute {attribute} / {scheme_id}",
    )
    title = chunk.title if chunk is not None else fact.display_name
    as_of = chunk.as_of if chunk is not None else fact.as_of
    passages = [chunk] if chunk is not None else []

    return RetrievalResult(
        target=attribute,
        attribute=attribute,
        scheme_id=scheme_id,
        fact=fact,
        value=format_attribute_value(fact, attribute),
        source_url=source_url,
        title=title,
        as_of=as_of,
        passages=passages,
    )


def retrieve_objective(store: RetrievalStore, scheme_id: str) -> RetrievalResult:
    """Path B: exact investment-objective chunk (category kept as metadata only)."""
    return retrieve_scheme_section(store, scheme_id, "objective")


def retrieve_scheme_section(
    store: RetrievalStore,
    scheme_id: str,
    section: str,
) -> RetrievalResult:
    """Path B: exact Chroma chunk by ``(scheme_id, section)`` — not ANN."""
    if section not in SCHEME_SECTION_TARGETS:
        raise UnknownAttribute(f"not a scheme section target: {section!r}")

    fact = _get_fact(store, scheme_id)
    chunk = get_chunk_by_scheme_section(store.collection, scheme_id, section)
    if chunk is None:
        chunk = get_chunk_by_id(store.collection, f"{scheme_id}:{section}")
    if chunk is None:
        raise UnsupportedRetrieval(
            f"missing section chunk for {scheme_id!r} / {section!r}"
        )
    source_url = _assert_urls_agree(
        fact.source_url,
        chunk,
        context=f"{section} / {scheme_id}",
    )
    # Authoritative context is always the section passage. Category is retained
    # only as distinct metadata for objective prompts — never as ``value``.
    return RetrievalResult(
        target=section,
        scheme_id=scheme_id,
        fact=fact,
        category=fact.category if section == "objective" else None,
        value=chunk.text,
        source_url=source_url,
        title=chunk.title,
        as_of=chunk.as_of,
        passages=[chunk],
    )


def resolve_general_doc_id(doc_id_or_target: str) -> str:
    """Map an intent target or raw doc id to the Chroma ``doc_id`` metadata value."""
    if doc_id_or_target in GENERAL_DOC_IDS:
        return GENERAL_DOC_IDS[doc_id_or_target]
    if doc_id_or_target in {"elss-lock-in", "capital-gains-statement"}:
        return doc_id_or_target
    raise UnsupportedRetrieval(f"unknown general document: {doc_id_or_target!r}")


def retrieve_general(
    store: RetrievalStore,
    question: str,
    doc_id: str,
) -> RetrievalResult:
    """Path C: local query embed + Chroma cosine search filtered to ``doc_id``."""
    resolved = resolve_general_doc_id(doc_id)
    hits = search_question(
        store.collection,
        store.embedder,
        question,
        resolved,
        top_k=store.retrieval_top_k,
        min_score=store.retrieval_min_score,
    )
    if not hits:
        raise UnsupportedRetrieval(
            f"no chunks above min_score for doc_id={resolved!r}"
        )

    # All hits share one allowlisted URL; refuse if any disagree or are off-list.
    source_url = _require_citation_url(
        hits[0].source_url,
        context=f"general {resolved}",
    )
    for chunk in hits[1:]:
        other = _require_citation_url(chunk.source_url, context=f"general {resolved}")
        if other != source_url:
            raise SourceConflict(
                f"mixed source_urls in general retrieval for {resolved!r}"
            )
        if chunk.doc_id != resolved:
            raise SourceConflict(
                f"unexpected doc_id {chunk.doc_id!r} in filtered hits for {resolved!r}"
            )

    return RetrievalResult(
        target=resolved,
        doc_id=resolved,
        source_url=source_url,
        title=hits[0].title,
        as_of=hits[0].as_of,
        passages=list(hits),
    )
