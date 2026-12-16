"""Load facts.parquet + Chroma at process start for the Ask path."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import polars as pl
from chromadb.api.models.Collection import Collection

from app.answer.compose import CORPUS_REBUILD_HINT
from app.answer.guard import citation_url_allowed
from app.config import Settings
from app.corpus.chroma_store import (
    ChromaStoreError,
    open_client,
    validate_chunk_source_url,
)
from app.corpus.embed import Embedder, FastEmbedEmbedder
from app.corpus.schema import CorpusMeta, FactRow, FixedLink, SchemeRecord
from app.corpus.sources import SourceCatalog, load_sources


class CorpusMissingError(RuntimeError):
    """Facts or Chroma cache is absent or empty; name the rebuild commands."""


class CorpusInvalidError(RuntimeError):
    """Cache is present but fails policy or embedding-model checks."""


def _host(url: str) -> str:
    return urlparse(url).hostname or ""


def _as_date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value:
        return date.fromisoformat(value[:10])
    raise CorpusInvalidError(f"cannot parse date value: {value!r}")


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, float) and value != value:  # NaN
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if text.lower() in {"", "none", "null", "nan"}:
        return None
    return int(text)


def load_meta(path: Path) -> CorpusMeta:
    if not path.is_file():
        raise CorpusMissingError(
            f"missing corpus meta at {path}. {CORPUS_REBUILD_HINT}"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CorpusInvalidError(f"cannot read corpus meta at {path}: {exc}") from exc
    try:
        return CorpusMeta.model_validate(payload)
    except Exception as exc:  # noqa: BLE001 — surface pydantic/type errors clearly
        raise CorpusInvalidError(f"invalid corpus meta at {path}: {exc}") from exc


def load_facts(path: Path) -> dict[str, FactRow]:
    if not path.is_file():
        raise CorpusMissingError(
            f"missing facts file at {path}. Run: python -m app.corpus.ingest"
        )
    try:
        frame = pl.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        raise CorpusInvalidError(f"cannot read facts at {path}: {exc}") from exc
    if frame.height == 0:
        raise CorpusMissingError(
            f"facts file is empty at {path}. Run: python -m app.corpus.ingest"
        )

    facts: dict[str, FactRow] = {}
    for row in frame.iter_rows(named=True):
        data: dict[str, Any] = dict(row)
        data["as_of"] = _as_date(data.get("as_of"))
        data["fetched_on"] = _as_date(data.get("fetched_on"))
        data["min_lumpsum_inr"] = _optional_int(data.get("min_lumpsum_inr"))
        try:
            fact = FactRow.model_validate(data)
        except Exception as exc:  # noqa: BLE001
            raise CorpusInvalidError(
                f"invalid fact row for scheme_id={data.get('scheme_id')!r}: {exc}"
            ) from exc
        if not citation_url_allowed(fact.source_url):
            raise CorpusInvalidError(
                f"fact source_url not allowlisted for {fact.scheme_id!r}: "
                f"{fact.source_url!r}"
            )
        if fact.scheme_id in facts:
            raise CorpusInvalidError(f"duplicate scheme_id in facts: {fact.scheme_id!r}")
        facts[fact.scheme_id] = fact
    return facts


def _open_collection(settings: Settings) -> Collection:
    chroma_path = settings.chroma_path
    if not chroma_path.exists():
        raise CorpusMissingError(
            f"missing Chroma directory at {chroma_path}. "
            f"Run: python -m app.corpus.index_chroma"
        )
    try:
        client = open_client(chroma_path)
        collection = client.get_collection(settings.chroma_collection)
    except Exception as exc:  # noqa: BLE001
        raise CorpusMissingError(
            f"cannot open Chroma collection {settings.chroma_collection!r} "
            f"at {chroma_path}: {exc}. Run: python -m app.corpus.index_chroma"
        ) from exc

    try:
        count = collection.count()
    except Exception as exc:  # noqa: BLE001
        raise CorpusMissingError(
            f"Chroma collection {settings.chroma_collection!r} is unreadable: {exc}. "
            f"Run: python -m app.corpus.index_chroma"
        ) from exc

    if count < 1:
        raise CorpusMissingError(
            f"Chroma collection {settings.chroma_collection!r} is empty. "
            f"Run: python -m app.corpus.index_chroma"
        )
    return collection


def _validate_chunk_hosts(collection: Collection) -> None:
    """Reject hosts outside the Groww + SEBI/AMFI allowlist in chunk metadata."""
    try:
        result = collection.get(include=["metadatas"])
    except Exception as exc:  # noqa: BLE001
        raise CorpusInvalidError(f"cannot read Chroma metadatas: {exc}") from exc

    metadatas = result.get("metadatas") or []
    ids = result.get("ids") or []
    for chunk_id, meta in zip(ids, metadatas, strict=False):
        meta = meta or {}
        url = str(meta.get("source_url") or "")
        try:
            validate_chunk_source_url(url)
        except ChromaStoreError as exc:
            raise CorpusInvalidError(
                f"chunk {chunk_id!r} has invalid source_url: {exc}"
            ) from exc


@dataclass
class CorpusStore:
    """In-memory facts map + open Chroma collection for request-path retrieval."""

    facts_by_scheme: dict[str, FactRow]
    collection: Collection
    embedder: Embedder
    citation_urls: set[str]
    built_at: datetime
    schemes: list[SchemeRecord]
    embedding_model: str
    retrieval_top_k: int
    retrieval_min_score: float
    catalog: SourceCatalog
    meta: CorpusMeta
    _client: Any = field(default=None, repr=False)

    @property
    def corpus_as_of(self) -> date:
        """Latest fact-row ``as_of`` (drives ``/api/meta``)."""
        return max(fact.as_of for fact in self.facts_by_scheme.values())

    @property
    def chunk_count(self) -> int:
        return self.collection.count()

    def fixed_link(self, link_id: str) -> FixedLink:
        """Resolve a fixed citation id from ``sources.yaml``."""
        for link in self.catalog.fixed_links:
            if link.id == link_id:
                return link
        raise KeyError(f"unknown fixed link id: {link_id!r}")

    @classmethod
    def load(
        cls,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
        catalog: SourceCatalog | None = None,
    ) -> CorpusStore:
        """Load facts + Chroma; fail closed on missing or invalid cache."""
        source_catalog = catalog or load_sources(settings.sources_path)
        meta = load_meta(settings.corpus_meta_path)

        if not meta.embedding_model:
            raise CorpusInvalidError(
                "corpus.meta.json has no embedding_model. "
                "Run: python -m app.corpus.embed_chunks && "
                "python -m app.corpus.index_chroma"
            )
        if meta.embedding_model != settings.embedding_model:
            raise CorpusInvalidError(
                f"embedding model mismatch: meta has {meta.embedding_model!r}, "
                f"settings has {settings.embedding_model!r}. {CORPUS_REBUILD_HINT}"
            )

        facts = load_facts(settings.facts_path)
        if meta.fact_count and meta.fact_count != len(facts):
            raise CorpusInvalidError(
                f"fact_count mismatch: meta={meta.fact_count}, parquet={len(facts)}"
            )

        collection = _open_collection(settings)
        _validate_chunk_hosts(collection)

        if meta.chunk_count and meta.chunk_count != collection.count():
            raise CorpusInvalidError(
                f"chunk_count mismatch: meta={meta.chunk_count}, "
                f"chroma={collection.count()}. Run: python -m app.corpus.index_chroma"
            )

        resolved_embedder = embedder or FastEmbedEmbedder(settings.embedding_model)
        if resolved_embedder.model_id != settings.embedding_model:
            raise CorpusInvalidError(
                f"embedder model_id {resolved_embedder.model_id!r} does not match "
                f"settings {settings.embedding_model!r}"
            )

        return cls(
            facts_by_scheme=facts,
            collection=collection,
            embedder=resolved_embedder,
            citation_urls=source_catalog.citation_urls(),
            built_at=meta.built_at,
            schemes=list(source_catalog.schemes),
            embedding_model=meta.embedding_model,
            retrieval_top_k=settings.retrieval_top_k,
            retrieval_min_score=settings.retrieval_min_score,
            catalog=source_catalog,
            meta=meta,
        )
