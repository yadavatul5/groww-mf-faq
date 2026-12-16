"""Local ChromaDB: upsert (2F) and semantic / exact retrieval (2G)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import chromadb
from chromadb.api.models.Collection import Collection

from app.corpus.embed import Embedder
from app.corpus.schema import ChunkRecord
from app.corpus.sources import host_allowed

COSINE_SPACE = {"hnsw:space": "cosine"}
META_EMPTY = ""


class ChromaStoreError(RuntimeError):
    """Raised when Chroma validation or publish fails."""


@dataclass(frozen=True)
class ChromaPublishResult:
    path: Path
    collection: str
    chunk_count: int


@dataclass(frozen=True)
class ScoredChunk:
    """Chunk plus cosine similarity used during semantic ranking."""

    chunk: ChunkRecord
    score: float


def _host(url: str) -> str:
    return urlparse(url).hostname or ""


def validate_chunk_source_url(url: str) -> None:
    """Reject hosts outside the official allowlist (Groww + SEBI/AMFI)."""
    host = _host(url)
    if not host_allowed(host):
        raise ChromaStoreError(
            f"source_url host {host!r} is outside the allowlist: {url!r}"
        )


def chunk_metadata(chunk: ChunkRecord) -> dict[str, str]:
    """Chroma requires non-null metadata values; use empty string for absent ids."""
    as_of = chunk.as_of.isoformat() if isinstance(chunk.as_of, date) else str(chunk.as_of)
    return {
        "scheme_id": chunk.scheme_id or META_EMPTY,
        "doc_id": chunk.doc_id or META_EMPTY,
        "section": chunk.section,
        "source_url": chunk.source_url,
        "title": chunk.title,
        "as_of": as_of,
    }


def metadata_to_optional_id(value: str | None) -> str | None:
    if value is None or value == META_EMPTY:
        return None
    return value


def open_client(path: Path) -> chromadb.PersistentClient:
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


def _collection_names(client: chromadb.PersistentClient) -> set[str]:
    return {item.name for item in client.list_collections()}


def _delete_if_exists(client: chromadb.PersistentClient, name: str) -> None:
    if name in _collection_names(client):
        client.delete_collection(name)


def _staging_name(collection: str) -> str:
    return f"{collection}__building"


def get_collection(
    client: chromadb.PersistentClient,
    name: str,
) -> Collection:
    return client.get_or_create_collection(name=name, metadata=COSINE_SPACE)


def prepare_upsert_payload(
    chunks: list[ChunkRecord],
) -> tuple[list[str], list[str], list[list[float]], list[dict[str, str]]]:
    if not chunks:
        raise ChromaStoreError("refusing to upsert an empty chunk list")

    ids: list[str] = []
    documents: list[str] = []
    embeddings: list[list[float]] = []
    metadatas: list[dict[str, str]] = []
    seen: set[str] = set()

    for chunk in chunks:
        if not chunk.chunk_id:
            raise ChromaStoreError("chunk_id is required")
        if chunk.chunk_id in seen:
            raise ChromaStoreError(f"duplicate chunk_id: {chunk.chunk_id!r}")
        seen.add(chunk.chunk_id)
        if not chunk.text:
            raise ChromaStoreError(f"empty text for chunk_id={chunk.chunk_id!r}")
        if not chunk.embedding:
            raise ChromaStoreError(
                f"missing embedding for chunk_id={chunk.chunk_id!r}; "
                "run python -m app.corpus.embed_chunks first"
            )
        validate_chunk_source_url(chunk.source_url)

        ids.append(chunk.chunk_id)
        documents.append(chunk.text)
        embeddings.append([float(x) for x in chunk.embedding])
        metadatas.append(chunk_metadata(chunk))

    dims = {len(vec) for vec in embeddings}
    if len(dims) != 1:
        raise ChromaStoreError(f"inconsistent embedding dimensions: {sorted(dims)}")

    return ids, documents, embeddings, metadatas


def upsert_chunks(
    collection: Collection,
    chunks: list[ChunkRecord],
) -> int:
    """Validate and upsert chunks into an existing collection. Returns count upserted."""
    ids, documents, embeddings, metadatas = prepare_upsert_payload(chunks)
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(ids)


def publish_chunks(
    chunks: list[ChunkRecord],
    *,
    path: Path,
    collection_name: str,
) -> ChromaPublishResult:
    """Atomically-enough replace the named collection, then return publish stats.

    Strategy: upsert into a staging collection and verify, then recreate the
    production collection from the same in-memory payload. facts.parquet and
    chunks.parquet are never modified here. Meta updates belong to the caller
    and must run only after this returns successfully.
    """
    ids, documents, embeddings, metadatas = prepare_upsert_payload(chunks)
    client = open_client(path)
    staging = _staging_name(collection_name)

    try:
        _delete_if_exists(client, staging)
        staging_col = client.create_collection(name=staging, metadata=COSINE_SPACE)
        staging_col.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        if staging_col.count() != len(ids):
            raise ChromaStoreError(
                f"staging count {staging_col.count()} != expected {len(ids)}"
            )

        _delete_if_exists(client, collection_name)
        main_col = client.create_collection(
            name=collection_name,
            metadata=COSINE_SPACE,
        )
        main_col.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        if main_col.count() != len(ids):
            raise ChromaStoreError(
                f"collection count {main_col.count()} != expected {len(ids)}"
            )
    except Exception:
        # Leave staging in place for diagnosis when possible; production may be
        # absent or partial. Parquet caches remain the rebuild source.
        raise
    else:
        _delete_if_exists(client, staging)

    return ChromaPublishResult(
        path=path,
        collection=collection_name,
        chunk_count=len(ids),
    )


def cosine_similarity_from_distance(distance: float) -> float:
    """Chroma cosine space stores distance as ``1 - cosine_similarity``."""
    return 1.0 - float(distance)


def _parse_as_of(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value:
        return date.fromisoformat(value[:10])
    raise ChromaStoreError(f"cannot parse as_of from metadata: {value!r}")


def row_to_chunk(
    chunk_id: str,
    document: str | None,
    metadata: dict[str, Any] | None,
    *,
    embedding: list[float] | None = None,
) -> ChunkRecord:
    meta = metadata or {}
    return ChunkRecord(
        chunk_id=chunk_id,
        scheme_id=metadata_to_optional_id(meta.get("scheme_id")),
        doc_id=metadata_to_optional_id(meta.get("doc_id")),
        section=str(meta.get("section") or ""),
        source_url=str(meta.get("source_url") or ""),
        title=str(meta.get("title") or ""),
        text=document or "",
        as_of=_parse_as_of(meta.get("as_of")),
        embedding=list(embedding) if embedding else [],
    )


def get_by_ids(
    collection: Collection,
    ids: list[str],
) -> list[dict[str, Any]]:
    """Fetch stored documents and metadata by chunk id (no embeddings required)."""
    chunks = get_chunks_by_ids(collection, ids)
    return [
        {
            "chunk_id": chunk.chunk_id,
            "text": chunk.text,
            "scheme_id": chunk.scheme_id,
            "doc_id": chunk.doc_id,
            "section": chunk.section,
            "source_url": chunk.source_url,
            "title": chunk.title,
            "as_of": chunk.as_of.isoformat(),
        }
        for chunk in chunks
    ]


def get_chunks_by_ids(
    collection: Collection,
    ids: list[str],
) -> list[ChunkRecord]:
    """Exact fetch by chunk_id (not ANN). Missing ids are omitted."""
    if not ids:
        return []
    result = collection.get(ids=ids, include=["documents", "metadatas"])
    rows: list[ChunkRecord] = []
    for chunk_id, document, metadata in zip(
        result.get("ids") or [],
        result.get("documents") or [],
        result.get("metadatas") or [],
        strict=False,
    ):
        rows.append(row_to_chunk(chunk_id, document, metadata))
    return rows


def get_chunk_by_id(collection: Collection, chunk_id: str) -> ChunkRecord | None:
    """Exact getter for one chunk id."""
    rows = get_chunks_by_ids(collection, [chunk_id])
    return rows[0] if rows else None


def get_chunk_by_scheme_section(
    collection: Collection,
    scheme_id: str,
    section: str,
) -> ChunkRecord | None:
    """Exact getter by ``(scheme_id, section)`` metadata — not ANN."""
    if not scheme_id or not section:
        raise ChromaStoreError("scheme_id and section are required")
    result = collection.get(
        where={
            "$and": [
                {"scheme_id": scheme_id},
                {"section": section},
            ]
        },
        include=["documents", "metadatas"],
    )
    ids = result.get("ids") or []
    if not ids:
        return None
    if len(ids) > 1:
        raise ChromaStoreError(
            f"expected one chunk for scheme_id={scheme_id!r} section={section!r}, "
            f"found {len(ids)}"
        )
    return row_to_chunk(
        ids[0],
        (result.get("documents") or [None])[0],
        (result.get("metadatas") or [None])[0],
    )


def search(
    collection: Collection,
    doc_id: str,
    query_vector: list[float],
    *,
    top_k: int = 4,
    min_score: float = 0.45,
) -> list[ChunkRecord]:
    """Semantic search filtered to one general ``doc_id`` (cosine similarity).

    Scheme chunks are never candidates: the metadata filter requires ``doc_id``.
    Chroma distances are converted with ``similarity = 1 - distance``.
    """
    if not doc_id:
        raise ChromaStoreError("doc_id is required for semantic search")
    if top_k < 1:
        raise ChromaStoreError("top_k must be >= 1")
    if not (0 < min_score <= 1):
        raise ChromaStoreError("min_score must be in (0, 1]")
    if not query_vector:
        raise ChromaStoreError("query_vector must be non-empty")

    result = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where={"doc_id": doc_id},
        include=["documents", "metadatas", "distances"],
    )

    ids = (result.get("ids") or [[]])[0]
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    scored: list[ScoredChunk] = []
    for chunk_id, document, metadata, distance in zip(
        ids, documents, metadatas, distances, strict=False
    ):
        meta = metadata or {}
        got_doc = metadata_to_optional_id(meta.get("doc_id"))
        got_scheme = metadata_to_optional_id(meta.get("scheme_id"))
        if got_doc != doc_id:
            # Defensive: where-filter should already enforce this.
            continue
        if got_scheme is not None:
            # General-document search must never surface scheme chunks.
            continue
        score = cosine_similarity_from_distance(distance)
        if score < min_score:
            continue
        scored.append(
            ScoredChunk(
                chunk=row_to_chunk(chunk_id, document, meta),
                score=score,
            )
        )

    scored.sort(key=lambda item: item.score, reverse=True)
    return [item.chunk for item in scored[:top_k]]


def search_question(
    collection: Collection,
    embedder: Embedder,
    question: str,
    doc_id: str,
    *,
    top_k: int = 4,
    min_score: float = 0.45,
) -> list[ChunkRecord]:
    """Embed ``question`` locally, then run ``search`` for ``doc_id``."""
    vector = embedder.embed_query(question)
    return search(
        collection,
        doc_id,
        vector,
        top_k=top_k,
        min_score=min_score,
    )
