"""Phase 2F: upsert embedded chunks.parquet into local ChromaDB.

Does not re-fetch, re-parse, re-chunk, or re-embed. Leaves facts.parquet and
chunks.parquet byte-identical on success or failure; only updates Chroma and
corpus.meta.json after a successful publish.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from app.config import Settings
from app.corpus.chroma_store import ChromaStoreError, open_client, publish_chunks
from app.corpus.schema import ChunkRecord, CorpusMeta


class IndexChromaError(RuntimeError):
    """Raised when Chroma indexing cannot complete safely."""


def _as_date(value: object) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, str):
        return date.fromisoformat(value[:10])
    raise IndexChromaError(f"cannot parse as_of value: {value!r}")


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and value != value:  # NaN
        return None
    text = str(value)
    if text.lower() in {"", "none", "null", "nan"}:
        return None
    return text


def load_embedded_chunks(chunks_path: Path) -> list[ChunkRecord]:
    if not chunks_path.is_file():
        raise IndexChromaError(
            f"missing chunks file: {chunks_path}. "
            "Run ingest and embed_chunks first."
        )
    frame = pl.read_parquet(chunks_path)
    required = {
        "chunk_id",
        "scheme_id",
        "doc_id",
        "section",
        "source_url",
        "title",
        "text",
        "as_of",
        "embedding",
    }
    missing = required - set(frame.columns)
    if missing:
        raise IndexChromaError(f"chunks parquet missing columns: {sorted(missing)}")
    if frame.height == 0:
        raise IndexChromaError("chunks parquet is empty")

    chunks: list[ChunkRecord] = []
    for row in frame.iter_rows(named=True):
        embedding = row["embedding"]
        if embedding is None or len(embedding) == 0:
            raise IndexChromaError(
                f"chunk {row['chunk_id']!r} has an empty embedding; "
                "run python -m app.corpus.embed_chunks first"
            )
        chunks.append(
            ChunkRecord(
                chunk_id=str(row["chunk_id"]),
                scheme_id=_optional_str(row["scheme_id"]),
                doc_id=_optional_str(row["doc_id"]),
                section=str(row["section"]),
                source_url=str(row["source_url"]),
                title=str(row["title"]),
                text=str(row["text"]),
                as_of=_as_date(row["as_of"]),
                embedding=[float(x) for x in embedding],
            )
        )
    return chunks


def read_existing_meta(meta_path: Path) -> dict | None:
    if not meta_path.is_file():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise IndexChromaError(f"invalid corpus meta JSON: {meta_path}") from exc


def write_meta_after_publish(
    *,
    meta_path: Path,
    facts_path: Path,
    chunk_count: int,
    embedding_model: str | None,
    chroma_path: Path,
    chroma_collection: str,
) -> CorpusMeta:
    existing = read_existing_meta(meta_path)
    if embedding_model is None and existing:
        embedding_model = existing.get("embedding_model")
    if not embedding_model:
        raise IndexChromaError(
            "embedding_model missing; run python -m app.corpus.embed_chunks first"
        )

    if existing and isinstance(existing.get("fact_count"), int):
        fact_count = existing["fact_count"]
    elif facts_path.is_file():
        fact_count = pl.read_parquet(facts_path).height
    else:
        fact_count = 0

    meta = CorpusMeta(
        built_at=datetime.now(UTC),
        embedding_model=embedding_model,
        fact_count=fact_count,
        chunk_count=chunk_count,
        chroma_path=str(chroma_path),
        chroma_collection=chroma_collection,
    )
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
    try:
        meta_tmp.write_text(meta.model_dump_json(indent=2) + "\n", encoding="utf-8")
        meta_tmp.replace(meta_path)
    except Exception:
        if meta_tmp.exists():
            meta_tmp.unlink()
        raise
    return meta


def run_index_chroma(
    *,
    chunks_path: Path,
    facts_path: Path,
    meta_path: Path,
    chroma_path: Path,
    chroma_collection: str,
    embedding_model: str | None = None,
) -> CorpusMeta:
    facts_before = facts_path.read_bytes() if facts_path.is_file() else None
    chunks_before = chunks_path.read_bytes() if chunks_path.is_file() else None

    chunks = load_embedded_chunks(chunks_path)
    existing = read_existing_meta(meta_path)
    model = embedding_model
    if model is None and existing:
        model = existing.get("embedding_model")

    try:
        published = publish_chunks(
            chunks,
            path=chroma_path,
            collection_name=chroma_collection,
        )
    except ChromaStoreError as exc:
        raise IndexChromaError(str(exc)) from exc

    meta = write_meta_after_publish(
        meta_path=meta_path,
        facts_path=facts_path,
        chunk_count=published.chunk_count,
        embedding_model=model,
        chroma_path=chroma_path,
        chroma_collection=chroma_collection,
    )

    if facts_before is not None and facts_path.read_bytes() != facts_before:
        raise IndexChromaError("facts.parquet changed unexpectedly during index")
    if chunks_before is not None and chunks_path.read_bytes() != chunks_before:
        raise IndexChromaError("chunks.parquet changed unexpectedly during index")

    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Upsert embedded chunks.parquet into local ChromaDB. "
            "Does not modify facts.parquet or chunks.parquet."
        )
    )
    parser.add_argument("--chunks-path", type=Path, default=None)
    parser.add_argument("--facts-path", type=Path, default=None)
    parser.add_argument("--meta-path", type=Path, default=None)
    parser.add_argument("--chroma-path", type=Path, default=None)
    parser.add_argument("--chroma-collection", type=str, default=None)
    args = parser.parse_args(argv)

    settings = Settings()
    chunks_path = args.chunks_path or settings.chunks_path
    facts_path = args.facts_path or settings.facts_path
    meta_path = args.meta_path or settings.corpus_meta_path
    chroma_path = args.chroma_path or settings.chroma_path
    chroma_collection = args.chroma_collection or settings.chroma_collection

    try:
        meta = run_index_chroma(
            chunks_path=chunks_path,
            facts_path=facts_path,
            meta_path=meta_path,
            chroma_path=chroma_path,
            chroma_collection=chroma_collection,
        )
        client = open_client(chroma_path)
        collection = client.get_collection(chroma_collection)
        count = collection.count()
    except (IndexChromaError, ChromaStoreError) as exc:
        print(f"index_chroma failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"index_chroma failed: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "chunks": meta.chunk_count,
                "chroma_count": count,
                "fact_count": meta.fact_count,
                "embedding_model": meta.embedding_model,
                "chroma_path": meta.chroma_path,
                "chroma_collection": meta.chroma_collection,
                "built_at": meta.built_at.isoformat(),
                "facts_unchanged": True,
                "chunks_unchanged": True,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
