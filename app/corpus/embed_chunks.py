"""Phase 2E: embed existing chunk texts and write embeddings back to Parquet.

Reads data/chunks.parquet (no re-chunk). Leaves facts.parquet unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from app.config import Settings
from app.corpus.embed import Embedder, FastEmbedEmbedder, get_embedder
from app.corpus.schema import CorpusMeta


class EmbedChunksError(RuntimeError):
    """Raised when chunk embedding cannot complete safely."""


def load_chunks_frame(chunks_path: Path) -> pl.DataFrame:
    if not chunks_path.is_file():
        raise EmbedChunksError(
            f"missing chunks file: {chunks_path}. "
            "Run ingest first (python -m app.corpus.ingest)."
        )
    frame = pl.read_parquet(chunks_path)
    required = {"chunk_id", "text", "embedding"}
    missing = required - set(frame.columns)
    if missing:
        raise EmbedChunksError(f"chunks parquet missing columns: {sorted(missing)}")
    if frame.height == 0:
        raise EmbedChunksError("chunks parquet is empty")
    return frame


def apply_embeddings(
    frame: pl.DataFrame,
    embedder: Embedder,
) -> pl.DataFrame:
    """Return a copy of frame with the embedding column filled. Ids/texts unchanged."""
    texts = frame["text"].to_list()
    chunk_ids = frame["chunk_id"].to_list()
    vectors = embedder.embed_documents(texts)
    if len(vectors) != len(texts):
        raise EmbedChunksError(
            f"embedder returned {len(vectors)} vectors for {len(texts)} texts"
        )
    dims = {len(v) for v in vectors}
    if len(dims) != 1 or 0 in dims:
        raise EmbedChunksError(f"inconsistent or empty embedding dimensions: {dims}")
    if any(len(v) == 0 for v in vectors):
        raise EmbedChunksError("embedder returned an empty vector")

    embedded = frame.with_columns(pl.Series("embedding", vectors))
    # Guard against silent reordering or truncation.
    if embedded["chunk_id"].to_list() != chunk_ids:
        raise EmbedChunksError("chunk_id order changed while applying embeddings")
    if embedded["text"].to_list() != texts:
        raise EmbedChunksError("chunk text changed while applying embeddings")
    return embedded


def read_existing_meta(meta_path: Path) -> dict | None:
    if not meta_path.is_file():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EmbedChunksError(f"invalid corpus meta JSON: {meta_path}") from exc


def build_meta(
    *,
    chunk_count: int,
    embedding_model: str,
    existing: dict | None,
    facts_path: Path,
) -> CorpusMeta:
    fact_count: int
    if existing and isinstance(existing.get("fact_count"), int):
        fact_count = existing["fact_count"]
    elif facts_path.is_file():
        fact_count = pl.read_parquet(facts_path).height
    else:
        fact_count = 0

    return CorpusMeta(
        built_at=datetime.now(UTC),
        embedding_model=embedding_model,
        fact_count=fact_count,
        chunk_count=chunk_count,
    )


def write_embedded_chunks(
    frame: pl.DataFrame,
    *,
    chunks_path: Path,
    meta_path: Path,
    facts_path: Path,
    embedding_model: str,
) -> CorpusMeta:
    """Atomically replace chunks.parquet and corpus.meta.json. Never touches facts."""
    existing = read_existing_meta(meta_path)
    meta = build_meta(
        chunk_count=frame.height,
        embedding_model=embedding_model,
        existing=existing,
        facts_path=facts_path,
    )
    meta_text = meta.model_dump_json(indent=2) + "\n"

    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    chunks_tmp = chunks_path.with_name(chunks_path.name + ".tmp")
    meta_tmp = meta_path.with_name(meta_path.name + ".tmp")

    try:
        frame.write_parquet(chunks_tmp)
        meta_tmp.write_text(meta_text, encoding="utf-8")
        chunks_tmp.replace(chunks_path)
        meta_tmp.replace(meta_path)
    except Exception:
        for tmp in (chunks_tmp, meta_tmp):
            if tmp.exists():
                tmp.unlink()
        raise

    return meta


def run_embed_chunks(
    *,
    chunks_path: Path,
    meta_path: Path,
    facts_path: Path,
    embedder: Embedder,
) -> CorpusMeta:
    before_ids: list[str]
    before_texts: list[str]
    frame = load_chunks_frame(chunks_path)
    before_ids = frame["chunk_id"].to_list()
    before_texts = frame["text"].to_list()

    embedded = apply_embeddings(frame, embedder)
    meta = write_embedded_chunks(
        embedded,
        chunks_path=chunks_path,
        meta_path=meta_path,
        facts_path=facts_path,
        embedding_model=embedder.model_id,
    )

    after = pl.read_parquet(chunks_path)
    if after["chunk_id"].to_list() != before_ids:
        raise EmbedChunksError("chunk ids changed after write")
    if after["text"].to_list() != before_texts:
        raise EmbedChunksError("chunk texts changed after write")
    lengths = after["embedding"].list.len()
    if lengths.min() != lengths.max() or lengths.min() == 0:
        raise EmbedChunksError("written embeddings have inconsistent or empty length")

    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Embed existing chunks.parquet with FastEmbed and update corpus.meta.json. "
            "Does not re-fetch, re-parse, or re-chunk. Does not modify facts.parquet."
        )
    )
    parser.add_argument(
        "--chunks-path",
        type=Path,
        default=None,
        help="Path to chunks.parquet (default: Settings.chunks_path)",
    )
    parser.add_argument(
        "--meta-path",
        type=Path,
        default=None,
        help="Path to corpus.meta.json (default: Settings.corpus_meta_path)",
    )
    parser.add_argument(
        "--facts-path",
        type=Path,
        default=None,
        help="Path to facts.parquet (read-only; used for fact_count fallback)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Embedding model id (default: Settings.embedding_model)",
    )
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Use FakeEmbedder (tests / offline; does not download a model)",
    )
    args = parser.parse_args(argv)

    settings = Settings()
    chunks_path = args.chunks_path or settings.chunks_path
    meta_path = args.meta_path or settings.corpus_meta_path
    facts_path = args.facts_path or settings.facts_path
    model_id = args.model or settings.embedding_model

    facts_bytes_before = facts_path.read_bytes() if facts_path.is_file() else None

    try:
        embedder: Embedder
        if args.fake:
            embedder = get_embedder(model_id, fake=True)
        else:
            embedder = FastEmbedEmbedder(model_id)
        meta = run_embed_chunks(
            chunks_path=chunks_path,
            meta_path=meta_path,
            facts_path=facts_path,
            embedder=embedder,
        )
    except EmbedChunksError as exc:
        print(f"embed_chunks failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 — surface model download / runtime errors
        print(f"embed_chunks failed: {exc}", file=sys.stderr)
        return 1

    if facts_bytes_before is not None and facts_path.read_bytes() != facts_bytes_before:
        print(
            "embed_chunks failed: facts.parquet changed unexpectedly",
            file=sys.stderr,
        )
        return 1

    dim = None
    sample = pl.read_parquet(chunks_path)
    if sample.height:
        dim = sample["embedding"].list.len()[0]

    print(
        json.dumps(
            {
                "chunks": meta.chunk_count,
                "fact_count": meta.fact_count,
                "embedding_model": meta.embedding_model,
                "embedding_dim": dim,
                "built_at": meta.built_at.isoformat(),
                "chunks_path": str(chunks_path),
                "meta_path": str(meta_path),
                "facts_unchanged": True,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
