"""Scheduled corpus refresh: daily facts, holdings reindex only when needed.

Request path never fetches the web. This offline job family updates
``facts.parquet`` (NAV / AUM / managers / attributes) on a weekday cadence and
re-embeds / reindexes Chroma only when chunk texts change, or on the weekly
forced pass.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

import polars as pl

from app.config import Settings
from app.corpus.chunk import ChunkDraft
from app.corpus.embed import FastEmbedEmbedder, get_embedder
from app.corpus.embed_chunks import EmbedChunksError, run_embed_chunks
from app.corpus.fetch import fetch_all, write_manifest
from app.corpus.index_chroma import IndexChromaError, run_index_chroma
from app.corpus.ingest import (
    IngestError,
    build_corpus,
    load_html_map,
    write_corpus,
)
from app.corpus.schema import CorpusMeta, FactRow
from app.corpus.sources import SourceCatalog, SourcesError, load_sources

RefreshMode = Literal["daily", "weekly"]


class RefreshError(RuntimeError):
    """Raised when a scheduled refresh cannot complete safely."""


@dataclass(frozen=True)
class RefreshResult:
    mode: str
    facts_updated: bool
    chunks_reindexed: bool
    skipped_embed: bool
    fact_count: int
    chunk_count: int
    built_at: datetime


def _read_meta(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RefreshError(f"invalid corpus meta JSON: {path}") from exc


def _chunk_fingerprint(chunks: list[ChunkDraft]) -> dict[str, str]:
    return {chunk.chunk_id: chunk.text for chunk in chunks}


def _existing_chunk_fingerprint(chunks_path: Path) -> dict[str, str] | None:
    if not chunks_path.is_file():
        return None
    frame = pl.read_parquet(chunks_path)
    if "chunk_id" not in frame.columns or "text" not in frame.columns:
        return None
    return {
        str(chunk_id): str(text)
        for chunk_id, text in zip(
            frame["chunk_id"].to_list(),
            frame["text"].to_list(),
            strict=True,
        )
    }


def _existing_embeddings_complete(chunks_path: Path) -> bool:
    if not chunks_path.is_file():
        return False
    frame = pl.read_parquet(chunks_path)
    if "embedding" not in frame.columns or frame.height == 0:
        return False
    lengths = frame["embedding"].list.len()
    return bool(lengths.min() is not None and lengths.min() > 0)


def chunk_texts_unchanged(
    new_chunks: list[ChunkDraft],
    chunks_path: Path,
) -> bool:
    """True when existing chunk ids/texts match the newly extracted drafts."""
    existing = _existing_chunk_fingerprint(chunks_path)
    if existing is None:
        return False
    return existing == _chunk_fingerprint(new_chunks)


def _write_facts_preserving_chunks(
    facts: list[FactRow],
    *,
    facts_path: Path,
    chunks_path: Path,
    meta_path: Path,
    mode: RefreshMode,
    now: datetime,
) -> CorpusMeta:
    """Update facts + meta only; leave chunks.parquet and Chroma untouched."""
    if not facts:
        raise RefreshError("refusing to write an empty facts table")
    if not chunks_path.is_file():
        raise RefreshError(
            f"missing chunks at {chunks_path}; run a full refresh / weekly mode first"
        )
    if not _existing_embeddings_complete(chunks_path):
        raise RefreshError(
            "existing chunks lack embeddings; cannot skip embed/index — use weekly mode"
        )

    existing = _read_meta(meta_path) or {}
    chunk_count = int(existing.get("chunk_count") or pl.read_parquet(chunks_path).height)
    embedding_model = existing.get("embedding_model")
    if not embedding_model:
        raise RefreshError(
            "corpus.meta.json missing embedding_model; run embed_chunks / weekly refresh"
        )

    meta = CorpusMeta(
        built_at=now,
        embedding_model=str(embedding_model),
        fact_count=len(facts),
        chunk_count=chunk_count,
        chroma_path=existing.get("chroma_path"),
        chroma_collection=existing.get("chroma_collection"),
        last_facts_refresh_at=now,
        last_chunks_reindex_at=_parse_optional_dt(existing.get("last_chunks_reindex_at")),
        last_refresh_mode=mode,
        refresh_skipped_embed=True,
    )

    facts_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    facts_tmp = facts_path.with_name(facts_path.name + ".tmp")
    meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
    try:
        pl.DataFrame([fact.model_dump() for fact in facts]).write_parquet(facts_tmp)
        meta_tmp.write_text(meta.model_dump_json(indent=2) + "\n", encoding="utf-8")
        facts_tmp.replace(facts_path)
        meta_tmp.replace(meta_path)
    except Exception:
        for tmp in (facts_tmp, meta_tmp):
            if tmp.exists():
                tmp.unlink()
        raise
    return meta


def _parse_optional_dt(value: object) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    return None


def _stamp_full_meta(
    meta: CorpusMeta,
    *,
    mode: RefreshMode,
    now: datetime,
    previous: dict | None,
) -> CorpusMeta:
    return meta.model_copy(
        update={
            "built_at": now,
            "last_facts_refresh_at": now,
            "last_chunks_reindex_at": now,
            "last_refresh_mode": mode,
            "refresh_skipped_embed": False,
            "chroma_path": meta.chroma_path
            or (previous or {}).get("chroma_path"),
            "chroma_collection": meta.chroma_collection
            or (previous or {}).get("chroma_collection"),
        }
    )


def run_refresh(
    catalog: SourceCatalog,
    *,
    mode: RefreshMode,
    raw_dir: Path,
    facts_path: Path,
    chunks_path: Path,
    meta_path: Path,
    chroma_path: Path,
    chroma_collection: str,
    fetched_on: date | None = None,
    render_fallback: bool = True,
    fake_embedder: bool = False,
    skip_fetch: bool = False,
    force_reindex: bool | None = None,
) -> RefreshResult:
    """Fetch → extract → update facts; reindex holdings/chunks when needed."""

    now = datetime.now(UTC)
    fetched = fetched_on or date.today()
    previous_meta = _read_meta(meta_path)

    if not skip_fetch:
        results = fetch_all(
            catalog,
            raw_dir,
            render_fallback=render_fallback,
        )
        write_manifest(raw_dir, results)
        if not all(item.ok for item in results):
            failed = [item.id for item in results if not item.ok]
            raise RefreshError(f"fetch failed for: {', '.join(failed)}")

    try:
        html_by_id = load_html_map(catalog, raw_dir)
        facts, chunks = build_corpus(catalog, html_by_id, fetched_on=fetched)
    except IngestError as exc:
        raise RefreshError(str(exc)) from exc

    should_force = force_reindex if force_reindex is not None else mode == "weekly"
    texts_same = chunk_texts_unchanged(chunks, chunks_path)
    can_skip = (
        not should_force
        and texts_same
        and _existing_embeddings_complete(chunks_path)
        and previous_meta is not None
        and previous_meta.get("embedding_model")
    )

    if can_skip:
        meta = _write_facts_preserving_chunks(
            facts,
            facts_path=facts_path,
            chunks_path=chunks_path,
            meta_path=meta_path,
            mode=mode,
            now=now,
        )
        return RefreshResult(
            mode=mode,
            facts_updated=True,
            chunks_reindexed=False,
            skipped_embed=True,
            fact_count=meta.fact_count,
            chunk_count=meta.chunk_count,
            built_at=meta.built_at,
        )

    # Full path: rewrite facts+chunks, embed, publish Chroma.
    write_corpus(
        facts,
        chunks,
        facts_path=facts_path,
        chunks_path=chunks_path,
        meta_path=meta_path,
        embedding_model=None,
    )

    try:
        if fake_embedder:
            embedder = get_embedder(
                Settings().embedding_model,
                fake=True,
            )
        else:
            embedder = FastEmbedEmbedder(Settings().embedding_model)
        run_embed_chunks(
            chunks_path=chunks_path,
            meta_path=meta_path,
            facts_path=facts_path,
            embedder=embedder,
        )
        meta = run_index_chroma(
            chunks_path=chunks_path,
            facts_path=facts_path,
            meta_path=meta_path,
            chroma_path=chroma_path,
            chroma_collection=chroma_collection,
        )
    except (EmbedChunksError, IndexChromaError) as exc:
        raise RefreshError(str(exc)) from exc

    stamped = _stamp_full_meta(meta, mode=mode, now=now, previous=previous_meta)
    meta_path.write_text(stamped.model_dump_json(indent=2) + "\n", encoding="utf-8")

    return RefreshResult(
        mode=mode,
        facts_updated=True,
        chunks_reindexed=True,
        skipped_embed=False,
        fact_count=stamped.fact_count,
        chunk_count=stamped.chunk_count,
        built_at=stamped.built_at,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Refresh corpus from allowlisted sources. "
            "daily: update facts; re-embed/index only when chunk text changes. "
            "weekly: always re-embed and reindex holdings/document chunks."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("daily", "weekly"),
        default="daily",
        help="daily = NAV/facts first; weekly = force holdings reindex",
    )
    parser.add_argument("--sources", type=Path, default=None)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--facts-path", type=Path, default=None)
    parser.add_argument("--chunks-path", type=Path, default=None)
    parser.add_argument("--meta-path", type=Path, default=None)
    parser.add_argument("--chroma-path", type=Path, default=None)
    parser.add_argument("--chroma-collection", type=str, default=None)
    parser.add_argument(
        "--fixtures",
        type=Path,
        default=None,
        help="Use saved HTML instead of network fetch (tests / offline)",
    )
    parser.add_argument(
        "--no-render-fallback",
        action="store_true",
        help="Disable Playwright fallback during fetch",
    )
    parser.add_argument(
        "--fake-embedder",
        action="store_true",
        help="Use FakeEmbedder (offline tests only)",
    )
    parser.add_argument(
        "--force-reindex",
        action="store_true",
        help="Always re-embed and reindex even in daily mode",
    )
    args = parser.parse_args(argv)

    settings = Settings()
    sources_path = args.sources or settings.sources_path
    facts_path = args.facts_path or settings.facts_path
    chunks_path = args.chunks_path or settings.chunks_path
    meta_path = args.meta_path or settings.corpus_meta_path
    chroma_path = args.chroma_path or settings.chroma_path
    chroma_collection = args.chroma_collection or settings.chroma_collection

    try:
        catalog = load_sources(sources_path)
    except SourcesError as exc:
        print(f"sources rejected: {exc}", file=sys.stderr)
        return 2

    raw_dir = args.fixtures if args.fixtures is not None else args.raw_dir
    skip_fetch = args.fixtures is not None

    mode: RefreshMode = args.mode  # argparse choices constrain this

    try:
        result = run_refresh(
            catalog,
            mode=mode,
            raw_dir=raw_dir,
            facts_path=facts_path,
            chunks_path=chunks_path,
            meta_path=meta_path,
            chroma_path=chroma_path,
            chroma_collection=chroma_collection,
            render_fallback=not args.no_render_fallback,
            fake_embedder=args.fake_embedder,
            skip_fetch=skip_fetch,
            force_reindex=True if args.force_reindex else None,
        )
    except RefreshError as exc:
        print(f"refresh failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 — surface fetch/embed runtime errors
        print(f"refresh failed: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "mode": result.mode,
                "facts_updated": result.facts_updated,
                "chunks_reindexed": result.chunks_reindexed,
                "skipped_embed": result.skipped_embed,
                "fact_count": result.fact_count,
                "chunk_count": result.chunk_count,
                "built_at": result.built_at.isoformat(),
                "facts_path": str(facts_path),
                "chunks_path": str(chunks_path),
                "meta_path": str(meta_path),
                "chroma_path": str(chroma_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
