"""Offline tests for scheduled corpus refresh (facts vs holdings paths)."""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path

import polars as pl

from app.corpus.embed import get_embedder
from app.corpus.embed_chunks import run_embed_chunks
from app.corpus.index_chroma import run_index_chroma
from app.corpus.ingest import run_ingest
from app.corpus.refresh import chunk_texts_unchanged, main, run_refresh
from app.corpus.sources import load_sources

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
CATALOG = load_sources(ROOT / "data" / "sources.yaml")


def _copy_fixtures(dest: Path) -> Path:
    shutil.copytree(FIXTURES, dest)
    return dest


def _seed_embedded_corpus(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    fixtures = _copy_fixtures(tmp_path / "fixtures")
    facts_path = tmp_path / "facts.parquet"
    chunks_path = tmp_path / "chunks.parquet"
    meta_path = tmp_path / "corpus.meta.json"
    chroma_path = tmp_path / "chroma_db"

    run_ingest(
        CATALOG,
        html_dir=fixtures,
        facts_path=facts_path,
        chunks_path=chunks_path,
        meta_path=meta_path,
        fetched_on=date(2026, 12, 1),
    )
    embedder = get_embedder("BAAI/bge-small-en-v1.5", fake=True)
    run_embed_chunks(
        chunks_path=chunks_path,
        meta_path=meta_path,
        facts_path=facts_path,
        embedder=embedder,
    )
    run_index_chroma(
        chunks_path=chunks_path,
        facts_path=facts_path,
        meta_path=meta_path,
        chroma_path=chroma_path,
        chroma_collection="mf_faq_chunks",
    )
    return fixtures, facts_path, chunks_path, meta_path


def test_daily_refresh_skips_embed_when_chunk_text_unchanged(tmp_path: Path):
    fixtures, facts_path, chunks_path, meta_path = _seed_embedded_corpus(tmp_path)
    chroma_path = tmp_path / "chroma_db"
    chunks_before = chunks_path.read_bytes()
    chroma_before = sorted(p.name for p in chroma_path.rglob("*") if p.is_file())

    result = run_refresh(
        CATALOG,
        mode="daily",
        raw_dir=fixtures,
        facts_path=facts_path,
        chunks_path=chunks_path,
        meta_path=meta_path,
        chroma_path=chroma_path,
        chroma_collection="mf_faq_chunks",
        fetched_on=date(2026, 12, 15),
        skip_fetch=True,
        fake_embedder=True,
    )

    assert result.facts_updated is True
    assert result.chunks_reindexed is False
    assert result.skipped_embed is True
    assert chunks_path.read_bytes() == chunks_before
    assert sorted(p.name for p in chroma_path.rglob("*") if p.is_file()) == chroma_before

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["last_refresh_mode"] == "daily"
    assert meta["refresh_skipped_embed"] is True
    assert meta["last_facts_refresh_at"]
    facts = pl.read_parquet(facts_path)
    assert facts.height == 5


def test_weekly_refresh_force_reindexes(tmp_path: Path):
    fixtures, facts_path, chunks_path, meta_path = _seed_embedded_corpus(tmp_path)
    chroma_path = tmp_path / "chroma_db"

    result = run_refresh(
        CATALOG,
        mode="weekly",
        raw_dir=fixtures,
        facts_path=facts_path,
        chunks_path=chunks_path,
        meta_path=meta_path,
        chroma_path=chroma_path,
        chroma_collection="mf_faq_chunks",
        fetched_on=date(2026, 12, 15),
        skip_fetch=True,
        fake_embedder=True,
    )

    assert result.chunks_reindexed is True
    assert result.skipped_embed is False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["last_refresh_mode"] == "weekly"
    assert meta["refresh_skipped_embed"] is False
    assert meta["last_chunks_reindex_at"]
    assert meta["embedding_model"]


def test_chunk_texts_unchanged_helper(tmp_path: Path):
    from dataclasses import replace

    from app.corpus.ingest import build_corpus, load_html_map

    fixtures, _facts, chunks_path, _meta = _seed_embedded_corpus(tmp_path)
    html = load_html_map(CATALOG, fixtures)
    _facts_rows, chunks = build_corpus(
        CATALOG, html, fetched_on=date(2026, 12, 15)
    )
    assert chunk_texts_unchanged(chunks, chunks_path) is True
    mutated = [replace(chunks[0], text=chunks[0].text + " changed"), *chunks[1:]]
    assert chunk_texts_unchanged(mutated, chunks_path) is False


def test_cli_fixtures_daily(tmp_path: Path):
    fixtures, facts_path, chunks_path, meta_path = _seed_embedded_corpus(tmp_path)
    chroma_path = tmp_path / "chroma_db"
    code = main(
        [
            "--mode",
            "daily",
            "--fixtures",
            str(fixtures),
            "--sources",
            str(ROOT / "data" / "sources.yaml"),
            "--facts-path",
            str(facts_path),
            "--chunks-path",
            str(chunks_path),
            "--meta-path",
            str(meta_path),
            "--chroma-path",
            str(chroma_path),
            "--chroma-collection",
            "mf_faq_chunks",
            "--fake-embedder",
        ]
    )
    assert code == 0
