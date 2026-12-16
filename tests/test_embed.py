"""Phase 2E: document embedding over existing chunks (fake embedder in CI)."""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from app.corpus.embed import BGE_SMALL_DIM, FakeEmbedder, get_embedder
from app.corpus.embed_chunks import (
    EmbedChunksError,
    apply_embeddings,
    main,
    run_embed_chunks,
)
from app.corpus.ingest import run_ingest
from app.corpus.sources import load_sources

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
CATALOG = load_sources(ROOT / "data" / "sources.yaml")


def _seed_corpus(tmp_path: Path) -> tuple[Path, Path, Path]:
    fixtures = tmp_path / "fixtures"
    shutil.copytree(FIXTURES, fixtures)
    facts_path = tmp_path / "facts.parquet"
    chunks_path = tmp_path / "chunks.parquet"
    meta_path = tmp_path / "corpus.meta.json"
    run_ingest(
        CATALOG,
        html_dir=fixtures,
        facts_path=facts_path,
        chunks_path=chunks_path,
        meta_path=meta_path,
        fetched_on=date(2026, 12, 15),
    )
    return facts_path, chunks_path, meta_path


def test_fake_embedder_dimension_and_stability():
    embedder = FakeEmbedder(model_id="fake/test", dimension=BGE_SMALL_DIM)
    assert embedder.model_id == "fake/test"
    assert embedder.dimension == BGE_SMALL_DIM
    docs = embedder.embed_documents(["expense ratio", "exit load"])
    assert len(docs) == 2
    assert all(len(v) == BGE_SMALL_DIM for v in docs)
    assert docs[0] != docs[1]
    assert embedder.embed_query("expense ratio") == docs[0]


def test_get_embedder_fake_factory():
    embedder = get_embedder("BAAI/bge-small-en-v1.5", fake=True)
    assert isinstance(embedder, FakeEmbedder)
    assert embedder.model_id == "BAAI/bge-small-en-v1.5"


def test_apply_embeddings_preserves_ids_and_texts(tmp_path: Path):
    _, chunks_path, _ = _seed_corpus(tmp_path)
    frame = pl.read_parquet(chunks_path)
    before_ids = frame["chunk_id"].to_list()
    before_texts = frame["text"].to_list()
    assert all(length == 0 for length in frame["embedding"].list.len().to_list())

    embedder = FakeEmbedder(model_id="BAAI/bge-small-en-v1.5")
    embedded = apply_embeddings(frame, embedder)

    assert embedded["chunk_id"].to_list() == before_ids
    assert embedded["text"].to_list() == before_texts
    lengths = embedded["embedding"].list.len().to_list()
    assert lengths == [BGE_SMALL_DIM] * frame.height


def test_run_embed_chunks_writes_vectors_and_meta_leaves_facts(tmp_path: Path):
    facts_path, chunks_path, meta_path = _seed_corpus(tmp_path)
    facts_before = facts_path.read_bytes()
    chunks_before = pl.read_parquet(chunks_path)
    before_ids = chunks_before["chunk_id"].to_list()
    before_texts = chunks_before["text"].to_list()

    meta = run_embed_chunks(
        chunks_path=chunks_path,
        meta_path=meta_path,
        facts_path=facts_path,
        embedder=FakeEmbedder(model_id="BAAI/bge-small-en-v1.5"),
    )

    assert meta.embedding_model == "BAAI/bge-small-en-v1.5"
    assert meta.chunk_count == chunks_before.height
    assert meta.fact_count == 5
    assert facts_path.read_bytes() == facts_before

    after = pl.read_parquet(chunks_path)
    assert after["chunk_id"].to_list() == before_ids
    assert after["text"].to_list() == before_texts
    assert after["embedding"].list.len().unique().to_list() == [BGE_SMALL_DIM]

    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    assert payload["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert payload["chunk_count"] == chunks_before.height
    assert payload["fact_count"] == 5


def test_cli_fake_mode(tmp_path: Path):
    facts_path, chunks_path, meta_path = _seed_corpus(tmp_path)
    facts_before = facts_path.read_bytes()

    code = main(
        [
            "--chunks-path",
            str(chunks_path),
            "--meta-path",
            str(meta_path),
            "--facts-path",
            str(facts_path),
            "--model",
            "BAAI/bge-small-en-v1.5",
            "--fake",
        ]
    )
    assert code == 0
    assert facts_path.read_bytes() == facts_before
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    assert payload["embedding_model"] == "BAAI/bge-small-en-v1.5"


def test_missing_chunks_file_fails(tmp_path: Path):
    with pytest.raises(EmbedChunksError, match="missing chunks file"):
        run_embed_chunks(
            chunks_path=tmp_path / "missing.parquet",
            meta_path=tmp_path / "corpus.meta.json",
            facts_path=tmp_path / "facts.parquet",
            embedder=FakeEmbedder(),
        )
