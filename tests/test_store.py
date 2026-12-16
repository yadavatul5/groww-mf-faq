"""Phase 3: CorpusStore.load against a temp facts + Chroma corpus."""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path

import pytest

from app.answer.retrieve import RetrievalStore, retrieve_attribute
from app.config import Settings
from app.corpus.embed import FakeEmbedder
from app.corpus.embed_chunks import run_embed_chunks
from app.corpus.index_chroma import run_index_chroma
from app.corpus.ingest import run_ingest
from app.corpus.sources import load_sources
from app.corpus.store import (
    CorpusInvalidError,
    CorpusMissingError,
    CorpusStore,
    load_facts,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
CATALOG = load_sources(ROOT / "data" / "sources.yaml")
MODEL = "BAAI/bge-small-en-v1.5"


def _build_indexed_corpus(tmp_path: Path) -> Settings:
    fixtures = tmp_path / "fixtures"
    shutil.copytree(FIXTURES, fixtures)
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
        fetched_on=date(2026, 12, 15),
    )
    run_embed_chunks(
        chunks_path=chunks_path,
        meta_path=meta_path,
        facts_path=facts_path,
        embedder=FakeEmbedder(model_id=MODEL),
    )
    run_index_chroma(
        chunks_path=chunks_path,
        facts_path=facts_path,
        meta_path=meta_path,
        chroma_path=chroma_path,
        chroma_collection="mf_faq_chunks",
    )
    return Settings(
        sources_path=ROOT / "data" / "sources.yaml",
        facts_path=facts_path,
        chunks_path=chunks_path,
        corpus_meta_path=meta_path,
        chroma_path=chroma_path,
        chroma_collection="mf_faq_chunks",
        embedding_model=MODEL,
        retrieval_top_k=4,
        retrieval_min_score=0.45,
    )


def test_load_facts_from_parquet(tmp_path: Path):
    settings = _build_indexed_corpus(tmp_path)
    facts = load_facts(settings.facts_path)
    assert len(facts) == 5
    assert "hdfc-mid-cap" in facts
    assert facts["hdfc-mid-cap"].expense_ratio.endswith("%")


def test_corpus_store_load_success(tmp_path: Path):
    settings = _build_indexed_corpus(tmp_path)
    store = CorpusStore.load(
        settings,
        embedder=FakeEmbedder(model_id=MODEL),
        catalog=CATALOG,
    )
    assert isinstance(store, RetrievalStore)
    assert len(store.facts_by_scheme) == 5
    assert store.chunk_count >= 40
    assert store.embedding_model == MODEL
    assert store.corpus_as_of == max(f.as_of for f in store.facts_by_scheme.values())
    assert any("groww.in" in url for url in store.citation_urls)
    assert not any("hdfcfund.com" in url for url in store.citation_urls)

    # Store satisfies Phase 5 retrieve without re-wiring.
    result = retrieve_attribute(store, "hdfc-mid-cap", "expense_ratio")
    assert result.scheme_id == "hdfc-mid-cap"
    assert result.source_url.startswith("https://groww.in/")


def test_missing_facts_raises(tmp_path: Path):
    settings = Settings(
        sources_path=ROOT / "data" / "sources.yaml",
        facts_path=tmp_path / "missing-facts.parquet",
        corpus_meta_path=tmp_path / "corpus.meta.json",
        chroma_path=tmp_path / "chroma_db",
        embedding_model=MODEL,
    )
    # Minimal meta so load fails on facts, not meta.
    settings.corpus_meta_path.write_text(
        json.dumps(
            {
                "built_at": "2026-12-15T00:00:00Z",
                "embedding_model": MODEL,
                "fact_count": 5,
                "chunk_count": 46,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CorpusMissingError, match="ingest"):
        CorpusStore.load(
            settings,
            embedder=FakeEmbedder(model_id=MODEL),
            catalog=CATALOG,
        )


def test_missing_chroma_raises(tmp_path: Path):
    settings = _build_indexed_corpus(tmp_path)
    settings = settings.model_copy(
        update={"chroma_path": tmp_path / "no-chroma-here"}
    )
    with pytest.raises(CorpusMissingError, match="index_chroma"):
        CorpusStore.load(
            settings,
            embedder=FakeEmbedder(model_id=MODEL),
            catalog=CATALOG,
        )


def test_embedding_model_mismatch_raises(tmp_path: Path):
    settings = _build_indexed_corpus(tmp_path)
    settings = settings.model_copy(update={"embedding_model": "other/model"})
    with pytest.raises(CorpusInvalidError, match="embedding model mismatch"):
        CorpusStore.load(
            settings,
            embedder=FakeEmbedder(model_id="other/model"),
            catalog=CATALOG,
        )
