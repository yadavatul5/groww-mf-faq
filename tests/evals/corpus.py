"""Build a fixture-backed CorpusStore for offline evals (no network)."""

from __future__ import annotations

import shutil
from datetime import date
from pathlib import Path

from app.config import Settings
from app.corpus.embed import FakeEmbedder
from app.corpus.embed_chunks import run_embed_chunks
from app.corpus.index_chroma import run_index_chroma
from app.corpus.ingest import run_ingest
from app.corpus.sources import load_sources
from app.corpus.store import CorpusStore

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures"
CATALOG = load_sources(ROOT / "data" / "sources.yaml")
MODEL = "BAAI/bge-small-en-v1.5"


def build_eval_store(tmp_path: Path) -> CorpusStore:
    """Ingest + fake-embed + Chroma from ``tests/fixtures`` into ``tmp_path``."""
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
    settings = Settings(
        sources_path=ROOT / "data" / "sources.yaml",
        facts_path=facts_path,
        chunks_path=chunks_path,
        corpus_meta_path=meta_path,
        chroma_path=chroma_path,
        chroma_collection="mf_faq_chunks",
        embedding_model=MODEL,
    )
    return CorpusStore.load(
        settings,
        embedder=FakeEmbedder(model_id=MODEL),
        catalog=CATALOG,
    )


def eval_settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "sources_path": ROOT / "data" / "sources.yaml",
        "embedding_model": MODEL,
        "llm_base_url": None,
        "llm_api_key": None,
        "llm_model": None,
        "question_max_chars": 500,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]
