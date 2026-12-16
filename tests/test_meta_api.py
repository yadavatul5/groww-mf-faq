"""Phase 3: GET /api/meta and GET /health without LLM settings."""

from __future__ import annotations

import shutil
from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient

from app.answer.compose import DISCLAIMER, EXAMPLES, WELCOME, format_footer
from app.config import Settings
from app.corpus.embed import FakeEmbedder
from app.corpus.embed_chunks import run_embed_chunks
from app.corpus.index_chroma import run_index_chroma
from app.corpus.ingest import run_ingest
from app.corpus.sources import load_sources
from app.corpus.store import CorpusStore
from app.main import create_app

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
CATALOG = load_sources(ROOT / "data" / "sources.yaml")
MODEL = "BAAI/bge-small-en-v1.5"


def _store(tmp_path: Path) -> CorpusStore:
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


def test_format_footer_shape():
    assert format_footer(date(2026, 11, 30)) == (
        "Last updated from sources: 30 November 2026"
    )


def test_meta_and_health_without_llm(tmp_path: Path):
    store = _store(tmp_path)
    # Explicitly omit LLM settings — endpoints must still work.
    settings = Settings(
        sources_path=ROOT / "data" / "sources.yaml",
        facts_path=tmp_path / "facts.parquet",
        chroma_path=tmp_path / "chroma_db",
        corpus_meta_path=tmp_path / "corpus.meta.json",
        embedding_model=MODEL,
        llm_base_url=None,
        llm_api_key=None,
        llm_model=None,
    )
    assert not settings.llm_configured

    app = create_app(settings=settings, store=store)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "corpus_loaded": True}

        meta = client.get("/api/meta")
        assert meta.status_code == 200
        body = meta.json()
        assert body["amc"] == "HDFC Mutual Fund"
        assert body["disclaimer"] == DISCLAIMER
        assert body["welcome"] == WELCOME
        assert body["examples"] == list(EXAMPLES)
        assert len(body["schemes"]) == 5
        assert {s["id"] for s in body["schemes"]} == {
            "hdfc-mid-cap",
            "hdfc-small-cap",
            "hdfc-large-cap",
            "hdfc-silver-etf-fof",
            "hdfc-multi-cap",
        }
        assert body["corpus_as_of"] == store.corpus_as_of.isoformat()
        for scheme in body["schemes"]:
            assert "name" in scheme and scheme["name"]
