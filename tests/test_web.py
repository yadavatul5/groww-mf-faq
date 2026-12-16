"""Phase 8: server-rendered FAQ page and static assets."""

from __future__ import annotations

import shutil
from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient

from app.answer.compose import DISCLAIMER, EXAMPLES, WELCOME
from app.answer.llm import FakeLLMClient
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


def _client(tmp_path: Path) -> TestClient:
    store = _store(tmp_path)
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
    app = create_app(settings=settings, store=store, llm=FakeLLMClient())
    return TestClient(app)


def test_index_renders_brand_disclaimer_and_examples(tmp_path: Path):
    with _client(tmp_path) as client:
        resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    html = resp.text
    assert "HDFC Mutual Fund FAQ" in html
    assert DISCLAIMER in html
    assert WELCOME in html
    assert 'id="faq-form"' in html
    assert 'id="faq-input"' in html
    assert 'id="ask-btn"' in html
    assert 'id="thread-list"' in html
    assert 'id="empty-state"' in html
    assert 'id="clear-btn"' in html
    assert 'placeholder="Ask a factual question (e.g., TER, benchmark, exit load)…"' in html
    for example in EXAMPLES:
        assert example in html
    assert "localStorage" not in html
    assert "/static/styles.css" in html
    assert "/static/app.js" in html
    assert 'href="/static/favicon.svg"' in html
    assert "account_balance" in html
    assert "schemes in scope" not in html.lower()
    assert "hero-visual" in html
    assert "Strict Regulatory Sandbox" in html
    assert "composer-desk" in html


def test_static_assets_served(tmp_path: Path):
    with _client(tmp_path) as client:
        css = client.get("/static/styles.css")
        js = client.get("/static/app.js")
        favicon = client.get("/static/favicon.svg")
    assert css.status_code == 200
    assert "text/css" in css.headers["content-type"]
    assert "--ink:" in css.text
    assert "--accent:" in css.text
    assert "brand-mark" in css.text
    assert "hero-visual" in css.text
    assert "thread-list" in css.text

    assert js.status_code == 200
    assert "javascript" in js.headers["content-type"] or js.headers[
        "content-type"
    ].startswith("text/")
    assert "/api/ask" in js.text
    assert "thread-list" in js.text
    assert "playIdleIntro" in js.text
    assert "sessionStorage" not in js.text
    assert "localStorage.setItem" not in js.text

    assert favicon.status_code == 200
    assert "image/svg+xml" in favicon.headers["content-type"]
    assert 'viewBox="0 0 32 32"' in favicon.text


def test_index_example_chips_are_buttons(tmp_path: Path):
    with _client(tmp_path) as client:
        html = client.get("/").text
    # Idle list + compact composer chips (same five questions each).
    assert html.count('class="example-chip example-card"') == 5
    assert html.count('class="example-chip compact-chip"') == 5
    assert 'data-question="' in html
    assert "Try some factual questions" in html
    assert "Strict Regulatory Sandbox" in html
    for example in EXAMPLES:
        assert example in html
