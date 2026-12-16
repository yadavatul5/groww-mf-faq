"""Phase 10B: in-memory rate limit on POST /api/ask."""

from __future__ import annotations

import logging
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.answer.llm import FakeLLMClient
from app.api.rate_limit import InMemoryRateLimiter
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
QUESTION = "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?"


def _build_store(tmp_path: Path) -> CorpusStore:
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


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "sources_path": ROOT / "data" / "sources.yaml",
        "embedding_model": MODEL,
        "llm_base_url": None,
        "llm_api_key": None,
        "llm_model": None,
        "rate_limit_ask_max_requests": 10,
        "rate_limit_ask_window_seconds": 60,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def _client(store: CorpusStore, *, settings: Settings | None = None) -> TestClient:
    return TestClient(
        create_app(
            settings=settings or _settings(),
            store=store,
            llm=FakeLLMClient(),
        )
    )


def test_limiter_allows_then_blocks_and_resets():
    limiter = InMemoryRateLimiter(max_requests=2, window_seconds=10)
    assert limiter.check("a", now=0.0).allowed
    assert limiter.check("a", now=1.0).allowed
    blocked = limiter.check("a", now=2.0)
    assert not blocked.allowed
    assert blocked.retry_after_seconds >= 1
    assert limiter.check("a", now=10.1).allowed


def test_limiter_isolates_clients():
    limiter = InMemoryRateLimiter(max_requests=1, window_seconds=60)
    assert limiter.check("client-a", now=0.0).allowed
    assert not limiter.check("client-a", now=0.1).allowed
    assert limiter.check("client-b", now=0.1).allowed


def test_limiter_concurrent_respects_max():
    limiter = InMemoryRateLimiter(max_requests=5, window_seconds=60)
    allowed = 0
    lock = threading.Lock()

    def once() -> None:
        nonlocal allowed
        if limiter.check("burst", now=1.0).allowed:
            with lock:
                allowed += 1

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: once(), range(20)))
    assert allowed == 5


def test_ask_under_limit_succeeds(tmp_path: Path):
    store = _build_store(tmp_path)
    settings = _settings(rate_limit_ask_max_requests=5)
    with _client(store, settings=settings) as client:
        for _ in range(5):
            resp = client.post("/api/ask", json={"question": QUESTION})
            assert resp.status_code == 200


def test_ask_exceeds_limit_returns_429(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    store = _build_store(tmp_path)
    settings = _settings(rate_limit_ask_max_requests=3)
    with _client(store, settings=settings) as client, caplog.at_level(
        logging.INFO, logger="app.ask"
    ):
        for _ in range(3):
            assert (
                client.post("/api/ask", json={"question": QUESTION}).status_code == 200
            )
        resp = client.post("/api/ask", json={"question": QUESTION})
    assert resp.status_code == 429
    assert "Retry-After" in resp.headers
    assert int(resp.headers["Retry-After"]) >= 1
    assert "too many" in resp.json()["detail"].lower()
    assert QUESTION not in caplog.text
    assert "rate_limited=1" in caplog.text


def test_ask_rate_limit_resets_after_window(tmp_path: Path):
    store = _build_store(tmp_path)
    settings = _settings(
        rate_limit_ask_max_requests=1,
        rate_limit_ask_window_seconds=10,
    )
    with _client(store, settings=settings) as client:
        assert client.post("/api/ask", json={"question": QUESTION}).status_code == 200
        assert client.post("/api/ask", json={"question": QUESTION}).status_code == 429
        limiter = client.app.state.ask_rate_limiter
        assert limiter is not None
        client_key = next(iter(limiter._hits.keys()))
        oldest = limiter._hits[client_key][0]
        # Advance past the window relative to the real monotonic hits.
        assert limiter.check(client_key, now=oldest + 11.0).allowed


def test_health_and_meta_unaffected_when_ask_limited(tmp_path: Path):
    store = _build_store(tmp_path)
    settings = _settings(rate_limit_ask_max_requests=1)
    with _client(store, settings=settings) as client:
        assert client.post("/api/ask", json={"question": QUESTION}).status_code == 200
        assert client.post("/api/ask", json={"question": QUESTION}).status_code == 429
        assert client.get("/health").status_code == 200
        assert client.get("/api/meta").status_code == 200


def test_independent_forwarded_clients(tmp_path: Path):
    store = _build_store(tmp_path)
    settings = _settings(rate_limit_ask_max_requests=1)
    with _client(store, settings=settings) as client:
        a = client.post(
            "/api/ask",
            json={"question": QUESTION},
            headers={"X-Forwarded-For": "203.0.113.10"},
        )
        b = client.post(
            "/api/ask",
            json={"question": QUESTION},
            headers={"X-Forwarded-For": "203.0.113.20"},
        )
        a_again = client.post(
            "/api/ask",
            json={"question": QUESTION},
            headers={"X-Forwarded-For": "203.0.113.10"},
        )
    assert a.status_code == 200
    assert b.status_code == 200
    assert a_again.status_code == 429


def test_frontend_handles_429_message(tmp_path: Path):
    store = _build_store(tmp_path)
    with _client(store) as client:
        js = client.get("/static/app.js").text
    assert "status === 429" in js
    assert "Too many questions" in js
