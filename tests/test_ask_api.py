"""Phase 7: POST /api/ask status codes, validation, and access-log fields."""

from __future__ import annotations

import logging
import shutil
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.answer.llm import FakeLLMClient, LLMTransportError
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
MID_URL = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"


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


@pytest.fixture()
def store(tmp_path: Path) -> CorpusStore:
    return _build_store(tmp_path)


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "sources_path": ROOT / "data" / "sources.yaml",
        "embedding_model": MODEL,
        "llm_base_url": "https://api.groq.com/openai/v1",
        "llm_api_key": "test-key",
        "llm_model": "openai/gpt-oss-120b",
        "question_max_chars": 500,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def _client(
    store: CorpusStore,
    *,
    llm: FakeLLMClient | None = None,
    settings: Settings | None = None,
) -> TestClient:
    app = create_app(
        settings=settings or _settings(),
        store=store,
        llm=llm,
    )
    return TestClient(app)


def test_ask_422_empty_missing_and_too_long(store: CorpusStore):
    with _client(store) as client:
        assert client.post("/api/ask", json={}).status_code == 422
        assert client.post("/api/ask", json={"question": "ab"}).status_code == 422
        assert client.post("/api/ask", json={"question": "   "}).status_code == 422
        assert (
            client.post("/api/ask", json={"question": "x" * 501}).status_code == 422
        )


def test_ask_422_respects_question_max_chars(store: CorpusStore):
    settings = _settings(question_max_chars=10)
    with _client(store, settings=settings) as client:
        # 11 chars after trim → 422 under a 10-char cap.
        resp = client.post("/api/ask", json={"question": "abcdefghijk"})
        assert resp.status_code == 422
        assert "10" in resp.json()["detail"]


def test_ask_200_comparative_refusal(store: CorpusStore, caplog: pytest.LogCaptureFixture):
    llm = FakeLLMClient(sentences=["should not run"])
    with _client(store, llm=llm) as client, caplog.at_level(logging.INFO, logger="app.ask"):
        resp = client.post(
            "/api/ask",
            json={"question": "Which fund is better Mid Cap or Small Cap?"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["type"] == "refusal"
    assert body["intent"] == "comparative"
    assert "disclaimer" in body and body["citation"]["url"]
    assert "sentence_source" not in body
    assert llm.calls == []
    assert "Which fund" not in caplog.text
    assert "intent=comparative" in caplog.text
    assert "request_id=" in caplog.text
    assert "latency_ms=" in caplog.text


def test_ask_200_pii_logs_without_question(
    store: CorpusStore,
    caplog: pytest.LogCaptureFixture,
):
    secret = "ABCDE1234F"
    llm = FakeLLMClient(sentences=["leak"])
    with _client(store, llm=llm) as client, caplog.at_level(logging.INFO, logger="app.ask"):
        resp = client.post(
            "/api/ask",
            json={"question": f"My PAN is {secret} what is TER of Mid Cap?"},
        )
    assert resp.status_code == 200
    assert resp.json()["intent"] == "pii"
    assert resp.json()["type"] == "refusal"
    assert llm.calls == []
    assert secret not in caplog.text
    assert "intent=pii" in caplog.text
    assert "request_id=" in caplog.text
    assert "latency_ms=" in caplog.text


def test_ask_200_performance_no_percent(store: CorpusStore):
    with _client(store, llm=FakeLLMClient()) as client:
        resp = client.post(
            "/api/ask",
            json={"question": "What is the 3 year return of HDFC Mid Cap?"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["intent"] == "performance"
    assert body["type"] == "answer"
    assert "%" not in body["text"]
    assert body["citation"]["url"] == MID_URL


def test_ask_200_attribute_template_without_llm(store: CorpusStore):
    settings = _settings(llm_base_url=None, llm_api_key=None, llm_model=None)
    assert not settings.llm_configured
    with _client(store, settings=settings, llm=None) as client:
        resp = client.post(
            "/api/ask",
            json={
                "question": "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?"
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["type"] == "answer"
    assert body["intent"] == "factual"
    assert body["citation"]["url"] == MID_URL
    assert "sentence_source" not in body
    # Live fixture TER may change; template always includes display name + label.
    assert "HDFC Mid Cap Fund Direct Growth" in body["text"]
    assert "expense ratio" in body["text"].lower() or "total expense ratio" in body["text"].lower()
    assert body["footer"].startswith("Last updated from sources:")


def test_ask_200_attribute_skips_llm_when_configured(
    store: CorpusStore, caplog: pytest.LogCaptureFixture
):
    """Phase 10C: configured FakeLLM is not called for Path A attributes."""
    from app.answer.llm import TokenUsage

    ter = store.facts_by_scheme["hdfc-mid-cap"].expense_ratio
    llm = FakeLLMClient(
        sentences=[f"should not appear {ter}"],
        usage_per_call=TokenUsage(
            prompt_tokens=50, completion_tokens=10, total_tokens=60
        ),
    )
    with _client(store, llm=llm) as client, caplog.at_level(logging.INFO, logger="app.ask"):
        resp = client.post(
            "/api/ask",
            json={
                "question": "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?"
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["intent"] == "factual"
    assert ter in body["text"]
    assert "HDFC Mid Cap Fund Direct Growth" in body["text"]
    assert "sentence_source" not in body
    assert "sentence_source=template" in caplog.text
    assert "prompt_tokens=-" in caplog.text
    assert llm.calls == []
    assert "should not appear" not in caplog.text


def test_ask_logs_token_usage_for_model_path(
    store: CorpusStore, caplog: pytest.LogCaptureFixture
):
    from app.answer.llm import TokenUsage

    llm = FakeLLMClient(
        sentences=["The Scheme invests predominantly in mid-cap stocks."],
        usage_per_call=TokenUsage(
            prompt_tokens=200, completion_tokens=40, total_tokens=240
        ),
    )
    with _client(store, llm=llm) as client, caplog.at_level(logging.INFO, logger="app.ask"):
        resp = client.post(
            "/api/ask",
            json={"question": "What is the investment objective of HDFC Mid Cap?"},
        )
    assert resp.status_code == 200
    assert "sentence_source=model" in caplog.text
    assert "prompt_tokens=200" in caplog.text
    assert "completion_tokens=40" in caplog.text
    assert "total_tokens=240" in caplog.text
    assert len(llm.calls) == 1


def test_ask_502_when_llm_missing_on_objective(store: CorpusStore):
    """Objective has no fact-row template, so a missing LLM is 502 (not unsupported)."""
    settings = _settings(llm_base_url=None, llm_api_key=None, llm_model=None)
    with _client(store, settings=settings, llm=None) as client:
        resp = client.post(
            "/api/ask",
            json={"question": "What is the investment objective of HDFC Mid Cap?"},
        )
    assert resp.status_code == 502
    assert "model" in resp.json()["detail"].lower()


def test_ask_502_when_model_transport_fails_on_objective(store: CorpusStore):
    llm = FakeLLMClient(error=LLMTransportError("down"))
    with _client(store, llm=llm) as client:
        resp = client.post(
            "/api/ask",
            json={"question": "What is the investment objective of HDFC Mid Cap?"},
        )
    assert resp.status_code == 502


def test_ask_503_when_corpus_missing(store: CorpusStore):
    app = create_app(settings=_settings(), store=store, llm=FakeLLMClient())
    with TestClient(app) as client:
        client.app.state.store = None  # type: ignore[attr-defined]
        resp = client.post(
            "/api/ask",
            json={"question": "What is the expense ratio of HDFC Mid Cap?"},
        )
    assert resp.status_code == 503
    assert "corpus" in resp.json()["detail"].lower()


def test_ask_trims_whitespace_before_length_check(store: CorpusStore):
    settings = _settings(llm_base_url=None, llm_api_key=None, llm_model=None)
    with _client(store, settings=settings) as client:
        resp = client.post(
            "/api/ask",
            json={
                "question": "  What is the expense ratio of HDFC Mid Cap?  "
            },
        )
    assert resp.status_code == 200
    assert resp.json()["intent"] == "factual"
