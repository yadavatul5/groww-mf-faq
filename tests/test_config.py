from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings

ENV_VARS = [
    "SOURCES_PATH",
    "FACTS_PATH",
    "CHUNKS_PATH",
    "CHROMA_PATH",
    "CHROMA_COLLECTION",
    "CORPUS_META_PATH",
    "EMBEDDING_MODEL",
    "RETRIEVAL_MIN_SCORE",
    "RETRIEVAL_TOP_K",
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL",
    "LLM_TIMEOUT_SECONDS",
    "LLM_MAX_TOKENS",
    "QUESTION_MAX_CHARS",
    "RATE_LIMIT_ASK_MAX_REQUESTS",
    "RATE_LIMIT_ASK_WINDOW_SECONDS",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    # Run in an empty dir so a developer's real .env is never picked up.
    monkeypatch.chdir(tmp_path)


def test_defaults():
    s = Settings()
    assert s.sources_path == Path("data/sources.yaml")
    assert s.facts_path == Path("data/facts.parquet")
    assert s.chunks_path == Path("data/chunks.parquet")
    assert s.chroma_path == Path("data/chroma_db")
    assert s.chroma_collection == "mf_faq_chunks"
    assert s.corpus_meta_path == Path("data/corpus.meta.json")
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.retrieval_min_score == 0.45
    assert s.retrieval_top_k == 4
    assert s.llm_base_url is None
    assert s.llm_api_key is None
    assert s.llm_model is None
    assert s.llm_timeout_seconds == 20
    assert s.llm_max_tokens == 512
    assert s.question_max_chars == 500
    assert s.rate_limit_ask_max_requests == 10
    assert s.rate_limit_ask_window_seconds == 60
    assert s.llm_configured is False


def test_env_var_override(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_TOP_K", "8")
    monkeypatch.setenv("QUESTION_MAX_CHARS", "250")
    s = Settings()
    assert s.retrieval_top_k == 8
    assert s.question_max_chars == 250


def test_dotenv_override(tmp_path):
    (tmp_path / ".env").write_text(
        "SOURCES_PATH=custom/sources.yaml\n"
        "FACTS_PATH=custom/facts.parquet\n"
        "EMBEDDING_MODEL=custom/model\n"
        "RETRIEVAL_MIN_SCORE=0.6\n"
    )
    s = Settings()
    assert s.sources_path == Path("custom/sources.yaml")
    assert s.facts_path == Path("custom/facts.parquet")
    assert s.embedding_model == "custom/model"
    assert s.retrieval_min_score == 0.6


def test_blank_values_are_unset(tmp_path):
    (tmp_path / ".env").write_text("LLM_BASE_URL=\nLLM_API_KEY=\nLLM_MODEL=\n")
    s = Settings()
    assert s.llm_base_url is None
    assert s.llm_api_key is None
    assert s.llm_model is None
    assert s.llm_configured is False


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("RETRIEVAL_MIN_SCORE", "0"),
        ("RETRIEVAL_MIN_SCORE", "-0.1"),
        ("RETRIEVAL_MIN_SCORE", "1.1"),
        ("RETRIEVAL_TOP_K", "0"),
        ("QUESTION_MAX_CHARS", "2"),
        ("LLM_TIMEOUT_SECONDS", "0"),
        ("LLM_TIMEOUT_SECONDS", "-1"),
        ("LLM_MAX_TOKENS", "0"),
        ("LLM_MAX_TOKENS", "-5"),
        ("RATE_LIMIT_ASK_MAX_REQUESTS", "0"),
        ("RATE_LIMIT_ASK_WINDOW_SECONDS", "0"),
        ("RATE_LIMIT_ASK_WINDOW_SECONDS", "-1"),
    ],
)
def test_invalid_thresholds(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        Settings()


def test_llm_configured(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-120b")
    assert Settings().llm_configured is False  # key missing
    monkeypatch.setenv("LLM_API_KEY", "sk-secret-value")
    assert Settings().llm_configured is True


def test_secret_redaction(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-secret-value")
    s = Settings()
    assert "sk-secret-value" not in repr(s)
    assert "sk-secret-value" not in str(s)
    assert "sk-secret-value" not in repr(s.llm_api_key)
    assert s.llm_api_key.get_secret_value() == "sk-secret-value"
