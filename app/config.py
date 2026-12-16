"""Typed environment configuration shared by every module."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    sources_path: Path = Path("data/sources.yaml")
    facts_path: Path = Path("data/facts.parquet")
    chunks_path: Path = Path("data/chunks.parquet")
    chroma_path: Path = Path("data/chroma_db")
    chroma_collection: str = "mf_faq_chunks"
    corpus_meta_path: Path = Path("data/corpus.meta.json")

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    retrieval_min_score: float = Field(default=0.45, gt=0, le=1)
    retrieval_top_k: int = Field(default=4, ge=1)

    # LLM provider: Groq via its OpenAI-compatible endpoint
    # (https://api.groq.com/openai/v1) with openai/gpt-oss-120b.
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None
    llm_model: str | None = None
    llm_timeout_seconds: float = Field(default=20, gt=0)
    # gpt-oss spends many completion tokens on hidden reasoning before JSON;
    # holdings/sector answers need ~512 (see completion_token_budget).
    llm_max_tokens: int = Field(default=512, gt=0)

    question_max_chars: int = Field(default=500, ge=3)

    # POST /api/ask abuse guard (in-memory, per process — see architecture §13).
    rate_limit_ask_max_requests: int = Field(default=10, ge=1)
    rate_limit_ask_window_seconds: float = Field(default=60, gt=0)

    @field_validator(
        "llm_base_url",
        "llm_api_key",
        "llm_model",
        mode="before",
    )
    @classmethod
    def _blank_to_none(cls, value: Any) -> Any:
        """Treat empty/whitespace values (e.g. `LLM_API_KEY=` in .env) as unset."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def llm_configured(self) -> bool:
        """True when base URL, API key, and model are all non-empty."""
        return bool(
            self.llm_base_url
            and self.llm_model
            and self.llm_api_key
            and self.llm_api_key.get_secret_value()
        )
