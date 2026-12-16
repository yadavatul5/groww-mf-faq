"""Groq OpenAI-compatible chat client for factual sentence generation."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import httpx

from app.answer.prompt import (
    build_messages,
    build_repair_messages,
    completion_token_budget,
)
from app.answer.retrieve import RetrievalResult
from app.config import Settings

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(
    r"```(?:json)?\s*(\{.*?\})\s*```",
    re.DOTALL | re.IGNORECASE,
)


class LLMError(Exception):
    """Base class for model failures the service maps to template / 502."""


class LLMNotConfigured(LLMError):
    """Base URL, API key, or model is missing."""


class LLMTransportError(LLMError):
    """HTTP / network failure after retries."""


class LLMResponseError(LLMError):
    """Model returned unusable content after repair."""


@runtime_checkable
class LLMClient(Protocol):
    """Minimal surface used by the answer service."""

    def generate_sentences(
        self,
        question: str,
        retrieval: RetrievalResult,
        *,
        max_tokens: int | None = None,
    ) -> list[str]:
        """Return 0–3 sentence strings parsed from the model JSON."""


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from model text; tolerate optional markdown fences."""
    raw = text.strip()
    if not raw:
        raise LLMResponseError("empty model content")

    candidates: list[str] = [raw]
    fenced = _JSON_FENCE_RE.search(raw)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    # First {...} span when prose wraps the object.
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw[start : end + 1])

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
            continue
        if isinstance(payload, dict):
            return payload
        last_error = LLMResponseError("JSON root is not an object")
    raise LLMResponseError(f"invalid JSON: {last_error}") from last_error


def parse_sentences_payload(payload: dict[str, Any]) -> list[str]:
    """Extract the ``sentences`` list; missing/null → empty list."""
    if "sentences" not in payload:
        raise LLMResponseError("missing sentences key")
    value = payload["sentences"]
    if value is None:
        return []
    if not isinstance(value, list):
        raise LLMResponseError("sentences is not a list")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise LLMResponseError("non-string sentence")
        out.append(item)
    return out


def parse_model_content(content: str) -> list[str]:
    return parse_sentences_payload(_extract_json_object(content))


@dataclass
class FakeLLMClient:
    """Deterministic stand-in for tests; never opens the network."""

    sentences: list[str] = field(default_factory=list)
    error: Exception | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    def generate_sentences(
        self,
        question: str,
        retrieval: RetrievalResult,
        *,
        max_tokens: int | None = None,
    ) -> list[str]:
        self.calls.append(
            {
                "question": question,
                "target": retrieval.target,
                "max_tokens": max_tokens,
            }
        )
        if self.error is not None:
            raise self.error
        return list(self.sentences)


@dataclass
class GroqLLMClient:
    """Chat Completions client for Groq's OpenAI-compatible endpoint."""

    base_url: str
    api_key: str
    model: str
    timeout_seconds: float = 20.0
    max_tokens: int = 300
    _client: httpx.Client | None = field(default=None, repr=False)

    @classmethod
    def from_settings(cls, settings: Settings) -> GroqLLMClient:
        if not settings.llm_configured:
            raise LLMNotConfigured("LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL are required")
        assert settings.llm_base_url is not None
        assert settings.llm_model is not None
        assert settings.llm_api_key is not None
        return cls(
            base_url=settings.llm_base_url.rstrip("/"),
            api_key=settings.llm_api_key.get_secret_value(),
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_tokens=settings.llm_max_tokens,
        )

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> GroqLLMClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _post_chat(self, messages: list[dict[str, str]], *, max_tokens: int) -> str:
        # gpt-oss spends completion budget on hidden reasoning; without a low
        # effort hint, json_object mode often hits max_tokens before valid JSON.
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        if "gpt-oss" in self.model:
            body["reasoning_effort"] = "low"
        last_error: Exception | None = None
        # One retry on HTTP 429 / 5xx (architecture §6.8).
        for attempt in range(2):
            try:
                response = self._http().post("/chat/completions", json=body)
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt == 0:
                    continue
                raise LLMTransportError(f"LLM request failed: {exc}") from exc

            if response.status_code in {429, 500, 502, 503, 504} and attempt == 0:
                last_error = LLMTransportError(
                    f"LLM HTTP {response.status_code}: {response.text[:200]}"
                )
                continue
            if response.status_code >= 400:
                raise LLMTransportError(
                    f"LLM HTTP {response.status_code}: {response.text[:200]}"
                )
            try:
                data = response.json()
                content = data["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                raise LLMResponseError(f"unexpected LLM response shape: {exc}") from exc
            if not isinstance(content, str):
                raise LLMResponseError("message content is not a string")
            return content

        raise LLMTransportError(f"LLM request failed after retry: {last_error}")

    def generate_sentences(
        self,
        question: str,
        retrieval: RetrievalResult,
        *,
        max_tokens: int | None = None,
    ) -> list[str]:
        budget = max_tokens
        if budget is None:
            budget = completion_token_budget(
                retrieval.target,
                configured_max=self.max_tokens,
            )
        messages = build_messages(question, retrieval)
        content = self._post_chat(messages, max_tokens=budget)
        try:
            return parse_model_content(content)
        except LLMResponseError as first_error:
            # One repair call with the parser error (architecture §6.8).
            repair = build_repair_messages(
                question,
                retrieval,
                bad_content=content,
                parse_error=str(first_error),
            )
            # Keep repair completions tiny — only need a short JSON object.
            repair_budget = min(budget, 160)
            repaired = self._post_chat(repair, max_tokens=repair_budget)
            try:
                return parse_model_content(repaired)
            except LLMResponseError as second_error:
                raise LLMResponseError(
                    f"JSON repair failed: {second_error}"
                ) from second_error
