"""POST /api/ask — validate, run the answer service, map errors to status codes."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.answer.compose import AnswerBody
from app.answer.llm import LLMClient
from app.answer.service import ModelUnavailableError, answer_question
from app.api.rate_limit import InMemoryRateLimiter, client_id_for_request
from app.config import Settings
from app.corpus.store import CorpusStore

router = APIRouter(tags=["ask"])
logger = logging.getLogger("app.ask")

_RATE_LIMIT_DETAIL = (
    "Too many questions from this client. Please wait a minute and try again."
)


class AskRequest(BaseModel):
    """Raw body; length is checked after trim against Settings.question_max_chars."""

    question: str = Field(..., description="Factual scheme question")


class CitationOut(BaseModel):
    label: str
    url: str


class AskResponse(BaseModel):
    type: Literal["answer", "refusal"]
    intent: str
    text: str
    sentences: list[str]
    citation: CitationOut
    footer: str
    disclaimer: str


class ErrorBody(BaseModel):
    detail: str


def _settings(request: Request) -> Settings:
    settings = getattr(request.app.state, "settings", None)
    if settings is None:
        raise HTTPException(status_code=503, detail="settings are not loaded")
    return settings


def _store_or_503(request: Request) -> CorpusStore:
    store = getattr(request.app.state, "store", None)
    if store is None:
        raise HTTPException(
            status_code=503,
            detail="corpus is not loaded",
        )
    return store


def _llm(request: Request) -> LLMClient | None:
    return getattr(request.app.state, "llm", None)


def _rate_limiter(request: Request) -> InMemoryRateLimiter | None:
    return getattr(request.app.state, "ask_rate_limiter", None)


def _validate_question(raw: str, *, max_chars: int) -> str:
    """Trim and enforce 3..max_chars. Do not echo the question in errors."""
    if not isinstance(raw, str):
        raise HTTPException(status_code=422, detail="question must be a string")
    question = raw.strip()
    if len(question) < 3 or len(question) > max_chars:
        raise HTTPException(
            status_code=422,
            detail=f"question must be between 3 and {max_chars} characters after trim",
        )
    return question


def _log_ask(
    *,
    request_id: str,
    intent: str,
    scheme_id: str | None,
    citation_host: str | None,
    latency_ms: int,
    sentence_source: str | None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
) -> None:
    """Access log fields from architecture §13 — never the question or completion."""
    logger.info(
        "ask request_id=%s intent=%s scheme_id=%s citation_host=%s "
        "latency_ms=%s sentence_source=%s prompt_tokens=%s "
        "completion_tokens=%s total_tokens=%s",
        request_id,
        intent,
        scheme_id or "-",
        citation_host or "-",
        latency_ms,
        sentence_source or "-",
        prompt_tokens if prompt_tokens is not None else "-",
        completion_tokens if completion_tokens is not None else "-",
        total_tokens if total_tokens is not None else "-",
    )


def _to_response(body: AnswerBody) -> AskResponse:
    return AskResponse.model_validate(body.to_dict())


@router.post(
    "/ask",
    response_model=AskResponse,
    responses={
        422: {"model": ErrorBody},
        429: {"model": ErrorBody},
        502: {"model": ErrorBody},
        503: {"model": ErrorBody},
    },
)
def post_ask(payload: AskRequest, request: Request) -> AskResponse:
    """Answer or refuse one question. Validation runs before PII / retrieval / LLM."""
    request_id = uuid.uuid4().hex
    started = time.perf_counter()
    settings = _settings(request)

    # Cheap abuse guard before retrieval / embedding / LLM (architecture §13).
    limiter = _rate_limiter(request)
    if limiter is not None:
        decision = limiter.check(client_id_for_request(request))
        if not decision.allowed:
            logger.info(
                "ask request_id=%s rate_limited=1 retry_after=%s",
                request_id,
                decision.retry_after_seconds,
            )
            raise HTTPException(
                status_code=429,
                detail=_RATE_LIMIT_DETAIL,
                headers={"Retry-After": str(decision.retry_after_seconds)},
            )

    # Validate before loading the store so a bad body never hits PII patterns
    # with a logged copy of the raw question.
    question = _validate_question(
        payload.question,
        max_chars=settings.question_max_chars,
    )
    store = _store_or_503(request)

    try:
        outcome = answer_question(
            question,
            store,
            settings,
            llm=_llm(request),
        )
    except ModelUnavailableError:
        latency_ms = int((time.perf_counter() - started) * 1000)
        _log_ask(
            request_id=request_id,
            intent="factual",
            scheme_id=None,
            citation_host=None,
            latency_ms=latency_ms,
            sentence_source=None,
        )
        raise HTTPException(
            status_code=502,
            detail="model unavailable and no template fallback",
        ) from None

    latency_ms = int((time.perf_counter() - started) * 1000)
    usage = outcome.token_usage
    _log_ask(
        request_id=request_id,
        intent=outcome.body.intent,
        scheme_id=outcome.scheme_id,
        citation_host=outcome.citation_host,
        latency_ms=latency_ms,
        sentence_source=outcome.sentence_source,
        prompt_tokens=usage.prompt_tokens if usage is not None else None,
        completion_tokens=usage.completion_tokens if usage is not None else None,
        total_tokens=usage.total_tokens if usage is not None else None,
    )
    return _to_response(outcome.body)


def ask_log_format_example() -> dict[str, Any]:
    """Documented field set for tests (not used at runtime)."""
    return {
        "request_id": "hex",
        "intent": "pii",
        "scheme_id": "-",
        "citation_host": "host",
        "latency_ms": 0,
        "sentence_source": "-",
        "prompt_tokens": "-",
        "completion_tokens": "-",
        "total_tokens": "-",
    }
