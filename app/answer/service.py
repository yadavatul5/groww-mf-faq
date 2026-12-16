"""Answer service: PII → schemes → intent → retrieve → LLM → guards."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol, runtime_checkable
from urllib.parse import urlparse

from app.answer.compose import (
    DISCLAIMER,
    AnswerBody,
    Citation,
    FixedResponseStore,
    fixed_response,
    format_footer,
)
from app.answer.guard import guard_sentences, template_sentence
from app.answer.llm import LLMClient, LLMError, LLMNotConfigured, TokenUsage
from app.answer.prompt import completion_token_budget
from app.answer.retrieve import (
    CANONICAL_ATTRIBUTES,
    SCHEME_SECTION_TARGETS,
    RetrievalError,
    RetrievalResult,
    RetrievalStore,
    SourceConflict,
    UnsupportedRetrieval,
    retrieve_attribute,
    retrieve_general,
    retrieve_scheme_section,
)
from app.config import Settings
from app.corpus.sources import SourceCatalog
from app.gate.intent import classify
from app.gate.pii import find_pii
from app.gate.schemes import match_schemes

logger = logging.getLogger(__name__)


class ModelUnavailableError(Exception):
    """LLM required for this factual path but missing or failed → HTTP 502."""


@runtime_checkable
class AnswerStore(RetrievalStore, FixedResponseStore, Protocol):
    """Store surface for Ask: retrieval + fixed links + scheme catalog."""

    catalog: SourceCatalog


@dataclass(frozen=True)
class AskOutcome:
    """Public body plus log-only fields (architecture §13)."""

    body: AnswerBody
    sentence_source: str | None = None  # "model" | "template" | None
    scheme_id: str | None = None
    citation_host: str | None = None
    # Present only when Groq returned a usage object (never logged with Q/A).
    token_usage: TokenUsage | None = None


def _citation_host(url: str) -> str | None:
    return urlparse(url).hostname


def _factual_body(
    *,
    sentences: list[str],
    retrieval: RetrievalResult,
    intent: str = "factual",
) -> AnswerBody:
    text = " ".join(sentences)
    return AnswerBody(
        type="answer",
        intent=intent,
        text=text,
        sentences=list(sentences),
        citation=Citation(label=retrieval.title, url=retrieval.source_url),
        footer=format_footer(retrieval.as_of),
        disclaimer=DISCLAIMER,
    )


def _template_outcome(retrieval: RetrievalResult) -> AskOutcome:
    assert retrieval.fact is not None and retrieval.attribute is not None
    sentence = template_sentence(retrieval.fact, retrieval.attribute)
    body = _factual_body(sentences=[sentence], retrieval=retrieval)
    return AskOutcome(
        body=body,
        sentence_source="template",
        scheme_id=retrieval.scheme_id,
        citation_host=_citation_host(retrieval.source_url),
    )


def _has_attribute_template(retrieval: RetrievalResult) -> bool:
    return (
        retrieval.attribute in CANONICAL_ATTRIBUTES
        and retrieval.fact is not None
        and retrieval.attribute is not None
    )


def _retrieve_for_intent(
    store: AnswerStore,
    question: str,
    *,
    target: str,
    scheme_id: str | None,
) -> RetrievalResult:
    if target in CANONICAL_ATTRIBUTES:
        if not scheme_id:
            raise UnsupportedRetrieval("canonical attribute without scheme_id")
        return retrieve_attribute(store, scheme_id, target)
    if target in SCHEME_SECTION_TARGETS:
        if not scheme_id:
            raise UnsupportedRetrieval("scheme section without scheme_id")
        return retrieve_scheme_section(store, scheme_id, target)
    if target in {"elss_lock_in", "statements", "elss-lock-in", "capital-gains-statement"}:
        return retrieve_general(store, question, target)
    raise UnsupportedRetrieval(f"unknown factual target: {target!r}")


def _call_model(
    llm: LLMClient,
    question: str,
    retrieval: RetrievalResult,
    settings: Settings,
) -> tuple[list[str], TokenUsage | None]:
    budget = completion_token_budget(
        retrieval.target,
        configured_max=settings.llm_max_tokens,
    )
    sentences = llm.generate_sentences(question, retrieval, max_tokens=budget)
    usage = getattr(llm, "last_token_usage", None)
    if usage is not None and not isinstance(usage, TokenUsage):
        usage = None
    return sentences, usage


def answer_question(
    question: str,
    store: AnswerStore,
    settings: Settings,
    llm: LLMClient | None = None,
) -> AskOutcome:
    """Run the full Ask pipeline for one validated question.

    Raises:
        ModelUnavailableError: factual path needs the model and it is missing/failed
            with no fact-row template (maps to HTTP 502 in Phase 7).
    """
    # 1. Privacy gate — never embed or call the model on a hit.
    if find_pii(question):
        body = fixed_response("pii", store)
        return AskOutcome(
            body=body,
            citation_host=_citation_host(body.citation.url),
        )

    # 2. Scheme aliases, then intent.
    scheme_ids = match_schemes(question, store.catalog)
    intent = classify(question, scheme_ids)

    # 3. Fixed refusals / performance — no retrieval, no model.
    if intent.name != "factual":
        # Performance cites the matched Groww scheme page when a scheme was named.
        scheme_for_cite = intent.scheme_id or (
            scheme_ids[0] if len(scheme_ids) == 1 else None
        )
        body = fixed_response(
            intent.name,
            store,
            scheme_id=scheme_for_cite if intent.name == "performance" else None,
        )
        return AskOutcome(
            body=body,
            scheme_id=intent.scheme_id or scheme_for_cite,
            citation_host=_citation_host(body.citation.url),
        )

    assert intent.target is not None

    # 4. Hybrid retrieval (Phase 5).
    try:
        retrieval = _retrieve_for_intent(
            store,
            question,
            target=intent.target,
            scheme_id=intent.scheme_id,
        )
    except (UnsupportedRetrieval, SourceConflict, RetrievalError):
        body = fixed_response("unsupported", store)
        return AskOutcome(
            body=body,
            scheme_id=intent.scheme_id,
            citation_host=_citation_host(body.citation.url),
        )

    # 5. Template-first for Path A canonical attributes (Phase 10C).
    # Skip Groq entirely when template_sentence already has the fact-row value —
    # including category — even when an API key is configured.
    if _has_attribute_template(retrieval):
        return _template_outcome(retrieval)

    # 6. Model for Path B / Path C (no fact-row template) → guards → unsupported.
    raw_sentences: list[str] | None = None
    model_error: Exception | None = None
    token_usage: TokenUsage | None = None

    if llm is None and not settings.llm_configured:
        model_error = LLMNotConfigured("LLM not configured")
    elif llm is None:
        # Settings say configured but caller did not inject a client.
        try:
            from app.answer.llm import GroqLLMClient

            llm = GroqLLMClient.from_settings(settings)
        except LLMNotConfigured as exc:
            model_error = exc

    if llm is not None and model_error is None:
        try:
            raw_sentences, token_usage = _call_model(
                llm, question, retrieval, settings
            )
        except LLMError as exc:
            model_error = exc
            token_usage = getattr(llm, "last_token_usage", None)
            if token_usage is not None and not isinstance(token_usage, TokenUsage):
                token_usage = None
            logger.info(
                "llm_failed target=%s reason=%s",
                retrieval.target,
                type(exc).__name__,
            )

    if raw_sentences is not None:
        # Path B may put the section text in ``value`` as well as passages;
        # include value/category so the number/label guards see the same SOURCE.
        extra_texts: list[str] = []
        if retrieval.value is not None:
            extra_texts.append(str(retrieval.value))
        if retrieval.category is not None:
            extra_texts.append(retrieval.category)
        guarded = guard_sentences(
            raw_sentences,
            citation_url=retrieval.source_url,
            expected_source_url=retrieval.source_url,
            fact=retrieval.fact,
            attribute=retrieval.attribute,
            passages=retrieval.passage_texts,
            extra_texts=extra_texts,
        )
        if guarded.ok and guarded.sentences:
            body = _factual_body(sentences=guarded.sentences, retrieval=retrieval)
            return AskOutcome(
                body=body,
                sentence_source="model",
                scheme_id=retrieval.scheme_id or intent.scheme_id,
                citation_host=_citation_host(retrieval.source_url),
                token_usage=token_usage,
            )

    # Guard failure / empty / model missing — architecture §6.10.
    # Path A attributes already returned above; this is Path B/C only.
    if model_error is not None:
        # Objective / general docs have no fact-row template → 502.
        raise ModelUnavailableError(
            f"model unavailable for target={retrieval.target!r}: {model_error}"
        ) from model_error

    body = fixed_response("unsupported", store)
    return AskOutcome(
        body=body,
        scheme_id=retrieval.scheme_id or intent.scheme_id,
        citation_host=_citation_host(body.citation.url),
        token_usage=token_usage,
    )
