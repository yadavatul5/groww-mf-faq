"""Phase 6: Groq LLM client parsing, retries, and repair (httpx MockTransport)."""

from __future__ import annotations

import json
from datetime import date

import httpx
import pytest

from app.answer.llm import (
    GroqLLMClient,
    LLMResponseError,
    LLMTransportError,
    parse_model_content,
)
from app.answer.prompt import (
    SYSTEM_PROMPT,
    build_messages,
    build_source_payload,
    completion_token_budget,
)
from app.answer.retrieve import RetrievalResult
from app.corpus.schema import FactRow


def _fact() -> FactRow:
    return FactRow(
        scheme_id="hdfc-mid-cap",
        display_name="HDFC Mid Cap Fund Direct Growth",
        groww_url="https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
        source_url=(
            "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
        ),
        plan="direct",
        option="growth",
        category="An open ended equity scheme predominantly investing in mid cap stocks.",
        expense_ratio="0.73%",
        exit_load="1% if redeemed within 1 year.",
        min_sip_inr=100,
        min_lumpsum_inr=100,
        riskometer="Very High",
        benchmark="NIFTY Midcap 150 Index",
        lock_in="None",
        objective="The Scheme shall follow a predominantly mid-cap strategy.",
        nav="₹234.19",
        nav_as_of="14-Dec-2026",
        aum="₹109,847.79 Cr",
        aum_as_of=None,
        fund_managers="Chirag Setalvad",
        inception_date="01-Jan-2013",
        as_of=date(2026, 11, 30),
        fetched_on=date(2026, 12, 15),
    )


def _attribute_retrieval() -> RetrievalResult:
    fact = _fact()
    return RetrievalResult(
        target="expense_ratio",
        attribute="expense_ratio",
        scheme_id="hdfc-mid-cap",
        fact=fact,
        value="0.73%",
        source_url=fact.source_url,
        title="HDFC Mid Cap Direct",
        as_of=fact.as_of,
        passages=[],
    )


def test_parse_model_content_plain_json():
    assert parse_model_content('{"sentences":["One.","Two."]}') == ["One.", "Two."]


def test_parse_model_content_fenced_json():
    text = 'Here:\n```json\n{"sentences":["Only one."]}\n```'
    assert parse_model_content(text) == ["Only one."]


def test_parse_model_content_rejects_bad_json():
    with pytest.raises(LLMResponseError):
        parse_model_content("not json at all")


def test_statements_source_instructs_named_portals_without_urls():
    from app.corpus.schema import ChunkRecord

    chunk = ChunkRecord(
        chunk_id="capital-gains-statement:how-to-download-it",
        scheme_id=None,
        doc_id="capital-gains-statement",
        section="how-to-download-it",
        source_url=(
            "https://www.mutualfundssahihai.com/en/"
            "how-get-capital-gain-statement-mutual-funds"
        ),
        title="AMFI statements",
        text="Download via AMC portals, CAMS, or KFintech.",
        as_of=date(2026, 11, 30),
        embedding=[],
    )
    retrieval = RetrievalResult(
        target="capital-gains-statement",
        doc_id="capital-gains-statement",
        source_url=chunk.source_url,
        title=chunk.title,
        as_of=chunk.as_of,
        passages=[chunk],
    )
    source = build_source_payload(retrieval)
    assert "CAMS" in source["answer_form"]
    assert "KFintech" in source["answer_form"]
    assert "without URLs" in source["answer_form"]
    assert "hostnames" in SYSTEM_PROMPT.lower()


def test_prompt_is_compact_and_clips_long_passages():
    long = "word " * 400
    retrieval = RetrievalResult(
        target="elss-lock-in",
        doc_id="elss-lock-in",
        source_url="https://investor.sebi.gov.in/elss.html",
        title="ELSS",
        as_of=date(2026, 11, 30),
        passages=[],
    )
    # Inject long text via a minimal ChunkRecord-like object by setting passages
    # through a subclassed result is awkward; build_source uses passage_texts.
    # Use build_source_payload with a RetrievalResult that has fake passages:
    from app.corpus.schema import ChunkRecord

    chunk = ChunkRecord(
        chunk_id="elss-lock-in:a",
        scheme_id=None,
        doc_id="elss-lock-in",
        section="a",
        source_url=retrieval.source_url,
        title="ELSS",
        text=long,
        as_of=date(2026, 11, 30),
        embedding=[],
    )
    retrieval = RetrievalResult(
        target="elss-lock-in",
        doc_id="elss-lock-in",
        source_url=retrieval.source_url,
        title="ELSS",
        as_of=date(2026, 11, 30),
        passages=[chunk],
    )
    source = build_source_payload(retrieval)
    # Soft-clip at ingest chunk ceiling (not the old 500-char prompt budget).
    from app.corpus.chunk import CHUNK_MAX_CHARS

    assert len(source["passage"]) <= CHUNK_MAX_CHARS
    messages = build_messages("What is ELSS lock-in?", retrieval)
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert len(messages[0]["content"]) < 700
    # Compact JSON separators (no spaces after :/,).
    assert ": " not in messages[1]["content"]


def test_completion_token_budget_prefers_small_for_attributes():
    assert completion_token_budget("expense_ratio", configured_max=512) == 160
    assert completion_token_budget("holdings", configured_max=512) == 512
    assert completion_token_budget("elss-lock-in", configured_max=512) == 400
    assert completion_token_budget("expense_ratio", configured_max=80) == 80


def test_groq_client_success_and_uses_json_object(monkeypatch):
    from app.answer.llm import TokenUsage

    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode())
        calls.append(payload)
        assert payload["temperature"] == 0
        assert payload["response_format"] == {"type": "json_object"}
        assert payload["max_tokens"] == 160
        assert payload["reasoning_effort"] == "low"
        body = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "sentences": [
                                    "HDFC Mid Cap Fund Direct Growth: "
                                    "the total expense ratio is 0.73%."
                                ]
                            }
                        )
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 231,
                "completion_tokens": 77,
                "total_tokens": 308,
            },
        }
        return httpx.Response(200, json=body)

    transport = httpx.MockTransport(handler)
    client = GroqLLMClient(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        model="openai/gpt-oss-120b",
        max_tokens=300,
    )
    client._client = httpx.Client(
        base_url=client.base_url,
        transport=transport,
        headers={"Authorization": "Bearer test-key"},
    )
    sentences = client.generate_sentences(
        "What is the expense ratio of HDFC Mid Cap?",
        _attribute_retrieval(),
    )
    assert sentences == [
        "HDFC Mid Cap Fund Direct Growth: the total expense ratio is 0.73%."
    ]
    assert len(calls) == 1
    assert client.last_token_usage == TokenUsage(
        prompt_tokens=231, completion_tokens=77, total_tokens=308
    )
    client.close()


def test_token_usage_from_response_usage():
    from app.answer.llm import TokenUsage

    assert TokenUsage.from_response_usage(None) is None
    assert TokenUsage.from_response_usage({}) is None
    usage = TokenUsage.from_response_usage(
        {"prompt_tokens": 10, "completion_tokens": 5}
    )
    assert usage == TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    summed = usage.adding(
        TokenUsage(prompt_tokens=2, completion_tokens=1, total_tokens=3)
    )
    assert summed.total_tokens == 18


def test_groq_client_retries_429_then_succeeds():
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(429, text="rate limited")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": '{"sentences":["OK."]}'}}
                ]
            },
        )

    client = GroqLLMClient(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        model="openai/gpt-oss-120b",
    )
    client._client = httpx.Client(
        base_url=client.base_url,
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer test-key"},
    )
    assert client.generate_sentences("q", _attribute_retrieval()) == ["OK."]
    assert attempts["n"] == 2
    client.close()


def test_groq_client_repairs_invalid_json_once():
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "NOT JSON"}}]},
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": '{"sentences":["Repaired."]}'}}
                ]
            },
        )

    client = GroqLLMClient(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        model="openai/gpt-oss-120b",
    )
    client._client = httpx.Client(
        base_url=client.base_url,
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer test-key"},
    )
    assert client.generate_sentences("q", _attribute_retrieval()) == ["Repaired."]
    assert attempts["n"] == 2
    client.close()


def test_groq_client_raises_after_persistent_5xx():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    client = GroqLLMClient(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        model="openai/gpt-oss-120b",
    )
    client._client = httpx.Client(
        base_url=client.base_url,
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer test-key"},
    )
    with pytest.raises(LLMTransportError):
        client.generate_sentences("q", _attribute_retrieval())
    client.close()
