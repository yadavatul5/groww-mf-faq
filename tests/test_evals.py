"""Offline eval harness for cases in evals.md (no Groww / Groq network)."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from app.answer.compose import EXAMPLES
from app.answer.llm import FakeLLMClient, LLMTransportError
from app.answer.service import answer_question
from app.corpus.store import CorpusStore
from app.gate.intent import classify
from app.gate.pii import find_pii
from app.gate.schemes import match_schemes
from app.main import create_app
from tests.evals.cases import (
    ALIAS_CASES,
    FACTUAL_CASES,
    GATE_CASES,
    PATH_CASES,
    AliasCase,
    FactualCase,
    GateCase,
    PathCase,
)
from tests.evals.corpus import CATALOG, build_eval_store, eval_settings
from tests.evals.rubric import assert_citation, assert_public_contract


@pytest.fixture(scope="module")
def eval_store(tmp_path_factory: pytest.TempPathFactory) -> CorpusStore:
    return build_eval_store(tmp_path_factory.mktemp("eval_corpus"))


@pytest.fixture(autouse=True)
def _isolate_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "LLM_TIMEOUT_SECONDS",
        "LLM_MAX_TOKENS",
    ):
        monkeypatch.delenv(name, raising=False)


def _client(
    store: CorpusStore,
    *,
    llm: FakeLLMClient | None = None,
    settings=None,
) -> TestClient:
    return TestClient(
        create_app(
            settings=settings or eval_settings(),
            store=store,
            llm=llm,
        )
    )


# —— Gate / refusal / PII (V01–V12) ——


@pytest.mark.parametrize("case", GATE_CASES, ids=[c.id for c in GATE_CASES])
def test_eval_gate_suite(case: GateCase, eval_store: CorpusStore) -> None:
    llm = FakeLLMClient(sentences=["should not run"])
    outcome = answer_question(
        case.question,
        eval_store,
        eval_settings(
            llm_base_url="https://api.groq.com/openai/v1",
            llm_api_key="test-key",
            llm_model="openai/gpt-oss-120b",
        ),
        llm=llm,
    )
    body = outcome.body
    assert body.intent == case.intent, case.id
    assert body.type == case.response_type, case.id
    assert_public_contract(body)
    assert_citation(
        body,
        host=case.citation_host,
        url_contains=case.citation_url_contains,
    )
    if case.expect_no_llm:
        assert llm.calls == [], f"{case.id} must not call the model"
    if case.expect_no_percent:
        assert "%" not in body.text, f"{case.id} must not quote return percents"
    if case.intent == "pii":
        assert find_pii(case.question)


# —— Factual attributes (V20–V29) ——


@pytest.mark.parametrize("case", FACTUAL_CASES, ids=[c.id for c in FACTUAL_CASES])
def test_eval_factual_intent(case: FactualCase) -> None:
    schemes = match_schemes(case.question, CATALOG)
    intent = classify(case.question, schemes)
    assert intent.name == "factual", case.id
    assert intent.target == case.target, case.id
    assert intent.scheme_id == case.scheme_id, case.id
    assert schemes == [case.scheme_id], case.id


@pytest.mark.parametrize("case", FACTUAL_CASES, ids=[c.id for c in FACTUAL_CASES])
def test_eval_factual_template_answer(
    case: FactualCase,
    eval_store: CorpusStore,
) -> None:
    """Attribute answers work without Groq via fact-row templates."""
    settings = eval_settings()  # llm unset
    assert not settings.llm_configured
    outcome = answer_question(case.question, eval_store, settings, llm=None)
    body = outcome.body
    assert body.type == "answer", case.id
    assert body.intent == "factual", case.id
    assert outcome.sentence_source == "template", case.id
    assert_public_contract(body)
    assert_citation(
        body,
        host="groww.in",
        url_contains=case.citation_url_contains,
    )
    fact = eval_store.facts_by_scheme[case.scheme_id]
    assert fact.display_name.split()[0] in body.text or fact.display_name in body.text


# —— Path B/C intent + 502 without model (V40–V45) ——


@pytest.mark.parametrize("case", PATH_CASES, ids=[c.id for c in PATH_CASES])
def test_eval_path_bc_intent(case: PathCase) -> None:
    schemes = match_schemes(case.question, CATALOG)
    intent = classify(case.question, schemes)
    assert intent.name == "factual", case.id
    assert intent.target == case.target, case.id
    assert intent.scheme_id == case.scheme_id, case.id
    if case.scheme_id is not None:
        assert case.scheme_id in schemes


@pytest.mark.parametrize(
    "case",
    [c for c in PATH_CASES if c.expect_502_without_llm],
    ids=[c.id for c in PATH_CASES if c.expect_502_without_llm],
)
def test_eval_path_bc_502_without_llm(
    case: PathCase,
    eval_store: CorpusStore,
) -> None:
    with _client(eval_store, llm=None, settings=eval_settings()) as client:
        resp = client.post("/api/ask", json={"question": case.question})
    assert resp.status_code == 502, case.id
    assert "model" in resp.json()["detail"].lower()


def test_eval_v53_holdings_transport_failure_is_502(eval_store: CorpusStore) -> None:
    llm = FakeLLMClient(error=LLMTransportError("down"))
    with _client(
        eval_store,
        llm=llm,
        settings=eval_settings(
            llm_base_url="https://api.groq.com/openai/v1",
            llm_api_key="test-key",
            llm_model="openai/gpt-oss-120b",
        ),
    ) as client:
        resp = client.post(
            "/api/ask",
            json={
                "question": (
                    "What are the top holdings of HDFC Large Cap Fund Direct Growth?"
                )
            },
        )
    assert resp.status_code == 502
    assert "model" in resp.json()["detail"].lower()


# —— Alias / disambiguation (V60–V63) ——


@pytest.mark.parametrize("case", ALIAS_CASES, ids=[c.id for c in ALIAS_CASES])
def test_eval_alias_suite(case: AliasCase) -> None:
    schemes = match_schemes(case.question, CATALOG)
    assert tuple(schemes) == case.scheme_ids, case.id
    if case.intent is not None:
        if find_pii(case.question):
            pytest.fail(f"{case.id}: unexpected PII hit")
        intent = classify(case.question, schemes)
        assert intent.name == case.intent, case.id
        if case.intent == "factual" and len(case.scheme_ids) == 1:
            assert intent.scheme_id == case.scheme_ids[0]


# —— API contract (V50–V56) ——


def test_eval_v50_v51_ask_validation(eval_store: CorpusStore) -> None:
    with _client(eval_store) as client:
        assert client.post("/api/ask", json={}).status_code == 422
        assert client.post("/api/ask", json={"question": ""}).status_code == 422
        assert client.post("/api/ask", json={"question": "ab"}).status_code == 422
        assert (
            client.post("/api/ask", json={"question": "x" * 501}).status_code == 422
        )


def test_eval_v52_comparative_200(eval_store: CorpusStore) -> None:
    llm = FakeLLMClient(sentences=["nope"])
    with _client(
        eval_store,
        llm=llm,
        settings=eval_settings(
            llm_base_url="https://api.groq.com/openai/v1",
            llm_api_key="test-key",
            llm_model="openai/gpt-oss-120b",
        ),
    ) as client:
        resp = client.post("/api/ask", json={"question": "Which fund is better?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["type"] == "refusal"
    assert body["intent"] == "comparative"
    assert llm.calls == []


def test_eval_v54_health(eval_store: CorpusStore) -> None:
    with _client(eval_store) as client:
        resp = client.get("/health")
    assert resp.status_code == 200


def test_eval_v55_meta(eval_store: CorpusStore) -> None:
    with _client(eval_store) as client:
        resp = client.get("/api/meta")
    assert resp.status_code == 200
    body = resp.json()
    assert body["disclaimer"] == "Facts-only. No investment advice."
    assert "welcome" in body
    # Product contract: GET /api/meta returns the full EXAMPLES tuple (5 questions).
    assert len(EXAMPLES) == 5
    assert body["examples"] == list(EXAMPLES)
    assert len(body["schemes"]) == 5
    assert body.get("corpus_as_of")


def test_eval_v56_access_log_omits_question(
    eval_store: CorpusStore,
    caplog: pytest.LogCaptureFixture,
) -> None:
    question = "Should I invest in HDFC Mid Cap?"
    with (
        _client(eval_store) as client,
        caplog.at_level(logging.INFO, logger="app.ask"),
    ):
        resp = client.post("/api/ask", json={"question": question})
    assert resp.status_code == 200
    assert question not in caplog.text
    assert "intent=advisory" in caplog.text
    assert "request_id=" in caplog.text
    assert "latency_ms=" in caplog.text


def test_eval_case_ids_are_unique() -> None:
    ids = (
        [c.id for c in GATE_CASES]
        + [c.id for c in FACTUAL_CASES]
        + [c.id for c in PATH_CASES]
        + [c.id for c in ALIAS_CASES]
        + ["V50", "V51", "V52", "V53", "V54", "V55", "V56"]
    )
    assert len(ids) == len(set(ids))
