"""Phase 6: answer service orchestration with FakeLLMClient (no network)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from app.answer.llm import FakeLLMClient, LLMTransportError
from app.answer.service import AskOutcome, ModelUnavailableError, answer_question
from app.config import Settings
from app.corpus.chroma_store import open_client, publish_chunks
from app.corpus.embed import FakeEmbedder
from app.corpus.schema import ChunkRecord, FactRow, FixedLink
from app.corpus.sources import SourceCatalog, load_sources

ROOT = Path(__file__).resolve().parents[1]
CATALOG = load_sources(ROOT / "data" / "sources.yaml")

DIM = 8
AS_OF = date(2026, 11, 30)
MID_URL = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
ELSS_URL = "https://investor.sebi.gov.in/elss.html"
STATEMENT_URL = (
    "https://www.mutualfundssahihai.com/en/how-get-capital-gain-statement-mutual-funds"
)


def _fact(scheme_id: str = "hdfc-mid-cap") -> FactRow:
    return FactRow(
        scheme_id=scheme_id,
        display_name="HDFC Mid Cap Fund Direct Growth",
        groww_url="https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
        source_url=MID_URL,
        plan="direct",
        option="growth",
        category="An open ended equity scheme predominantly investing in mid cap stocks.",
        expense_ratio="0.73%",
        exit_load="1% if units are redeemed within 1 year from allotment.",
        min_sip_inr=100,
        min_lumpsum_inr=100,
        riskometer="Very High",
        benchmark="NIFTY Midcap 150 Index (Total Returns Index)",
        lock_in="None",
        objective="The Scheme shall follow a predominantly mid-cap strategy.",
        nav="₹234.19",
        nav_as_of="14-Dec-2026",
        aum="₹109,847.79 Cr",
        aum_as_of=None,
        fund_managers="Chirag Setalvad",
        inception_date="01-Jan-2013",
        as_of=AS_OF,
        fetched_on=date(2026, 12, 15),
    )


def _chunk(
    chunk_id: str,
    text: str,
    *,
    source_url: str,
    title: str,
    embedder: FakeEmbedder,
) -> ChunkRecord:
    owner, section = chunk_id.split(":", 1)
    if owner.startswith("hdfc-"):
        scheme_id, doc_id = owner, None
    else:
        scheme_id, doc_id = None, owner
    return ChunkRecord(
        chunk_id=chunk_id,
        scheme_id=scheme_id,
        doc_id=doc_id,
        section=section,
        source_url=source_url,
        title=title,
        text=text,
        as_of=AS_OF,
        embedding=embedder.embed_documents([text])[0],
    )


@dataclass
class ServiceStore:
    """Minimal AnswerStore for Phase 6 tests."""

    facts_by_scheme: dict
    collection: object
    embedder: FakeEmbedder
    catalog: SourceCatalog
    built_at: datetime
    retrieval_top_k: int = 4
    retrieval_min_score: float = 0.45
    _links: dict[str, FixedLink] | None = None

    def __post_init__(self) -> None:
        self._links = {link.id: link for link in self.catalog.fixed_links}

    def fixed_link(self, link_id: str) -> FixedLink:
        assert self._links is not None
        return self._links[link_id]


@pytest.fixture()
def service_store(tmp_path: Path) -> ServiceStore:
    embedder = FakeEmbedder(model_id="fake", dimension=DIM)
    chunks = [
        _chunk(
            "hdfc-mid-cap:expense_ratio",
            "0.73%",
            source_url=MID_URL,
            title="HDFC Mid Cap Direct",
            embedder=embedder,
        ),
        _chunk(
            "hdfc-mid-cap:lock_in",
            "None",
            source_url=MID_URL,
            title="HDFC Mid Cap Direct",
            embedder=embedder,
        ),
        _chunk(
            "hdfc-mid-cap:objective",
            "The Scheme invests predominantly in mid-cap stocks.",
            source_url=MID_URL,
            title="HDFC Mid Cap Direct",
            embedder=embedder,
        ),
        _chunk(
            "elss-lock-in:lock-in-period",
            "ELSS funds have a lock-in period of 3 years from allotment.",
            source_url=ELSS_URL,
            title="SEBI ELSS",
            embedder=embedder,
        ),
        _chunk(
            "capital-gains-statement:how-to-download-it",
            (
                "Download the capital gains statement from the AMC portal "
                "or through the CAMS and KFintech registrar portals using "
                "the steps published on this page."
            ),
            source_url=STATEMENT_URL,
            title="AMFI statements",
            embedder=embedder,
        ),
    ]
    publish_chunks(
        chunks,
        path=tmp_path / "chroma_db",
        collection_name="mf_faq_chunks",
    )
    client = open_client(tmp_path / "chroma_db")
    return ServiceStore(
        facts_by_scheme={"hdfc-mid-cap": _fact()},
        collection=client.get_collection("mf_faq_chunks"),
        embedder=embedder,
        catalog=CATALOG,
        built_at=datetime(2026, 12, 15, 14, 7, 22, tzinfo=UTC),
    )


@pytest.fixture(autouse=True)
def _isolate_settings_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Avoid picking up a developer .env for LLM_* during service tests."""
    for name in (
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "LLM_TIMEOUT_SECONDS",
        "LLM_MAX_TOKENS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "llm_base_url": "https://api.groq.com/openai/v1",
        "llm_api_key": "test-key",
        "llm_model": "openai/gpt-oss-120b",
        "llm_max_tokens": 300,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def test_pii_never_calls_llm(service_store: ServiceStore):
    llm = FakeLLMClient(sentences=["should not run"])
    outcome = answer_question(
        "My PAN is ABCDE1234F what is the TER?",
        service_store,
        _settings(),
        llm=llm,
    )
    assert outcome.body.intent == "pii"
    assert outcome.body.type == "refusal"
    assert llm.calls == []
    assert outcome.sentence_source is None


def test_advisory_fixed_no_llm(service_store: ServiceStore):
    llm = FakeLLMClient(sentences=["nope"])
    outcome = answer_question(
        "Should I invest in HDFC Mid Cap?",
        service_store,
        _settings(),
        llm=llm,
    )
    assert outcome.body.intent == "advisory"
    assert llm.calls == []


def test_performance_fixed_no_llm(service_store: ServiceStore):
    llm = FakeLLMClient()
    outcome = answer_question(
        "What is the 3 year return of HDFC Mid Cap?",
        service_store,
        _settings(),
        llm=llm,
    )
    assert outcome.body.intent == "performance"
    assert outcome.body.type == "answer"
    assert "%" not in outcome.body.text
    assert llm.calls == []


def test_attribute_skips_llm_when_key_configured(service_store: ServiceStore):
    """Phase 10C: Path A uses the fact-row template even with a configured LLM."""
    llm = FakeLLMClient(
        sentences=[
            "HDFC Mid Cap Fund Direct Growth: the total expense ratio is 0.73%."
        ]
    )
    outcome = answer_question(
        "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
        service_store,
        _settings(),
        llm=llm,
    )
    assert outcome.body.type == "answer"
    assert outcome.body.intent == "factual"
    assert outcome.sentence_source == "template"
    assert outcome.body.citation.url == MID_URL
    assert "0.73%" in outcome.body.text
    assert "HDFC Mid Cap Fund Direct Growth" in outcome.body.text
    assert outcome.body.disclaimer
    assert outcome.body.footer.startswith("Last updated from sources:")
    assert llm.calls == []
    assert outcome.token_usage is None


def test_attribute_ignores_bad_model_payload_without_calling(
    service_store: ServiceStore,
):
    """Configured LLM is never consulted for template-supported attributes."""
    llm = FakeLLMClient(
        sentences=["HDFC Mid Cap Fund Direct Growth expense ratio is 9.99%."]
    )
    outcome = answer_question(
        "What is the expense ratio of HDFC Mid Cap?",
        service_store,
        _settings(),
        llm=llm,
    )
    assert outcome.sentence_source == "template"
    assert "0.73%" in outcome.body.text
    assert "9.99%" not in outcome.body.text
    assert outcome.body.citation.url == MID_URL
    assert llm.calls == []


def test_min_lumpsum_uses_template_not_model(service_store: ServiceStore):
    llm = FakeLLMClient(sentences=["Yes ₹100"])
    outcome = answer_question(
        "is one time investement allowed in mid cap?",
        service_store,
        _settings(),
        llm=llm,
    )
    assert outcome.sentence_source == "template"
    assert outcome.body.text == "Yes. The minimum amount is ₹100."
    assert llm.calls == []


def test_category_uses_template_not_model(service_store: ServiceStore):
    llm = FakeLLMClient(sentences=["should not run"])
    outcome = answer_question(
        "What is the scheme category of HDFC Mid Cap?",
        service_store,
        _settings(),
        llm=llm,
    )
    assert outcome.sentence_source == "template"
    assert outcome.body.type == "answer"
    assert "scheme category" in outcome.body.text
    assert "mid cap" in outcome.body.text.lower()
    assert outcome.body.citation.url == MID_URL
    assert llm.calls == []


def test_attribute_template_when_llm_missing(service_store: ServiceStore):
    settings = Settings(
        llm_base_url=None,
        llm_api_key=None,
        llm_model=None,
    )
    outcome = answer_question(
        "What is the expense ratio of HDFC Mid Cap?",
        service_store,
        settings,
        llm=None,
    )
    assert outcome.sentence_source == "template"
    assert "0.73%" in outcome.body.text


def test_scheme_lock_in_not_elss(service_store: ServiceStore):
    llm = FakeLLMClient(
        sentences=["HDFC Mid Cap Fund Direct Growth: the lock-in is None."]
    )
    outcome = answer_question(
        "What is the lock-in of HDFC Mid Cap?",
        service_store,
        _settings(),
        llm=llm,
    )
    assert outcome.body.intent == "factual"
    assert outcome.sentence_source == "template"
    assert "None" in outcome.body.text
    assert outcome.body.citation.url == MID_URL
    assert "elss" not in outcome.body.citation.url.lower()
    assert llm.calls == []


def test_elss_general_uses_model(service_store: ServiceStore):
    from app.answer.llm import TokenUsage

    llm = FakeLLMClient(
        sentences=["ELSS funds have a lock-in period of 3 years from allotment."],
        usage_per_call=TokenUsage(
            prompt_tokens=100, completion_tokens=20, total_tokens=120
        ),
    )
    outcome = answer_question(
        "What is the ELSS lock-in period?",
        service_store,
        _settings(),
        llm=llm,
    )
    assert outcome.body.intent == "factual"
    assert outcome.sentence_source == "model"
    assert outcome.body.citation.url == ELSS_URL
    assert "3" in outcome.body.text
    assert len(llm.calls) == 1
    assert outcome.token_usage is not None
    assert outcome.token_usage.total_tokens == 120


def test_objective_still_calls_llm(service_store: ServiceStore):
    llm = FakeLLMClient(
        sentences=["The Scheme invests predominantly in mid-cap stocks."]
    )
    outcome = answer_question(
        "What is the investment objective of HDFC Mid Cap?",
        service_store,
        _settings(),
        llm=llm,
    )
    assert outcome.sentence_source == "model"
    assert len(llm.calls) == 1
    assert llm.calls[0]["target"] == "objective"
    assert "mid-cap" in outcome.body.text.lower()


def test_elss_guard_failure_returns_unsupported(service_store: ServiceStore):
    llm = FakeLLMClient(sentences=["ELSS lock-in is 99 years somehow."])
    outcome = answer_question(
        "What is the ELSS lock-in?",
        service_store,
        _settings(),
        llm=llm,
    )
    assert outcome.body.intent == "unsupported"
    assert outcome.body.type == "refusal"
    assert outcome.sentence_source is None
    assert len(llm.calls) == 1


def test_general_without_llm_raises_502_path(service_store: ServiceStore):
    settings = Settings(llm_base_url=None, llm_api_key=None, llm_model=None)
    with pytest.raises(ModelUnavailableError):
        answer_question(
            "What is the ELSS lock-in?",
            service_store,
            settings,
            llm=None,
        )


def test_objective_model_failure_raises_when_no_template(
    service_store: ServiceStore,
):
    llm = FakeLLMClient(error=LLMTransportError("down"))
    with pytest.raises(ModelUnavailableError):
        answer_question(
            "What is the investment objective of HDFC Mid Cap?",
            service_store,
            _settings(),
            llm=llm,
        )


def test_comparative_and_ambiguous(service_store: ServiceStore):
    llm = FakeLLMClient(sentences=["x"])
    comparative = answer_question(
        "Which fund is better Mid Cap or Small Cap?",
        service_store,
        _settings(),
        llm=llm,
    )
    assert comparative.body.intent == "comparative"
    ambiguous = answer_question(
        "What is the expense ratio?",
        service_store,
        _settings(),
        llm=llm,
    )
    assert ambiguous.body.intent == "ambiguous"
    assert llm.calls == []


def test_outcome_omits_sentence_source_from_public_body(service_store: ServiceStore):
    llm = FakeLLMClient(
        sentences=[
            "HDFC Mid Cap Fund Direct Growth: the total expense ratio is 0.73%."
        ]
    )
    outcome = answer_question(
        "What is the expense ratio of HDFC Mid Cap?",
        service_store,
        _settings(),
        llm=llm,
    )
    assert isinstance(outcome, AskOutcome)
    public = outcome.body.to_dict()
    assert "sentence_source" not in public
    assert "token_usage" not in public
    assert outcome.sentence_source == "template"
    assert llm.calls == []
