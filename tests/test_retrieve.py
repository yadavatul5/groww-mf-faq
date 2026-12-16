"""Phase 5: hybrid retrieval paths A/B/C against a temp Chroma collection."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from app.answer.guard import template_sentence
from app.answer.retrieve import (
    SimpleRetrievalStore,
    SourceConflict,
    UnsupportedRetrieval,
    retrieve_attribute,
    retrieve_general,
    retrieve_objective,
)
from app.corpus.chroma_store import open_client, publish_chunks
from app.corpus.embed import FakeEmbedder
from app.corpus.schema import ChunkRecord, FactRow

DIM = 8
AS_OF = date(2026, 11, 30)

MID_URL = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
SMALL_URL = "https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth"
ELSS_URL = "https://investor.sebi.gov.in/elss.html"
STATEMENT_URL = (
    "https://www.mutualfundssahihai.com/en/how-get-capital-gain-statement-mutual-funds"
)


def _fact(scheme_id: str, *, source_url: str, expense_ratio: str) -> FactRow:
    display = {
        "hdfc-mid-cap": "HDFC Mid Cap Fund Direct Growth",
        "hdfc-small-cap": "HDFC Small Cap Fund Direct Growth",
    }[scheme_id]
    return FactRow(
        scheme_id=scheme_id,
        display_name=display,
        groww_url=f"https://groww.in/mutual-funds/{scheme_id}-fund-direct-growth",
        source_url=source_url,
        plan="direct",
        option="growth",
        category="An open ended equity scheme.",
        expense_ratio=expense_ratio,
        exit_load="1% if redeemed within 1 year.",
        min_sip_inr=100,
        min_lumpsum_inr=100,
        riskometer="Very High",
        benchmark="NIFTY Midcap 150 Index",
        lock_in="None",
        objective="The Scheme invests predominantly in mid-cap stocks.",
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


def _corpus_chunks(embedder: FakeEmbedder) -> list[ChunkRecord]:
    return [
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
            "hdfc-small-cap:expense_ratio",
            "0.79%",
            source_url=SMALL_URL,
            title="HDFC Small Cap Direct",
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
            "elss-lock-in:what-is-elss",
            "Equity Linked Savings Scheme is an equity mutual fund with tax benefits.",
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
        _chunk(
            "capital-gains-statement:what-is-a-capital-gains-statement",
            "A capital gains statement summarises gains from mutual fund redemptions.",
            source_url=STATEMENT_URL,
            title="AMFI statements",
            embedder=embedder,
        ),
    ]


@pytest.fixture()
def store(tmp_path: Path) -> SimpleRetrievalStore:
    embedder = FakeEmbedder(model_id="fake", dimension=DIM)
    publish_chunks(
        _corpus_chunks(embedder),
        path=tmp_path / "chroma_db",
        collection_name="mf_faq_chunks",
    )
    client = open_client(tmp_path / "chroma_db")
    collection = client.get_collection("mf_faq_chunks")
    facts = {
        "hdfc-mid-cap": _fact(
            "hdfc-mid-cap", source_url=MID_URL, expense_ratio="0.73%"
        ),
        "hdfc-small-cap": _fact(
            "hdfc-small-cap", source_url=SMALL_URL, expense_ratio="0.79%"
        ),
    }
    return SimpleRetrievalStore(
        facts_by_scheme=facts,
        collection=collection,
        embedder=embedder,
        retrieval_top_k=4,
        retrieval_min_score=0.45,
    )


def test_retrieve_attribute_isolates_mid_cap_expense_ratio(store: SimpleRetrievalStore):
    result = retrieve_attribute(store, "hdfc-mid-cap", "expense_ratio")
    assert result.value == "0.73%"
    assert result.source_url == MID_URL
    assert result.scheme_id == "hdfc-mid-cap"
    assert [c.chunk_id for c in result.passages] == ["hdfc-mid-cap:expense_ratio"]
    assert all(c.doc_id is None for c in result.passages)
    assert "0.79%" not in " ".join(result.passage_texts)
    assert all("elss" not in c.chunk_id for c in result.passages)

    # Template path answers without a model and stays on the Mid Cap figure.
    text = template_sentence(result.fact, "expense_ratio")  # type: ignore[arg-type]
    assert "0.73%" in text
    assert "0.79%" not in text


def test_scheme_lock_in_uses_fact_row_not_elss(store: SimpleRetrievalStore):
    result = retrieve_attribute(store, "hdfc-mid-cap", "lock_in")
    assert result.value == "None"
    assert result.source_url == MID_URL
    assert result.passages[0].chunk_id == "hdfc-mid-cap:lock_in"
    assert all(c.doc_id is None for c in result.passages)


def test_retrieve_objective_exact_chunk(store: SimpleRetrievalStore):
    result = retrieve_objective(store, "hdfc-mid-cap")
    assert result.target == "objective"
    assert result.category is not None
    assert result.value == result.passages[0].text
    assert result.value != result.category
    assert "mid-cap stocks" in (result.value or "").lower()
    assert result.passages[0].chunk_id == "hdfc-mid-cap:objective"
    assert result.passages[0].scheme_id == "hdfc-mid-cap"
    assert result.source_url == MID_URL


def test_retrieve_general_elss_only(store: SimpleRetrievalStore):
    result = retrieve_general(
        store,
        "What is the ELSS lock-in period of three years?",
        "elss_lock_in",
    )
    assert result.doc_id == "elss-lock-in"
    assert result.source_url == ELSS_URL
    assert result.passages
    assert all(c.doc_id == "elss-lock-in" for c in result.passages)
    assert all(c.scheme_id is None for c in result.passages)
    assert result.passages[0].chunk_id.startswith("elss-lock-in:")


def test_retrieve_general_statements_only(store: SimpleRetrievalStore):
    result = retrieve_general(
        store,
        "How do I download a capital gains statement?",
        "statements",
    )
    assert result.doc_id == "capital-gains-statement"
    assert result.source_url == STATEMENT_URL
    assert all(c.doc_id == "capital-gains-statement" for c in result.passages)


def test_retrieve_general_low_score_unsupported(store: SimpleRetrievalStore):
    strict = SimpleRetrievalStore(
        facts_by_scheme=store.facts_by_scheme,
        collection=store.collection,
        embedder=store.embedder,
        retrieval_top_k=4,
        retrieval_min_score=0.999,
    )
    with pytest.raises(UnsupportedRetrieval):
        retrieve_general(strict, "zzzz unrelated noise query", "elss-lock-in")


def test_source_conflict_when_chunk_url_disagrees(tmp_path: Path):
    embedder = FakeEmbedder(model_id="fake", dimension=DIM)
    bad = _chunk(
        "hdfc-mid-cap:expense_ratio",
        "0.73%",
        source_url=SMALL_URL,  # wrong scheme URL
        title="HDFC Mid Cap Direct",
        embedder=embedder,
    )
    publish_chunks(
        [bad],
        path=tmp_path / "chroma_db",
        collection_name="mf_faq_chunks",
    )
    client = open_client(tmp_path / "chroma_db")
    store = SimpleRetrievalStore(
        facts_by_scheme={
            "hdfc-mid-cap": _fact(
                "hdfc-mid-cap", source_url=MID_URL, expense_ratio="0.73%"
            )
        },
        collection=client.get_collection("mf_faq_chunks"),
        embedder=embedder,
    )
    with pytest.raises(SourceConflict):
        retrieve_attribute(store, "hdfc-mid-cap", "expense_ratio")
