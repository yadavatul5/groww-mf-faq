"""Phase 2G: query embedding and Chroma semantic / exact retrieval."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from app.corpus.chroma_store import (
    cosine_similarity_from_distance,
    get_chunk_by_id,
    get_chunk_by_scheme_section,
    open_client,
    publish_chunks,
    search,
    search_question,
)
from app.corpus.embed import FakeEmbedder
from app.corpus.schema import ChunkRecord

DIM = 8


def _vec(*values: float) -> list[float]:
    raw = list(values) + [0.0] * (DIM - len(values))
    norm = sum(v * v for v in raw) ** 0.5 or 1.0
    return [v / norm for v in raw]


def _chunks() -> list[ChunkRecord]:
    embedder = FakeEmbedder(model_id="fake", dimension=DIM)
    texts = {
        "elss-lock-in:lock-in-period": "ELSS funds have a lock-in period of 3 years.",
        "elss-lock-in:what-is-elss": "Equity Linked Savings Scheme is an equity mutual fund.",
        "capital-gains-statement:how-to-download-it": (
            "Download the capital gains statement from the registrar website."
        ),
        "capital-gains-statement:what-to-check": (
            "Check folio number and gain figures on the statement."
        ),
        "hdfc-mid-cap:expense_ratio": "Total expense ratio is 0.73 percent.",
        "hdfc-mid-cap:objective": "The scheme invests predominantly in mid-cap stocks.",
    }
    records: list[ChunkRecord] = []
    for chunk_id, text in texts.items():
        owner, section = chunk_id.split(":", 1)
        if owner.startswith("hdfc-"):
            scheme_id, doc_id = owner, None
            source_url = (
                "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
            )
            title = "HDFC Mid Cap Direct"
        else:
            scheme_id, doc_id = None, owner
            source_url = (
                "https://investor.sebi.gov.in/elss.html"
                if doc_id == "elss-lock-in"
                else "https://www.mutualfundssahihai.com/en/how-get-capital-gain-statement-mutual-funds"
            )
            title = doc_id
        records.append(
            ChunkRecord(
                chunk_id=chunk_id,
                scheme_id=scheme_id,
                doc_id=doc_id,
                section=section,
                source_url=source_url,
                title=title,
                text=text,
                as_of=date(2026, 11, 30),
                embedding=embedder.embed_documents([text])[0],
            )
        )
    return records


@pytest.fixture()
def collection(tmp_path: Path):
    publish_chunks(
        _chunks(),
        path=tmp_path / "chroma_db",
        collection_name="mf_faq_chunks",
    )
    client = open_client(tmp_path / "chroma_db")
    return client.get_collection("mf_faq_chunks")


def test_cosine_similarity_from_distance():
    assert cosine_similarity_from_distance(0.0) == pytest.approx(1.0)
    assert cosine_similarity_from_distance(0.25) == pytest.approx(0.75)


def test_search_elss_returns_only_elss_chunks(collection):
    embedder = FakeEmbedder(model_id="fake", dimension=DIM)
    hits = search_question(
        collection,
        embedder,
        "What is the ELSS lock-in period of three years?",
        "elss-lock-in",
        top_k=4,
        min_score=0.1,
    )
    assert hits
    assert all(chunk.doc_id == "elss-lock-in" for chunk in hits)
    assert all(chunk.scheme_id is None for chunk in hits)
    assert all(not chunk.chunk_id.startswith("hdfc-") for chunk in hits)
    assert all(not chunk.chunk_id.startswith("capital-gains") for chunk in hits)


def test_search_statements_returns_only_statement_chunks(collection):
    embedder = FakeEmbedder(model_id="fake", dimension=DIM)
    hits = search_question(
        collection,
        embedder,
        "How do I download a capital gains statement?",
        "capital-gains-statement",
        top_k=4,
        min_score=0.1,
    )
    assert hits
    assert all(chunk.doc_id == "capital-gains-statement" for chunk in hits)
    assert all(chunk.scheme_id is None for chunk in hits)
    assert all("elss-lock-in" not in chunk.chunk_id for chunk in hits)
    assert all("hdfc-" not in chunk.chunk_id for chunk in hits)


def test_search_high_min_score_returns_empty(collection):
    # Orthogonal-ish query vector relative to fake document space.
    hits = search(
        collection,
        "elss-lock-in",
        _vec(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        top_k=4,
        min_score=0.99,
    )
    assert hits == []


def test_search_respects_top_k(collection):
    embedder = FakeEmbedder(model_id="fake", dimension=DIM)
    hits = search_question(
        collection,
        embedder,
        "ELSS lock-in period of 3 years",
        "elss-lock-in",
        top_k=1,
        min_score=0.01,
    )
    assert len(hits) == 1
    assert hits[0].doc_id == "elss-lock-in"


def test_exact_get_by_chunk_id(collection):
    chunk = get_chunk_by_id(collection, "hdfc-mid-cap:expense_ratio")
    assert chunk is not None
    assert chunk.scheme_id == "hdfc-mid-cap"
    assert chunk.section == "expense_ratio"
    assert "0.73" in chunk.text
    assert get_chunk_by_id(collection, "missing:chunk") is None


def test_exact_get_by_scheme_section(collection):
    chunk = get_chunk_by_scheme_section(collection, "hdfc-mid-cap", "objective")
    assert chunk is not None
    assert chunk.chunk_id == "hdfc-mid-cap:objective"
    assert chunk.doc_id is None
    assert "mid-cap" in chunk.text.lower()
    assert get_chunk_by_scheme_section(collection, "hdfc-mid-cap", "missing") is None


def test_search_requires_doc_id(collection):
    with pytest.raises(Exception, match="doc_id"):
        search(collection, "", _vec(1.0), top_k=1, min_score=0.45)
