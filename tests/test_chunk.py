from datetime import date
from pathlib import Path

from app.corpus.chunk import (
    CHUNK_MAX_CHARS,
    CHUNK_MIN_CHARS,
    chunk_article,
    chunk_article_html,
    scheme_chunks_from_sections,
)
from app.corpus.extract import kept_sections
from app.corpus.sources import load_sources

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
CATALOG = load_sources(ROOT / "data" / "sources.yaml")
SCHEMES_BY_ID = {scheme.id: scheme for scheme in CATALOG.schemes}
DOCS_BY_ID = {doc.id: doc for doc in CATALOG.documents}
AS_OF = date(2026, 11, 30)


def test_scheme_pages_produce_one_chunk_per_kept_section():
    html = (FIXTURES / "schemes" / "hdfc-mid-cap-direct.html").read_text(encoding="utf-8")
    sections = kept_sections(html)
    scheme = SCHEMES_BY_ID["hdfc-mid-cap"]
    chunks = scheme_chunks_from_sections(sections, scheme, as_of=AS_OF)

    assert len(chunks) == len(sections) == 14
    assert [chunk.section for chunk in chunks] == [section.name for section in sections]
    assert all(chunk.scheme_id == "hdfc-mid-cap" for chunk in chunks)
    assert all(chunk.doc_id is None for chunk in chunks)
    assert all(chunk.source_url == scheme.source_url for chunk in chunks)
    assert all("groww.in" in chunk.source_url for chunk in chunks)
    assert all(chunk.embedding == [] for chunk in chunks)
    assert chunks[1].section == "exit_load"
    assert "1 year" in chunks[1].text.lower()
    assert any(chunk.section == "holdings" for chunk in chunks)


def test_chunk_article_html_is_heading_aware():
    doc = DOCS_BY_ID["elss-lock-in"]
    html = (FIXTURES / "documents" / "elss-lock-in.html").read_text(encoding="utf-8")
    chunks = chunk_article_html(html, doc, as_of=AS_OF)

    assert chunks
    assert all(chunk.doc_id == "elss-lock-in" for chunk in chunks)
    assert all(chunk.scheme_id is None for chunk in chunks)
    assert all(chunk.source_url == doc.url for chunk in chunks)
    assert any("three years" in chunk.text.lower() for chunk in chunks)
    # Heading stays with its first paragraph.
    assert any(chunk.text.lower().startswith("what is elss?") for chunk in chunks)


def test_chunk_article_splits_long_section_and_repeats_heading():
    paragraph = (
        "This sentence explains the capital gains statement process for mutual fund investors. "
        * 20
    )
    text = f"How to download it\n\n{paragraph}\n\n{paragraph}"
    chunks = chunk_article(
        text,
        "capital-gains-statement",
        source_url="https://www.mutualfundssahihai.com/en/how-get-capital-gain-statement-mutual-funds",
        title="AMFI — How to get a capital gains statement",
        as_of=AS_OF,
    )
    assert len(chunks) >= 2
    assert all(len(chunk.text) <= CHUNK_MAX_CHARS for chunk in chunks)
    assert all(chunk.text.lower().startswith("how to download it") for chunk in chunks)


def test_chunk_article_keeps_short_section_whole():
    text = (
        "Lock-in period\n\n"
        "Units allotted under an ELSS cannot be redeemed before three years. "
        "The lock-in applies to each SIP instalment separately."
    )
    chunks = chunk_article(
        text,
        "elss-lock-in",
        source_url="https://investor.sebi.gov.in/elss.html",
        title="SEBI — Equity Linked Savings Scheme (ELSS)",
        as_of=AS_OF,
    )
    assert len(chunks) == 1
    assert chunks[0].text.startswith("Lock-in period")
    assert len(chunks[0].text) < CHUNK_MIN_CHARS


def test_document_fixture_chunks_stay_within_band_when_content_allows():
    doc = DOCS_BY_ID["capital-gains-statement"]
    html = (FIXTURES / "documents" / "capital-gains-statement.html").read_text(
        encoding="utf-8"
    )
    chunks = chunk_article_html(html, doc, as_of=AS_OF)
    assert chunks
    for chunk in chunks:
        assert len(chunk.text) <= CHUNK_MAX_CHARS
        # Short fixture sections may be under 400; none should exceed the max.
        assert chunk.text.strip()


def test_simplified_fixtures_still_chunk_cleanly():
    """Flat h2+p fixtures remain valid after the nested-HTML fix."""
    elss = DOCS_BY_ID["elss-lock-in"]
    html = (FIXTURES / "documents" / "elss-lock-in.html").read_text(encoding="utf-8")
    chunks = chunk_article_html(html, elss, as_of=AS_OF)
    assert any("three years" in chunk.text.lower() for chunk in chunks)
    assert all(chunk.source_url == elss.url for chunk in chunks)
