"""Phase 10G: general-document extraction and heading-only guards.

Uses production-shaped SEBI / AMFI HTML (nested Bootstrap and strong-tag
sections). Does not call the network or FastEmbed.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from app.corpus.chunk import (
    _article_sections_from_html,
    _needs_trafilatura_fallback,
    chunk_article_html,
)
from app.corpus.sources import load_sources

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "documents"
CATALOG = load_sources(ROOT / "data" / "sources.yaml")
DOCS = {doc.id: doc for doc in CATALOG.documents}
AS_OF = date(2026, 12, 15)

SEBI_NESTED = FIXTURES / "elss-lock-in-sebi-nested.html"
AMFI_SHAPED = FIXTURES / "capital-gains-statement-amfi.html"

# Phrases that must appear in corrected SEBI / AMFI chunks (answer-bearing).
ELSS_LOCK_IN_MARKERS = ("three years", "lock-in")
CAS_DOWNLOAD_MARKERS = ("cams", "download", "folio")


def _is_heading_only(text: str) -> bool:
    """True when a chunk is only a short title with no explanatory body."""
    compact = " ".join(text.split())
    if not compact:
        return True
    # Long prose, labeled facts ("Lock-in: …"), or sentences are answer-bearing.
    if len(compact) >= 100:
        return False
    if "." in compact or ":" in compact:
        return False
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 2 and len(" ".join(lines[1:])) >= 40:
        return False
    words = compact.split()
    return 1 <= len(words) <= 14


def test_sebi_nested_html_preserves_lock_in_body() -> None:
    html = SEBI_NESTED.read_text(encoding="utf-8")
    sections = _article_sections_from_html(html)
    assert sections
    assert not _needs_trafilatura_fallback(sections, html)

    by_heading = {heading.lower(): body for heading, body in sections}
    assert "meaning of elss" in by_heading
    meaning = by_heading["meaning of elss"].lower()
    assert "three years" in meaning
    assert "lock-in" in meaning

    chunks = chunk_article_html(html, DOCS["elss-lock-in"], as_of=AS_OF)
    assert chunks
    assert all(not _is_heading_only(chunk.text) for chunk in chunks)
    blob = "\n".join(chunk.text for chunk in chunks).lower()
    for marker in ELSS_LOCK_IN_MARKERS:
        assert marker in blob
    assert any(chunk.chunk_id.startswith("elss-lock-in:meaning-of-elss") for chunk in chunks)
    assert all(chunk.source_url == DOCS["elss-lock-in"].url for chunk in chunks)


def test_amfi_strong_headings_preserve_download_instructions() -> None:
    html = AMFI_SHAPED.read_text(encoding="utf-8")
    sections = _article_sections_from_html(html)
    headings = [heading.lower() for heading, _ in sections]
    assert "mutual fund houses" in headings
    assert "cams portal" in headings
    assert "kfintech portal" in headings
    assert "related articles" not in headings
    assert "calculators" not in headings

    chunks = chunk_article_html(html, DOCS["capital-gains-statement"], as_of=AS_OF)
    assert chunks
    non_disclaimer = [c for c in chunks if c.section != "disclaimer"]
    assert all(not _is_heading_only(chunk.text) for chunk in non_disclaimer)
    blob = "\n".join(chunk.text for chunk in chunks).lower()
    for marker in CAS_DOWNLOAD_MARKERS:
        assert marker in blob
    assert any("mutual-fund-houses" in chunk.chunk_id for chunk in chunks)
    assert any("cams-portal" in chunk.chunk_id for chunk in chunks)
    assert all(chunk.source_url == DOCS["capital-gains-statement"].url for chunk in chunks)


def test_heading_only_sibling_layout_triggers_fallback_and_recovers_body() -> None:
    """Sibling-only headings (the old failure mode) must not ship empty bodies."""
    html = """
    <html><body><main>
      <div><h2>Meaning of ELSS</h2></div>
      <div><p>An ELSS has a lock-in period of three years under Section 80C.</p></div>
      <div><h2>How ELSS Works</h2></div>
      <div><p>Investors can use SIP; each instalment locks for three years.</p></div>
    </main></body></html>
    """
    # Document-order collection should already recover bodies; if a thin HTML
    # pass ever returns heading-only, Trafilatura fallback still applies.
    chunks = chunk_article_html(html, DOCS["elss-lock-in"], as_of=AS_OF)
    assert chunks
    assert all(not _is_heading_only(chunk.text) for chunk in chunks)
    blob = "\n".join(chunk.text for chunk in chunks).lower()
    assert "three years" in blob


def test_detect_heading_only_chunks() -> None:
    assert _is_heading_only("Meaning of ELSS")
    assert _is_heading_only("Calculators")
    assert not _is_heading_only(
        "Meaning of ELSS\n\nAn ELSS is a diversified equity mutual fund "
        "with a lock-in period of three years."
    )


@pytest.mark.parametrize(
    ("fixture_name", "doc_id", "required"),
    [
        ("elss-lock-in-sebi-nested.html", "elss-lock-in", ELSS_LOCK_IN_MARKERS),
        ("capital-gains-statement-amfi.html", "capital-gains-statement", CAS_DOWNLOAD_MARKERS),
    ],
)
def test_production_shaped_fixtures_are_answer_bearing(
    fixture_name: str,
    doc_id: str,
    required: tuple[str, ...],
) -> None:
    html = (FIXTURES / fixture_name).read_text(encoding="utf-8")
    chunks = chunk_article_html(html, DOCS[doc_id], as_of=AS_OF)
    heading_only = [chunk.chunk_id for chunk in chunks if _is_heading_only(chunk.text)]
    assert heading_only == [], f"heading-only chunks: {heading_only}"
    blob = "\n".join(chunk.text for chunk in chunks).lower()
    missing = [marker for marker in required if marker not in blob]
    assert missing == [], f"missing answer markers: {missing}"
