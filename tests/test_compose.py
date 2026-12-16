"""Phase 4: fixed refusal and performance bodies (architecture §8)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from app.answer.compose import (
    DISCLAIMER,
    FIXED_TEXTS,
    SimpleFixedStore,
    fixed_response,
)
from app.answer.guard import body_contains_url_token, citation_url_allowed
from app.corpus.sources import load_sources

ROOT = Path(__file__).resolve().parents[1]
CATALOG = load_sources(ROOT / "data" / "sources.yaml")


def _store() -> SimpleFixedStore:
    return SimpleFixedStore(
        built_at=datetime(2026, 12, 15, 14, 7, 22, tzinfo=UTC),
        links={link.id: link for link in CATALOG.fixed_links},
        catalog=CATALOG,
    )


def test_each_fixed_intent_has_safe_body():
    store = _store()
    for intent in FIXED_TEXTS:
        scheme_id = "hdfc-mid-cap" if intent == "performance" else None
        body = fixed_response(intent, store, scheme_id=scheme_id)
        assert body.intent == intent
        assert body.disclaimer == DISCLAIMER
        assert body.footer.startswith("Last updated from sources:")
        assert "15 December 2026" in body.footer
        assert 1 <= len(body.sentences) <= 2
        assert body.text == FIXED_TEXTS[intent]
        assert "%" not in body.text
        assert not body_contains_url_token(body.text)
        assert citation_url_allowed(body.citation.url)
        assert body.citation.url in CATALOG.citation_urls()


def test_performance_cites_named_scheme_groww_page():
    body = fixed_response("performance", _store(), scheme_id="hdfc-mid-cap")
    assert body.type == "answer"
    assert body.citation.url == (
        "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
    )
    assert "Groww" in body.citation.label


def test_refusals_use_education_link():
    store = _store()
    for intent in (
        "pii",
        "advisory",
        "comparative",
        "out_of_scope",
        "ambiguous",
        "unsupported",
    ):
        body = fixed_response(intent, store)
        assert body.type == "refusal"
        assert "understanding_mf" in body.citation.url
