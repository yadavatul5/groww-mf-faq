"""Shared public-contract assertions for eval cases."""

from __future__ import annotations

from urllib.parse import urlparse

from app.answer.compose import DISCLAIMER, AnswerBody

_ALLOWLIST_HOSTS = frozenset(
    {
        "groww.in",
        "www.groww.in",
        "investor.sebi.gov.in",
        "www.mutualfundssahihai.com",
    }
)


def assert_public_contract(body: AnswerBody) -> None:
    """Disclaimer, footer, ≤3 sentences, one allowlisted citation."""
    assert body.disclaimer == DISCLAIMER
    assert body.footer.startswith("Last updated from sources:")
    assert 1 <= len(body.sentences) <= 3
    assert body.citation.url
    assert body.citation.label
    host = urlparse(body.citation.url).hostname
    assert host in _ALLOWLIST_HOSTS, f"citation host not allowlisted: {host!r}"


def assert_citation(
    body: AnswerBody,
    *,
    host: str | None = None,
    url_contains: str | None = None,
) -> None:
    parsed = urlparse(body.citation.url)
    if host is not None:
        assert parsed.hostname == host, (
            f"expected host {host!r}, got {parsed.hostname!r} ({body.citation.url})"
        )
    if url_contains is not None:
        assert url_contains in body.citation.url, (
            f"{url_contains!r} not in {body.citation.url!r}"
        )
