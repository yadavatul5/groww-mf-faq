"""Load and validate the committed source allowlist."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ValidationError

from app.corpus.schema import DocumentRecord, FixedLink, SchemeRecord

# Scheme facts cite Groww; ELSS / statements cite SEBI / AMFI.
ALLOWED_HOSTS = frozenset(
    {
        "groww.in",
        "www.groww.in",
        "investor.sebi.gov.in",
        "www.mutualfundssahihai.com",
    }
)

GROWW_HOST_MARKER = "groww.in"


class SourcesError(ValueError):
    """Raised when sources.yaml fails policy or structural checks."""


class SourceCatalog(BaseModel):
    schemes: list[SchemeRecord]
    documents: list[DocumentRecord]
    fixed_links: list[FixedLink]

    def citation_urls(self) -> set[str]:
        """Every URL that may later be fetched or returned as a citation."""
        urls = {scheme.source_url for scheme in self.schemes}
        urls.update(doc.url for doc in self.documents)
        urls.update(link.url for link in self.fixed_links)
        return urls

    def scheme_by_id(self, scheme_id: str) -> SchemeRecord | None:
        for scheme in self.schemes:
            if scheme.id == scheme_id:
                return scheme
        return None


def _host(url: str) -> str:
    return urlparse(url).hostname or ""


def _is_groww_host(host: str) -> bool:
    return host == GROWW_HOST_MARKER or host.endswith("." + GROWW_HOST_MARKER)


def host_allowed(host: str) -> bool:
    """True when ``host`` is an allowlisted citation / fetch host."""
    if not host:
        return False
    if host in ALLOWED_HOSTS:
        return True
    return _is_groww_host(host)


def _require_allowlisted(url: str, field_name: str) -> None:
    host = _host(url)
    if not host_allowed(host):
        raise SourcesError(
            f"{field_name} host {host!r} is outside the allowlist "
            f"(got {url!r})"
        )


def load_sources(path: Path | str) -> SourceCatalog:
    """Parse sources.yaml and enforce the Groww + SEBI/AMFI host policy."""
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SourcesError(f"cannot read sources file: {path}") from exc

    if not isinstance(raw, dict):
        raise SourcesError("sources.yaml must be a mapping")

    try:
        catalog = SourceCatalog.model_validate(
            {
                "schemes": raw.get("schemes") or [],
                "documents": raw.get("documents") or [],
                "fixed_links": raw.get("fixed_links") or [],
            }
        )
    except ValidationError as exc:
        raise SourcesError(str(exc)) from exc

    for scheme in catalog.schemes:
        if not scheme.groww_url:
            raise SourcesError(f"scheme {scheme.id!r} is missing groww_url")
        if not scheme.source_url:
            raise SourcesError(f"scheme {scheme.id!r} is missing source_url")
        groww_host = _host(scheme.groww_url)
        if not _is_groww_host(groww_host):
            raise SourcesError(
                f"scheme {scheme.id!r} groww_url must use groww.in "
                f"(got {scheme.groww_url!r})"
            )
        source_host = _host(scheme.source_url)
        if not _is_groww_host(source_host):
            raise SourcesError(
                f"scheme {scheme.id!r} source_url must use groww.in "
                f"(got {scheme.source_url!r})"
            )
        if scheme.source_url.rstrip("/") != scheme.groww_url.rstrip("/"):
            raise SourcesError(
                f"scheme {scheme.id!r} source_url must match groww_url "
                f"(got {scheme.source_url!r} vs {scheme.groww_url!r})"
            )

    for doc in catalog.documents:
        host = _host(doc.url)
        if _is_groww_host(host):
            raise SourcesError(
                f"document {doc.id!r} url must not use groww.in "
                f"(general docs stay on SEBI/AMFI; got {doc.url!r})"
            )
        _require_allowlisted(doc.url, f"document {doc.id!r} url")

    for link in catalog.fixed_links:
        _require_allowlisted(link.url, f"fixed link {link.id!r} url")

    return catalog
