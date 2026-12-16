from pathlib import Path

import httpx

from app.corpus.fetch import (
    FetchTarget,
    fetch_all,
    fetchable_targets,
    format_report,
)
from app.corpus.sources import load_sources

ROOT = Path(__file__).resolve().parents[1]
CATALOG = load_sources(ROOT / "data" / "sources.yaml")

RICH_HTML = (
    "<!DOCTYPE html><html><head><title>Scheme</title></head>"
    "<body>" + ("<p>Expense ratio and exit load content. </p>" * 80) + "</body></html>"
)


def test_fetchable_targets_include_groww_schemes_not_fixed_links():
    targets = fetchable_targets(CATALOG)
    assert len(targets) == 7
    assert {t.kind for t in targets} == {"scheme", "document"}
    assert {t.id for t in targets if t.kind == "scheme"} == {
        "hdfc-mid-cap",
        "hdfc-small-cap",
        "hdfc-large-cap",
        "hdfc-silver-etf-fof",
        "hdfc-multi-cap",
    }
    assert {t.id for t in targets if t.kind == "document"} == {
        "elss-lock-in",
        "capital-gains-statement",
    }
    for target in targets:
        if target.kind == "scheme":
            assert "groww.in" in target.url.lower()
        else:
            assert "groww.in" not in target.url.lower()
    fixed_ids = {link.id for link in CATALOG.fixed_links}
    assert fixed_ids.isdisjoint({t.id for t in targets})


def test_fetch_all_writes_on_200(tmp_path):
    urls = {t.url: t for t in fetchable_targets(CATALOG)}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url in {httpx.URL(u) for u in urls}
        return httpx.Response(200, text=RICH_HTML)

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    results = fetch_all(
        CATALOG,
        tmp_path,
        render_fallback=False,
        client=client,
    )
    assert len(results) == 7
    assert all(r.ok for r in results)
    for result in results:
        path = Path(result.path)
        assert path.exists()
        assert path.stat().st_size == result.byte_size
        assert result.method == "httpx"
        assert result.status_code == 200


def test_fetch_all_reports_http_failure(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unavailable")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = fetch_all(
        CATALOG,
        tmp_path,
        render_fallback=False,
        client=client,
    )
    assert all(not r.ok for r in results)
    assert all(r.status_code == 503 for r in results)
    assert list(tmp_path.glob("*.html")) == []
    report = format_report(results)
    assert "FAILED:" in report
    assert "hdfc-mid-cap" in report


def test_fetch_all_fetches_groww_scheme_url(tmp_path, monkeypatch):
    groww = FetchTarget(
        id="hdfc-mid-cap",
        url="https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
        kind="scheme",
    )
    monkeypatch.setattr(
        "app.corpus.fetch.fetchable_targets",
        lambda _catalog: [groww],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert "groww.in" in str(request.url)
        return httpx.Response(200, text=RICH_HTML)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = fetch_all(CATALOG, tmp_path, render_fallback=False, client=client)
    assert len(results) == 1
    assert results[0].ok is True
    assert results[0].method == "httpx"
    assert (tmp_path / "hdfc-mid-cap.html").is_file()
