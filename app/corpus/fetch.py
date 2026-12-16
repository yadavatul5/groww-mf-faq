"""Phase 2A: fetch allowlisted HTML into data/raw/ (no parsing)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from app.config import Settings
from app.corpus.sources import SourceCatalog, SourcesError, load_sources

DEFAULT_TIMEOUT_SECONDS = 20.0
# Bodies smaller than this often mean a JS shell rather than usable HTML.
MIN_USEFUL_BYTES = 2_000
# Realistic browser UA — HDFC/Akamai returns 403 for generic bot strings.
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)
DEFAULT_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "en-IN,en;q=0.9",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
    "Upgrade-Insecure-Requests": "1",
}


@dataclass(frozen=True)
class FetchTarget:
    id: str
    url: str
    kind: str  # "scheme" | "document"


@dataclass
class FetchResult:
    id: str
    url: str
    kind: str
    status_code: int | None
    byte_size: int
    path: str | None
    method: str  # "httpx" | "playwright" | "none"
    ok: bool
    error: str | None = None


def fetchable_targets(catalog: SourceCatalog) -> list[FetchTarget]:
    """Scheme Groww pages and general SEBI/AMFI documents — never fixed links."""
    targets = [
        FetchTarget(id=scheme.id, url=scheme.source_url, kind="scheme")
        for scheme in catalog.schemes
    ]
    targets.extend(
        FetchTarget(id=doc.id, url=doc.url, kind="document") for doc in catalog.documents
    )
    return targets


def _looks_thin(html: str) -> bool:
    body = html.strip()
    if len(body.encode("utf-8")) < MIN_USEFUL_BYTES:
        return True
    lower = body.lower()
    # Common SPA shells: almost no text content markers we need later.
    if "<html" not in lower:
        return True
    return False


def _write_html(dest: Path, html: str) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = html.encode("utf-8")
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return len(data)


def fetch_with_httpx(
    client: httpx.Client,
    target: FetchTarget,
    dest: Path,
) -> FetchResult:
    try:
        response = client.get(target.url, follow_redirects=True)
    except httpx.HTTPError as exc:
        return FetchResult(
            id=target.id,
            url=target.url,
            kind=target.kind,
            status_code=None,
            byte_size=0,
            path=None,
            method="httpx",
            ok=False,
            error=f"httpx error: {exc.__class__.__name__}",
        )

    text = response.text or ""
    if response.status_code >= 400:
        return FetchResult(
            id=target.id,
            url=target.url,
            kind=target.kind,
            status_code=response.status_code,
            byte_size=len(text.encode("utf-8")),
            path=None,
            method="httpx",
            ok=False,
            error=f"HTTP {response.status_code}",
        )

    if not text.strip():
        return FetchResult(
            id=target.id,
            url=target.url,
            kind=target.kind,
            status_code=response.status_code,
            byte_size=0,
            path=None,
            method="httpx",
            ok=False,
            error="empty body",
        )

    if _looks_thin(text):
        return FetchResult(
            id=target.id,
            url=target.url,
            kind=target.kind,
            status_code=response.status_code,
            byte_size=len(text.encode("utf-8")),
            path=None,
            method="httpx",
            ok=False,
            error="thin or shell-like HTML (Playwright fallback eligible)",
        )

    size = _write_html(dest, text)
    return FetchResult(
        id=target.id,
        url=target.url,
        kind=target.kind,
        status_code=response.status_code,
        byte_size=size,
        path=str(dest),
        method="httpx",
        ok=True,
    )


def _launch_playwright_browser(playwright):  # type: ignore[no-untyped-def]
    """Prefer installed Chrome — bundled Chromium is often blocked by Akamai."""
    launch_args = ["--disable-blink-features=AutomationControlled"]
    try:
        return playwright.chromium.launch(
            headless=True,
            channel="chrome",
            args=launch_args,
        )
    except Exception:
        return playwright.chromium.launch(headless=True, args=launch_args)


def fetch_with_playwright(target: FetchTarget, dest: Path, timeout_seconds: float) -> FetchResult:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return FetchResult(
            id=target.id,
            url=target.url,
            kind=target.kind,
            status_code=None,
            byte_size=0,
            path=None,
            method="none",
            ok=False,
            error="Playwright not installed (pip install '.[render]')",
        )

    try:
        with sync_playwright() as playwright:
            browser = _launch_playwright_browser(playwright)
            try:
                context = browser.new_context(
                    user_agent=USER_AGENT,
                    locale="en-IN",
                    viewport={"width": 1280, "height": 800},
                    extra_http_headers={
                        "Accept-Language": "en-IN,en;q=0.9",
                        "Upgrade-Insecure-Requests": "1",
                    },
                )
                context.add_init_script(
                    "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
                )
                page = context.new_page()
                response = page.goto(
                    target.url,
                    wait_until="domcontentloaded",
                    timeout=int(timeout_seconds * 1000),
                )
                # Allow client-rendered content to settle without hanging forever.
                page.wait_for_timeout(2_000)
                status = response.status if response is not None else None
                html = page.content()
            finally:
                browser.close()
    except Exception as exc:  # noqa: BLE001 — surface any render failure in the report
        return FetchResult(
            id=target.id,
            url=target.url,
            kind=target.kind,
            status_code=None,
            byte_size=0,
            path=None,
            method="playwright",
            ok=False,
            error=f"playwright error: {exc.__class__.__name__}: {exc}",
        )

    if status is not None and status >= 400:
        return FetchResult(
            id=target.id,
            url=target.url,
            kind=target.kind,
            status_code=status,
            byte_size=len(html.encode("utf-8")),
            path=None,
            method="playwright",
            ok=False,
            error=f"HTTP {status}",
        )

    if not html.strip() or _looks_thin(html):
        return FetchResult(
            id=target.id,
            url=target.url,
            kind=target.kind,
            status_code=status,
            byte_size=len(html.encode("utf-8")),
            path=None,
            method="playwright",
            ok=False,
            error="empty or thin HTML after render",
        )

    size = _write_html(dest, html)
    return FetchResult(
        id=target.id,
        url=target.url,
        kind=target.kind,
        status_code=status,
        byte_size=size,
        path=str(dest),
        method="playwright",
        ok=True,
    )


def fetch_all(
    catalog: SourceCatalog,
    raw_dir: Path,
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    render_fallback: bool = True,
    client: httpx.Client | None = None,
) -> list[FetchResult]:
    """Fetch every Phase 2A target into raw_dir/{id}.html."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    targets = fetchable_targets(catalog)
    results: list[FetchResult] = []

    owns_client = client is None
    if client is None:
        client = httpx.Client(
            timeout=timeout_seconds,
            headers=DEFAULT_HEADERS,
            follow_redirects=True,
        )

    try:
        for target in targets:
            dest = raw_dir / f"{target.id}.html"
            result = fetch_with_httpx(client, target, dest)
            thin = False
            if result.ok and dest.exists():
                thin = _looks_thin(dest.read_text(encoding="utf-8"))
            if (not result.ok or thin) and render_fallback:
                result = fetch_with_playwright(target, dest, timeout_seconds)
            results.append(result)
    finally:
        if owns_client:
            client.close()

    return results


def write_manifest(raw_dir: Path, results: list[FetchResult]) -> Path:
    path = raw_dir / "fetch_manifest.json"
    payload = {
        "fetched_at": datetime.now(UTC).isoformat(),
        "results": [asdict(item) for item in results],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def format_report(results: list[FetchResult]) -> str:
    lines = [
        f"{'ID':<24} {'STATUS':<8} {'BYTES':>10} {'METHOD':<11} PATH / ERROR",
        "-" * 100,
    ]
    for item in results:
        status = "-" if item.status_code is None else str(item.status_code)
        if item.ok:
            detail = item.path or ""
        else:
            detail = item.error or "failed"
        lines.append(
            f"{item.id:<24} {status:<8} {item.byte_size:>10} {item.method:<11} {detail}"
        )
    failed = [item for item in results if not item.ok]
    lines.append("-" * 100)
    lines.append(f"ok={sum(1 for item in results if item.ok)}  failed={len(failed)}")
    if failed:
        lines.append("FAILED:")
        for item in failed:
            lines.append(f"  - {item.id}: {item.url} → {item.error}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2A: fetch allowlisted HTML into data/raw/")
    parser.add_argument(
        "--sources",
        type=Path,
        default=None,
        help="Path to sources.yaml (default: Settings.sources_path)",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory for raw HTML (default: data/raw)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="Per-request timeout in seconds",
    )
    parser.add_argument(
        "--no-render-fallback",
        action="store_true",
        help="Disable Playwright fallback",
    )
    args = parser.parse_args(argv)

    settings = Settings()
    sources_path = args.sources or settings.sources_path

    try:
        catalog = load_sources(sources_path)
    except SourcesError as exc:
        print(f"sources rejected: {exc}", file=sys.stderr)
        return 2

    results = fetch_all(
        catalog,
        args.raw_dir,
        timeout_seconds=args.timeout,
        render_fallback=not args.no_render_fallback,
    )
    manifest = write_manifest(args.raw_dir, results)
    print(format_report(results))
    print(f"\nmanifest: {manifest}")
    return 0 if all(item.ok for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
