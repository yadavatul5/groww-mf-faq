"""Assemble fact rows and text chunks into an offline Parquet cache."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from app.config import Settings
from app.corpus.chunk import (
    ChunkDraft,
    chunk_article_html,
    scheme_chunks_from_sections,
)
from app.corpus.extract import (
    ExtractionError,
    PlanRejected,
    extract_fact_row,
    html_to_text,
    kept_sections,
    parse_as_of,
)
from app.corpus.fetch import fetch_all, write_manifest
from app.corpus.schema import CorpusMeta, FactRow
from app.corpus.sources import SourceCatalog, SourcesError, load_sources

REQUIRED_FACT_FIELDS = (
    "expense_ratio",
    "exit_load",
    "min_sip_inr",
    "riskometer",
    "benchmark",
    "lock_in",
)


class IngestError(RuntimeError):
    """Raised when ingest cannot build a complete corpus."""


def resolve_html_path(base: Path, item_id: str, *, kind: str) -> Path | None:
    """Locate HTML for a scheme or document under a fixtures or raw directory."""
    candidates: list[Path]
    if kind == "scheme":
        candidates = [
            base / f"{item_id}.html",
            base / f"{item_id}-direct.html",
            base / "schemes" / f"{item_id}.html",
            base / "schemes" / f"{item_id}-direct.html",
        ]
    else:
        candidates = [
            base / f"{item_id}.html",
            base / "documents" / f"{item_id}.html",
        ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_html_map(
    catalog: SourceCatalog,
    html_dir: Path,
) -> dict[str, str]:
    """Read scheme and document HTML bodies keyed by id."""
    bodies: dict[str, str] = {}
    missing: list[str] = []

    for scheme in catalog.schemes:
        path = resolve_html_path(html_dir, scheme.id, kind="scheme")
        if path is None:
            missing.append(scheme.id)
            continue
        bodies[scheme.id] = path.read_text(encoding="utf-8", errors="replace")

    for document in catalog.documents:
        path = resolve_html_path(html_dir, document.id, kind="document")
        if path is None:
            missing.append(document.id)
            continue
        bodies[document.id] = path.read_text(encoding="utf-8", errors="replace")

    if missing:
        raise IngestError(f"missing HTML for: {', '.join(missing)}")
    return bodies


def build_corpus(
    catalog: SourceCatalog,
    html_by_id: dict[str, str],
    *,
    fetched_on: date | None = None,
) -> tuple[list[FactRow], list[ChunkDraft]]:
    """Extract facts and chunks from in-memory HTML. Raises before any write."""
    fetched = fetched_on or date.today()
    facts: list[FactRow] = []
    chunks: list[ChunkDraft] = []

    for scheme in catalog.schemes:
        html = html_by_id[scheme.id]
        try:
            fact = extract_fact_row(html, scheme, fetched_on=fetched)
        except (ExtractionError, PlanRejected) as exc:
            raise IngestError(f"{scheme.id}: {exc}") from exc

        for field_name in REQUIRED_FACT_FIELDS:
            value = getattr(fact, field_name)
            if value in (None, ""):
                raise IngestError(f"{scheme.id}: missing required field {field_name}")

        sections = kept_sections(html)
        section_names = {section.name for section in sections}
        for required in (
            "expense_ratio",
            "exit_load",
            "min_sip",
            "riskometer",
            "benchmark",
            "lock_in",
        ):
            if required not in section_names:
                raise IngestError(
                    f"{scheme.id}: kept sections missing {required}"
                )

        facts.append(fact)
        chunks.extend(
            scheme_chunks_from_sections(sections, scheme, as_of=fact.as_of)
        )

    for document in catalog.documents:
        html = html_by_id[document.id]
        text = html_to_text(html)
        as_of = parse_as_of(text, fetched)
        chunks.extend(
            chunk_article_html(html, document, as_of=as_of)
        )

    return facts, chunks


def facts_to_frame(facts: list[FactRow]) -> pl.DataFrame:
    rows = [fact.model_dump() for fact in facts]
    return pl.DataFrame(rows)


def chunks_to_frame(chunks: list[ChunkDraft]) -> pl.DataFrame:
    rows = [asdict(chunk) for chunk in chunks]
    return pl.DataFrame(rows)


def write_corpus(
    facts: list[FactRow],
    chunks: list[ChunkDraft],
    *,
    facts_path: Path,
    chunks_path: Path,
    meta_path: Path,
    embedding_model: str | None = None,
) -> CorpusMeta:
    """Write facts, chunks, and meta via temp files + rename. All-or-nothing best effort."""
    if not facts:
        raise IngestError("refusing to write an empty facts table")

    meta = CorpusMeta(
        built_at=datetime.now(UTC),
        embedding_model=embedding_model,
        fact_count=len(facts),
        chunk_count=len(chunks),
    )

    facts_frame = facts_to_frame(facts)
    chunks_frame = chunks_to_frame(chunks)
    meta_text = meta.model_dump_json(indent=2) + "\n"

    # Build all payloads first, then publish with renames so a mid-write
    # failure cannot leave a half-updated pair of Parquet files + meta.
    facts_path.parent.mkdir(parents=True, exist_ok=True)
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    facts_tmp = facts_path.with_name(facts_path.name + ".tmp")
    chunks_tmp = chunks_path.with_name(chunks_path.name + ".tmp")
    meta_tmp = meta_path.with_name(meta_path.name + ".tmp")

    try:
        facts_frame.write_parquet(facts_tmp)
        chunks_frame.write_parquet(chunks_tmp)
        meta_tmp.write_text(meta_text, encoding="utf-8")
        facts_tmp.replace(facts_path)
        chunks_tmp.replace(chunks_path)
        meta_tmp.replace(meta_path)
    except Exception:
        for tmp in (facts_tmp, chunks_tmp, meta_tmp):
            if tmp.exists():
                tmp.unlink()
        raise

    return meta


def run_ingest(
    catalog: SourceCatalog,
    *,
    html_dir: Path,
    facts_path: Path,
    chunks_path: Path,
    meta_path: Path,
    fetched_on: date | None = None,
) -> CorpusMeta:
    html_by_id = load_html_map(catalog, html_dir)
    facts, chunks = build_corpus(catalog, html_by_id, fetched_on=fetched_on)
    return write_corpus(
        facts,
        chunks,
        facts_path=facts_path,
        chunks_path=chunks_path,
        meta_path=meta_path,
        embedding_model=None,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build facts.parquet, chunks.parquet, and corpus.meta.json"
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=None,
        help="Path to sources.yaml (default: Settings.sources_path)",
    )
    parser.add_argument(
        "--fixtures",
        type=Path,
        default=None,
        help="Read saved HTML from this directory instead of the network",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Raw HTML directory (default mode when --fixtures is omitted)",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Re-fetch allowlisted pages into --raw-dir before ingest",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Allow Playwright fallback when fetching (Phase 2A path)",
    )
    parser.add_argument(
        "--facts-path",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--chunks-path",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--meta-path",
        type=Path,
        default=None,
    )
    args = parser.parse_args(argv)

    settings = Settings()
    sources_path = args.sources or settings.sources_path
    facts_path = args.facts_path or settings.facts_path
    chunks_path = args.chunks_path or settings.chunks_path
    meta_path = args.meta_path or settings.corpus_meta_path

    try:
        catalog = load_sources(sources_path)
    except SourcesError as exc:
        print(f"sources rejected: {exc}", file=sys.stderr)
        return 2

    html_dir = args.fixtures if args.fixtures is not None else args.raw_dir

    if args.fixtures is None and args.fetch:
        results = fetch_all(
            catalog,
            args.raw_dir,
            render_fallback=True,
        )
        write_manifest(args.raw_dir, results)
        if not all(item.ok for item in results):
            print("fetch failed; refusing to ingest", file=sys.stderr)
            return 1

    if args.fixtures is None and args.render and not args.fetch:
        # --render without --fixtures/--fetch still documents the reserved flag;
        # static labels missing from raw HTML require a fetch+render pass.
        print(
            "note: --render applies to the fetch path; "
            "use --fetch --render to refresh data/raw/",
            file=sys.stderr,
        )

    try:
        meta = run_ingest(
            catalog,
            html_dir=html_dir,
            facts_path=facts_path,
            chunks_path=chunks_path,
            meta_path=meta_path,
        )
    except IngestError as exc:
        print(f"ingest failed: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "facts": meta.fact_count,
                "chunks": meta.chunk_count,
                "embedding_model": meta.embedding_model,
                "built_at": meta.built_at.isoformat(),
                "facts_path": str(facts_path),
                "chunks_path": str(chunks_path),
                "meta_path": str(meta_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
