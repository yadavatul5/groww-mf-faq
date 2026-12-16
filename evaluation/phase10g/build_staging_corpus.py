"""Phase 10G: rebuild general-document chunks into a staging Chroma collection.

Preserves production ``data/chunks.parquet``, ``data/facts.parquet``, and the
``mf_faq_chunks`` collection. Scheme chunk texts and embeddings are copied
unchanged; only SEBI/AMFI document chunks are re-extracted and re-embedded.

    python evaluation/phase10g/build_staging_corpus.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.corpus.chroma_store import open_client, publish_chunks  # noqa: E402
from app.corpus.chunk import chunk_article_html  # noqa: E402
from app.corpus.embed import FastEmbedEmbedder  # noqa: E402
from app.corpus.extract import html_to_text, parse_as_of  # noqa: E402
from app.corpus.ingest import resolve_html_path  # noqa: E402
from app.corpus.schema import ChunkRecord  # noqa: E402
from app.corpus.sources import load_sources  # noqa: E402

PHASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PHASE_DIR / "results"
STAGING_COLLECTION = "mf_faq_chunks_staging_10g"
DOC_IDS = ("elss-lock-in", "capital-gains-statement")


def _as_date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value)
    if text.lower() in {"", "none", "null", "nan"}:
        return None
    return text


def _is_heading_only(text: str) -> bool:
    compact = " ".join(text.split())
    if not compact:
        return True
    if len(compact) >= 100:
        return False
    if "." in compact or ":" in compact:
        return False
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 2 and len(" ".join(lines[1:])) >= 40:
        return False
    words = compact.split()
    return 1 <= len(words) <= 14


def _load_production_chunks(path: Path) -> pl.DataFrame:
    frame = pl.read_parquet(path)
    required = {
        "chunk_id",
        "scheme_id",
        "doc_id",
        "section",
        "source_url",
        "title",
        "text",
        "as_of",
        "embedding",
    }
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(f"chunks.parquet missing columns: {sorted(missing)}")
    return frame


def _rebuild_document_chunks(
    *,
    raw_dir: Path,
    catalog: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    docs = {doc.id: doc for doc in catalog.documents}
    rebuilt: list[dict[str, Any]] = []
    comparison: dict[str, Any] = {}

    for doc_id in DOC_IDS:
        document = docs[doc_id]
        html_path = resolve_html_path(raw_dir, doc_id, kind="document")
        if html_path is None:
            raise SystemExit(f"missing raw HTML for {doc_id} under {raw_dir}")
        html = html_path.read_text(encoding="utf-8", errors="replace")
        plain = html_to_text(html)
        # Prefer Trafilatura-visible article text for the side-by-side report.
        import trafilatura

        article_text = (
            trafilatura.extract(
                html,
                include_comments=False,
                include_tables=True,
                favor_recall=True,
            )
            or plain
        )
        as_of = parse_as_of(article_text or plain, date.today())
        drafts = chunk_article_html(html, document, as_of=as_of)
        rows = [
            {
                "chunk_id": draft.chunk_id,
                "scheme_id": None,
                "doc_id": draft.doc_id,
                "section": draft.section,
                "source_url": draft.source_url,
                "title": draft.title,
                "text": draft.text,
                "as_of": draft.as_of,
                "embedding": [],
            }
            for draft in drafts
        ]
        rebuilt.extend(rows)
        comparison[doc_id] = {
            "source_url": document.url,
            "title": document.title,
            "raw_html_path": str(html_path),
            "raw_html_bytes": html_path.stat().st_size,
            "as_of": as_of.isoformat(),
            "original_document_text": article_text,
            "original_document_chars": len(article_text),
            "extracted_sections": [
                {
                    "heading": draft.section,
                    "heading_text": draft.text.split("\n\n", 1)[0],
                    "chars": len(draft.text),
                    "preview": draft.text[:240],
                }
                for draft in drafts
            ],
            "chunks": [
                {
                    "chunk_id": row["chunk_id"],
                    "section": row["section"],
                    "chars": len(row["text"]),
                    "source_url": row["source_url"],
                    "title": row["title"],
                    "as_of": row["as_of"].isoformat()
                    if isinstance(row["as_of"], date)
                    else str(row["as_of"]),
                    "heading_only": _is_heading_only(row["text"]),
                    "text": row["text"],
                }
                for row in rows
            ],
        }
    return rebuilt, comparison


def _map_chunk_ids(
    before_docs: pl.DataFrame,
    after_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    before = [
        {
            "chunk_id": row["chunk_id"],
            "doc_id": row["doc_id"],
            "section": row["section"],
            "chars": len(row["text"] or ""),
            "text": row["text"],
            "heading_only": _is_heading_only(row["text"] or ""),
        }
        for row in before_docs.iter_rows(named=True)
    ]
    after = [
        {
            "chunk_id": row["chunk_id"],
            "doc_id": row["doc_id"],
            "section": row["section"],
            "chars": len(row["text"] or ""),
            "text": row["text"],
            "heading_only": _is_heading_only(row["text"] or ""),
        }
        for row in after_rows
    ]
    # Map old → new by shared section slug prefix when possible.
    mapping: list[dict[str, Any]] = []
    after_by_section: dict[str, list[str]] = {}
    for row in after:
        after_by_section.setdefault(str(row["section"]), []).append(row["chunk_id"])
    for old in before:
        section = str(old["section"])
        candidates = after_by_section.get(section, [])
        mapping.append(
            {
                "old_chunk_id": old["chunk_id"],
                "old_chars": old["chars"],
                "old_heading_only": old["heading_only"],
                "old_text": old["text"],
                "new_chunk_ids": candidates,
                "section": section,
                "doc_id": old["doc_id"],
            }
        )
    return {
        "before_count": len(before),
        "after_count": len(after),
        "removed_chunk_ids": [
            row["chunk_id"]
            for row in before
            if row["section"] not in after_by_section
        ],
        "added_chunk_ids": [
            row["chunk_id"]
            for row in after
            if row["section"]
            not in {str(old["section"]) for old in before}
        ],
        "section_mapping": mapping,
        "before": before,
        "after": after,
    }


def _to_records(frame: pl.DataFrame) -> list[ChunkRecord]:
    records: list[ChunkRecord] = []
    for row in frame.iter_rows(named=True):
        embedding = row["embedding"] or []
        records.append(
            ChunkRecord(
                chunk_id=str(row["chunk_id"]),
                scheme_id=_optional_str(row["scheme_id"]),
                doc_id=_optional_str(row["doc_id"]),
                section=str(row["section"]),
                source_url=str(row["source_url"]),
                title=str(row["title"]),
                text=str(row["text"]),
                as_of=_as_date(row["as_of"]),
                embedding=[float(x) for x in embedding],
            )
        )
    return records


def main() -> int:
    settings = Settings()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    production = _load_production_chunks(settings.chunks_path)
    scheme_chunks = production.filter(pl.col("scheme_id").is_not_null())
    before_docs = production.filter(pl.col("doc_id").is_in(list(DOC_IDS)))

    catalog = load_sources(settings.sources_path)
    rebuilt_rows, comparison = _rebuild_document_chunks(
        raw_dir=ROOT / "data" / "raw",
        catalog=catalog,
    )
    mapping = _map_chunk_ids(before_docs, rebuilt_rows)

    print(
        f"Re-embedding {len(rebuilt_rows)} general-document chunks "
        f"with {settings.embedding_model}…"
    )
    embedder = FastEmbedEmbedder(settings.embedding_model)
    vectors = embedder.embed_documents([row["text"] for row in rebuilt_rows])
    if len(vectors) != len(rebuilt_rows):
        raise SystemExit("embedder returned unexpected vector count")
    for row, vector in zip(rebuilt_rows, vectors, strict=True):
        row["embedding"] = vector

    doc_frame = pl.DataFrame(rebuilt_rows)
    staging_frame = pl.concat([scheme_chunks, doc_frame], how="diagonal_relaxed")
    staging_chunks_path = RESULTS_DIR / "staging_chunks.parquet"
    staging_frame.write_parquet(staging_chunks_path)

    records = _to_records(staging_frame)
    published = publish_chunks(
        records,
        path=settings.chroma_path,
        collection_name=STAGING_COLLECTION,
    )

    # Verify production collection still exists and was not replaced.
    client = open_client(settings.chroma_path)
    names = {item.name for item in client.list_collections()}
    if settings.chroma_collection not in names:
        raise SystemExit(
            f"production collection {settings.chroma_collection!r} missing after staging publish"
        )
    prod_count = client.get_collection(settings.chroma_collection).count()
    staging_count = client.get_collection(STAGING_COLLECTION).count()

    payload = {
        "phase": "10G",
        "staging_collection": STAGING_COLLECTION,
        "production_collection": settings.chroma_collection,
        "production_chunk_count": prod_count,
        "staging_chunk_count": staging_count,
        "scheme_chunks_preserved": scheme_chunks.height,
        "general_doc_chunks_before": before_docs.height,
        "general_doc_chunks_after": len(rebuilt_rows),
        "embedding_model": settings.embedding_model,
        "embedding_dim": len(vectors[0]) if vectors else None,
        "staging_chunks_path": str(staging_chunks_path),
        "chroma_path": str(settings.chroma_path),
        "published_collection": published.collection,
        "chunk_id_mapping": mapping,
        "document_comparison": comparison,
        "production_chunks_sha256": hashlib.sha256(
            settings.chunks_path.read_bytes()
        ).hexdigest(),
    }
    out = RESULTS_DIR / "staging_corpus.json"
    out.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in (
        "staging_collection",
        "production_collection",
        "production_chunk_count",
        "staging_chunk_count",
        "scheme_chunks_preserved",
        "general_doc_chunks_before",
        "general_doc_chunks_after",
        "embedding_model",
        "staging_chunks_path",
    )}, indent=2))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
