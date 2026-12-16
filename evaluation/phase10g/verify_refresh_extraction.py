"""Confirm scheduled refresh / ingest reuses the corrected document chunker.

Runs ``build_corpus`` against the saved production raw HTML (no network) and
asserts the general-document output is answer-bearing (no heading-only chunks).

    python evaluation/phase10g/verify_refresh_extraction.py
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.corpus.ingest import build_corpus, load_html_map  # noqa: E402
from app.corpus.sources import load_sources  # noqa: E402
from evaluation.phase10g.build_staging_corpus import (  # noqa: E402
    DOC_IDS,
    _is_heading_only,
)

EXPECTED_DOC_CHUNKS = 18


def main() -> int:
    settings = Settings()
    catalog = load_sources(settings.sources_path)
    raw_dir = ROOT / "data" / "raw"
    html_by_id = load_html_map(catalog, raw_dir)
    _facts, chunks = build_corpus(catalog, html_by_id, fetched_on=date.today())

    doc_chunks = [c for c in chunks if c.doc_id in DOC_IDS]
    if len(doc_chunks) != EXPECTED_DOC_CHUNKS:
        raise SystemExit(
            f"refresh path produced {len(doc_chunks)} general-doc chunks, "
            f"expected {EXPECTED_DOC_CHUNKS}"
        )
    heading_only = [c.chunk_id for c in doc_chunks if _is_heading_only(c.text)]
    if heading_only:
        raise SystemExit(f"refresh path recreated heading-only chunks: {heading_only}")

    scheme_chunks = [c for c in chunks if c.scheme_id]
    print(
        {
            "ok": True,
            "path": "build_corpus ← chunk_article_html (refresh/ingest)",
            "scheme_chunks": len(scheme_chunks),
            "general_doc_chunks": len(doc_chunks),
            "heading_only": 0,
            "sample_ids": [c.chunk_id for c in doc_chunks[:3]],
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
