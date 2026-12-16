import json
import shutil
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from app.corpus.ingest import IngestError, main, run_ingest
from app.corpus.sources import load_sources

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
CATALOG = load_sources(ROOT / "data" / "sources.yaml")


def _copy_fixture_tree(dest: Path) -> Path:
    shutil.copytree(FIXTURES, dest)
    return dest


def test_fixtures_ingest_writes_facts_chunks_and_meta(tmp_path: Path):
    fixtures = _copy_fixture_tree(tmp_path / "fixtures")
    facts_path = tmp_path / "facts.parquet"
    chunks_path = tmp_path / "chunks.parquet"
    meta_path = tmp_path / "corpus.meta.json"

    meta = run_ingest(
        CATALOG,
        html_dir=fixtures,
        facts_path=facts_path,
        chunks_path=chunks_path,
        meta_path=meta_path,
        fetched_on=date(2026, 12, 15),
    )

    assert facts_path.is_file()
    assert chunks_path.is_file()
    assert meta_path.is_file()
    assert meta.fact_count == 5
    assert meta.embedding_model is None
    assert meta.chunk_count > 5

    facts = pl.read_parquet(facts_path)
    chunks = pl.read_parquet(chunks_path)
    assert facts.height == 5
    assert set(facts["scheme_id"].to_list()) == {scheme.id for scheme in CATALOG.schemes}
    assert chunks.height == meta.chunk_count

    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    assert payload["fact_count"] == 5
    assert payload["embedding_model"] is None

    scheme_chunks = chunks.filter(pl.col("scheme_id").is_not_null())
    doc_chunks = chunks.filter(pl.col("doc_id").is_not_null())
    # Groww fixtures emit 14 kept sections per scheme (attrs + holdings/sectors).
    assert scheme_chunks.height == 5 * 14
    assert doc_chunks.height >= 2
    assert all(
        ("groww.in" in url) == (scheme_id is not None)
        for url, scheme_id in zip(
            chunks["source_url"].to_list(),
            chunks["scheme_id"].to_list(),
            strict=True,
        )
    )


def test_cli_fixtures_mode_atomic_write(tmp_path: Path):
    fixtures = _copy_fixture_tree(tmp_path / "fixtures")
    facts_path = tmp_path / "out" / "facts.parquet"
    chunks_path = tmp_path / "out" / "chunks.parquet"
    meta_path = tmp_path / "out" / "corpus.meta.json"

    code = main(
        [
            "--fixtures",
            str(fixtures),
            "--sources",
            str(ROOT / "data" / "sources.yaml"),
            "--facts-path",
            str(facts_path),
            "--chunks-path",
            str(chunks_path),
            "--meta-path",
            str(meta_path),
        ]
    )
    assert code == 0
    assert facts_path.exists()
    assert chunks_path.exists()
    assert meta_path.exists()


def test_missing_expense_ratio_exits_nonzero_and_leaves_parquet(tmp_path: Path):
    fixtures = _copy_fixture_tree(tmp_path / "fixtures")
    # Replace the mid-cap Direct page with the missing-expense fixture.
    src = FIXTURES / "schemes" / "hdfc-mid-cap-missing-expense.html"
    dest = fixtures / "schemes" / "hdfc-mid-cap-direct.html"
    shutil.copyfile(src, dest)

    facts_path = tmp_path / "facts.parquet"
    chunks_path = tmp_path / "chunks.parquet"
    meta_path = tmp_path / "corpus.meta.json"

    # Seed an existing successful cache that must remain unchanged.
    good = run_ingest(
        CATALOG,
        html_dir=_copy_fixture_tree(tmp_path / "good-fixtures"),
        facts_path=facts_path,
        chunks_path=chunks_path,
        meta_path=meta_path,
        fetched_on=date(2026, 12, 15),
    )
    before_facts = facts_path.read_bytes()
    before_chunks = chunks_path.read_bytes()
    before_meta = meta_path.read_text(encoding="utf-8")
    assert good.fact_count == 5

    with pytest.raises(IngestError, match="expense_ratio"):
        run_ingest(
            CATALOG,
            html_dir=fixtures,
            facts_path=facts_path,
            chunks_path=chunks_path,
            meta_path=meta_path,
            fetched_on=date(2026, 12, 15),
        )

    assert facts_path.read_bytes() == before_facts
    assert chunks_path.read_bytes() == before_chunks
    assert meta_path.read_text(encoding="utf-8") == before_meta

    code = main(
        [
            "--fixtures",
            str(fixtures),
            "--sources",
            str(ROOT / "data" / "sources.yaml"),
            "--facts-path",
            str(facts_path),
            "--chunks-path",
            str(chunks_path),
            "--meta-path",
            str(meta_path),
        ]
    )
    assert code == 1
    assert facts_path.read_bytes() == before_facts
