"""Phase 2F: ChromaDB upsert from embedded chunks (temp persistence dir)."""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from app.corpus.chroma_store import (
    ChromaStoreError,
    get_by_ids,
    open_client,
    publish_chunks,
    validate_chunk_source_url,
)
from app.corpus.embed import FakeEmbedder
from app.corpus.embed_chunks import run_embed_chunks
from app.corpus.index_chroma import IndexChromaError, main, run_index_chroma
from app.corpus.ingest import run_ingest
from app.corpus.schema import ChunkRecord
from app.corpus.sources import load_sources

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
CATALOG = load_sources(ROOT / "data" / "sources.yaml")


def _seed_embedded_corpus(tmp_path: Path) -> tuple[Path, Path, Path]:
    fixtures = tmp_path / "fixtures"
    shutil.copytree(FIXTURES, fixtures)
    facts_path = tmp_path / "facts.parquet"
    chunks_path = tmp_path / "chunks.parquet"
    meta_path = tmp_path / "corpus.meta.json"
    run_ingest(
        CATALOG,
        html_dir=fixtures,
        facts_path=facts_path,
        chunks_path=chunks_path,
        meta_path=meta_path,
        fetched_on=date(2026, 12, 15),
    )
    run_embed_chunks(
        chunks_path=chunks_path,
        meta_path=meta_path,
        facts_path=facts_path,
        embedder=FakeEmbedder(model_id="BAAI/bge-small-en-v1.5"),
    )
    return facts_path, chunks_path, meta_path


def _sample_chunks() -> list[ChunkRecord]:
    return [
        ChunkRecord(
            chunk_id="hdfc-mid-cap:expense_ratio",
            scheme_id="hdfc-mid-cap",
            doc_id=None,
            section="expense_ratio",
            source_url="https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
            title="HDFC Mid Cap Direct",
            text="Total Expense Ratio 0.73%",
            as_of=date(2026, 11, 30),
            embedding=[0.1, 0.2, 0.3, 0.4],
        ),
        ChunkRecord(
            chunk_id="elss-lock-in:lock-in-period",
            scheme_id=None,
            doc_id="elss-lock-in",
            section="lock-in-period",
            source_url="https://investor.sebi.gov.in/elss.html",
            title="ELSS lock-in",
            text="ELSS funds have a lock-in period of 3 years.",
            as_of=date(2026, 11, 30),
            embedding=[0.4, 0.3, 0.2, 0.1],
        ),
    ]


def test_validate_allows_groww_and_rejects_unknown_hosts():
    validate_chunk_source_url(
        "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
    )
    validate_chunk_source_url("https://investor.sebi.gov.in/elss.html")
    with pytest.raises(ChromaStoreError, match="allowlist"):
        validate_chunk_source_url("https://www.valueresearchonline.com/funds/x")
    with pytest.raises(ChromaStoreError, match="allowlist"):
        validate_chunk_source_url(
            "https://www.hdfcfund.com/explore/mutual-funds/hdfc-mid-cap-fund/direct"
        )


def test_publish_chunks_temp_dir_roundtrip(tmp_path: Path):
    chroma_path = tmp_path / "chroma_db"
    chunks = _sample_chunks()
    result = publish_chunks(
        chunks,
        path=chroma_path,
        collection_name="mf_faq_chunks",
    )
    assert result.chunk_count == 2
    assert chroma_path.is_dir()

    client = open_client(chroma_path)
    collection = client.get_collection("mf_faq_chunks")
    assert collection.count() == 2
    assert collection.metadata.get("hnsw:space") == "cosine"

    rows = get_by_ids(
        collection,
        ["hdfc-mid-cap:expense_ratio", "elss-lock-in:lock-in-period"],
    )
    by_id = {row["chunk_id"]: row for row in rows}
    assert by_id["hdfc-mid-cap:expense_ratio"]["text"] == "Total Expense Ratio 0.73%"
    assert by_id["hdfc-mid-cap:expense_ratio"]["scheme_id"] == "hdfc-mid-cap"
    assert by_id["hdfc-mid-cap:expense_ratio"]["doc_id"] is None
    assert by_id["elss-lock-in:lock-in-period"]["doc_id"] == "elss-lock-in"
    assert by_id["elss-lock-in:lock-in-period"]["scheme_id"] is None
    assert "groww.in" in by_id["hdfc-mid-cap:expense_ratio"]["source_url"]


def test_publish_rejects_missing_embedding(tmp_path: Path):
    bad = _sample_chunks()
    bad[0] = bad[0].model_copy(update={"embedding": []})
    with pytest.raises(ChromaStoreError, match="missing embedding"):
        publish_chunks(
            bad,
            path=tmp_path / "chroma_db",
            collection_name="mf_faq_chunks",
        )


def test_run_index_chroma_from_embedded_parquet(tmp_path: Path):
    facts_path, chunks_path, meta_path = _seed_embedded_corpus(tmp_path)
    chroma_path = tmp_path / "chroma_db"
    facts_before = facts_path.read_bytes()
    chunks_before = chunks_path.read_bytes()

    meta = run_index_chroma(
        chunks_path=chunks_path,
        facts_path=facts_path,
        meta_path=meta_path,
        chroma_path=chroma_path,
        chroma_collection="mf_faq_chunks",
    )

    assert meta.chroma_path == str(chroma_path)
    assert meta.chroma_collection == "mf_faq_chunks"
    assert meta.embedding_model == "BAAI/bge-small-en-v1.5"
    assert meta.fact_count == 5
    assert facts_path.read_bytes() == facts_before
    assert chunks_path.read_bytes() == chunks_before

    client = open_client(chroma_path)
    collection = client.get_collection("mf_faq_chunks")
    assert collection.count() == meta.chunk_count
    assert collection.count() == pl.read_parquet(chunks_path).height

    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    assert payload["chroma_collection"] == "mf_faq_chunks"
    assert payload["chunk_count"] == collection.count()

    # Spot-check one scheme chunk and one ELSS chunk.
    scheme_id = "hdfc-mid-cap:expense_ratio"
    elss_id = [
        cid
        for cid in pl.read_parquet(chunks_path)["chunk_id"].to_list()
        if cid.startswith("elss-lock-in:")
    ][0]
    rows = get_by_ids(collection, [scheme_id, elss_id])
    assert {row["chunk_id"] for row in rows} == {scheme_id, elss_id}


def test_cli_index_chroma(tmp_path: Path):
    facts_path, chunks_path, meta_path = _seed_embedded_corpus(tmp_path)
    chroma_path = tmp_path / "chroma_db"
    code = main(
        [
            "--chunks-path",
            str(chunks_path),
            "--facts-path",
            str(facts_path),
            "--meta-path",
            str(meta_path),
            "--chroma-path",
            str(chroma_path),
            "--chroma-collection",
            "mf_faq_chunks",
        ]
    )
    assert code == 0
    assert open_client(chroma_path).get_collection("mf_faq_chunks").count() > 0


def test_index_fails_without_embeddings(tmp_path: Path):
    fixtures = tmp_path / "fixtures"
    shutil.copytree(FIXTURES, fixtures)
    facts_path = tmp_path / "facts.parquet"
    chunks_path = tmp_path / "chunks.parquet"
    meta_path = tmp_path / "corpus.meta.json"
    run_ingest(
        CATALOG,
        html_dir=fixtures,
        facts_path=facts_path,
        chunks_path=chunks_path,
        meta_path=meta_path,
        fetched_on=date(2026, 12, 15),
    )
    with pytest.raises(IndexChromaError, match="empty embedding"):
        run_index_chroma(
            chunks_path=chunks_path,
            facts_path=facts_path,
            meta_path=meta_path,
            chroma_path=tmp_path / "chroma_db",
            chroma_collection="mf_faq_chunks",
        )
