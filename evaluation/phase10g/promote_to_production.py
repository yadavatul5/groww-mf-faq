"""Phase 10G: promote the corrected staging corpus to production safely.

Steps:
1. Verify staging parquet / Chroma collection (88 chunks, 70 schemes unchanged).
2. Snapshot the previous production corpus to a recoverable backup directory and
   a versioned Chroma collection so a failed publish cannot erase the working KB.
3. Atomically replace ``data/chunks.parquet``, publish ``mf_faq_chunks``, and
   update ``data/corpus.meta.json``.

Does not change the embedding model, Top K, similarity threshold, intent rules,
or ``data/facts.parquet``.

    python evaluation/phase10g/promote_to_production.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.corpus.chroma_store import (  # noqa: E402
    COSINE_SPACE,
    _delete_if_exists,
    open_client,
    publish_chunks,
)
from app.corpus.schema import CorpusMeta  # noqa: E402
from evaluation.phase10g.build_staging_corpus import (  # noqa: E402
    DOC_IDS,
    STAGING_COLLECTION,
    _is_heading_only,
    _to_records,
)

PHASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PHASE_DIR / "results"
STAGING_PARQUET = RESULTS_DIR / "staging_chunks.parquet"
BACKUP_COLLECTION = "mf_faq_chunks_backup_pre_10g"
EXPECTED_TOTAL = 88
EXPECTED_SCHEMES = 70
EXPECTED_DOCS = 18


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_frame(path: Path) -> pl.DataFrame:
    if not path.is_file():
        raise SystemExit(f"missing required parquet: {path}")
    return pl.read_parquet(path)


def _verify_scheme_identity(production: pl.DataFrame, staging: pl.DataFrame) -> None:
    prod_schemes = production.filter(pl.col("scheme_id").is_not_null()).sort("chunk_id")
    stag_schemes = staging.filter(pl.col("scheme_id").is_not_null()).sort("chunk_id")
    if prod_schemes.height != EXPECTED_SCHEMES or stag_schemes.height != EXPECTED_SCHEMES:
        raise SystemExit(
            f"expected {EXPECTED_SCHEMES} scheme chunks; "
            f"got production={prod_schemes.height} staging={stag_schemes.height}"
        )
    if prod_schemes["chunk_id"].to_list() != stag_schemes["chunk_id"].to_list():
        raise SystemExit("scheme chunk_id sets differ between production and staging")

    for prod_row, stag_row in zip(
        prod_schemes.iter_rows(named=True),
        stag_schemes.iter_rows(named=True),
        strict=True,
    ):
        cid = prod_row["chunk_id"]
        for col in ("scheme_id", "doc_id", "section", "source_url", "title", "text"):
            if str(prod_row.get(col)) != str(stag_row.get(col)):
                raise SystemExit(f"scheme {cid} column {col} changed in staging")
        if str(prod_row["as_of"])[:10] != str(stag_row["as_of"])[:10]:
            raise SystemExit(f"scheme {cid} as_of changed in staging")
        pe = np.asarray(prod_row["embedding"], dtype=float)
        se = np.asarray(stag_row["embedding"], dtype=float)
        if pe.shape != se.shape or not np.allclose(pe, se, rtol=0, atol=0):
            raise SystemExit(f"scheme {cid} embedding changed in staging")


def _verify_staging_shape(staging: pl.DataFrame) -> None:
    if staging.height != EXPECTED_TOTAL:
        raise SystemExit(f"staging parquet height {staging.height} != {EXPECTED_TOTAL}")
    docs = staging.filter(pl.col("doc_id").is_in(list(DOC_IDS)))
    if docs.height != EXPECTED_DOCS:
        raise SystemExit(f"staging general-doc count {docs.height} != {EXPECTED_DOCS}")
    heading_only = [
        row["chunk_id"]
        for row in docs.iter_rows(named=True)
        if _is_heading_only(row["text"] or "")
    ]
    if heading_only:
        raise SystemExit(f"staging still has heading-only chunks: {heading_only}")
    if staging.filter(pl.col("embedding").list.len() == 0).height:
        raise SystemExit("staging parquet contains empty embeddings")


def _clone_collection(
    client: Any,
    *,
    source_name: str,
    dest_name: str,
) -> int:
    source = client.get_collection(source_name)
    payload = source.get(include=["documents", "embeddings", "metadatas"])
    ids = payload.get("ids") or []
    if not ids:
        raise SystemExit(f"source collection {source_name!r} is empty")
    _delete_if_exists(client, dest_name)
    dest = client.create_collection(name=dest_name, metadata=COSINE_SPACE)
    dest.upsert(
        ids=ids,
        documents=payload.get("documents"),
        embeddings=payload.get("embeddings"),
        metadatas=payload.get("metadatas"),
    )
    if dest.count() != len(ids):
        raise SystemExit(
            f"backup collection count {dest.count()} != source {len(ids)}"
        )
    return len(ids)


def _atomic_write_parquet(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        frame.write_parquet(tmp)
        tmp.replace(path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _write_meta(
    *,
    meta_path: Path,
    previous: dict[str, Any] | None,
    chunk_count: int,
    embedding_model: str,
    chroma_path: Path,
    chroma_collection: str,
    fact_count: int,
    backup_dir: str,
    backup_collection: str,
) -> CorpusMeta:
    now = datetime.now(UTC)
    meta = CorpusMeta(
        built_at=now,
        embedding_model=embedding_model,
        fact_count=fact_count,
        chunk_count=chunk_count,
        chroma_path=str(chroma_path),
        chroma_collection=chroma_collection,
        last_facts_refresh_at=(
            previous.get("last_facts_refresh_at") if previous else None
        ),
        last_chunks_reindex_at=now,
        last_refresh_mode=(previous.get("last_refresh_mode") if previous else None),
        refresh_skipped_embed=False,
    )
    payload = meta.model_dump(mode="json")
    payload["phase_10g_promoted_at"] = now.isoformat().replace("+00:00", "Z")
    payload["phase_10g_backup_dir"] = backup_dir
    payload["phase_10g_backup_collection"] = backup_collection
    meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
    try:
        meta_tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        meta_tmp.replace(meta_path)
    except Exception:
        if meta_tmp.exists():
            meta_tmp.unlink()
        raise
    return meta


def _verify_production(
    *,
    settings: Settings,
    staging_frame: pl.DataFrame,
    previous_scheme_ids: list[str],
) -> dict[str, Any]:
    chunks = pl.read_parquet(settings.chunks_path)
    if chunks.height != EXPECTED_TOTAL:
        raise SystemExit(f"production chunks.parquet height {chunks.height}")
    if chunks["chunk_id"].to_list() != staging_frame["chunk_id"].to_list():
        raise SystemExit("production chunks.parquet ids differ from promoted staging")

    client = open_client(settings.chroma_path)
    names = {item.name for item in client.list_collections()}
    if settings.chroma_collection not in names:
        raise SystemExit(f"missing production collection {settings.chroma_collection}")
    if BACKUP_COLLECTION not in names:
        raise SystemExit(f"missing backup collection {BACKUP_COLLECTION}")

    prod_col = client.get_collection(settings.chroma_collection)
    backup_col = client.get_collection(BACKUP_COLLECTION)
    if prod_col.count() != EXPECTED_TOTAL:
        raise SystemExit(f"production Chroma count {prod_col.count()}")
    if backup_col.count() != 77:
        raise SystemExit(f"backup Chroma count {backup_col.count()} != 77")

    got = prod_col.get(include=["documents", "metadatas"])
    chroma_ids = got.get("ids") or []
    if sorted(chroma_ids) != sorted(staging_frame["chunk_id"].to_list()):
        raise SystemExit("production Chroma ids disagree with parquet")

    # Scheme ids still present and texts match parquet.
    scheme_ids = [
        cid
        for cid, meta in zip(chroma_ids, got.get("metadatas") or [], strict=True)
        if (meta or {}).get("scheme_id")
    ]
    if sorted(scheme_ids) != sorted(previous_scheme_ids):
        raise SystemExit("production Chroma lost or changed scheme chunk ids")

    meta = json.loads(settings.corpus_meta_path.read_text(encoding="utf-8"))
    if meta.get("chunk_count") != EXPECTED_TOTAL:
        raise SystemExit(f"corpus.meta.json chunk_count={meta.get('chunk_count')}")
    if meta.get("embedding_model") != settings.embedding_model:
        raise SystemExit("embedding model changed during promotion")
    if meta.get("chroma_collection") != settings.chroma_collection:
        raise SystemExit("chroma_collection meta mismatch")

    docs = chunks.filter(pl.col("doc_id").is_in(list(DOC_IDS)))
    heading_only = [
        row["chunk_id"]
        for row in docs.iter_rows(named=True)
        if _is_heading_only(row["text"] or "")
    ]
    if heading_only:
        raise SystemExit(f"promoted corpus has heading-only chunks: {heading_only}")

    return {
        "chunk_count_parquet": chunks.height,
        "chunk_count_chroma": prod_col.count(),
        "chunk_count_meta": meta["chunk_count"],
        "scheme_chunk_count": len(scheme_ids),
        "general_doc_chunk_count": docs.height,
        "backup_collection_count": backup_col.count(),
        "meta": meta,
    }


def main() -> int:
    settings = Settings()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if abs(settings.retrieval_min_score - 0.45) > 1e-9:
        raise SystemExit(f"retrieval_min_score must stay 0.45, got {settings.retrieval_min_score}")
    if settings.retrieval_top_k != 4:
        raise SystemExit(f"retrieval_top_k must stay 4, got {settings.retrieval_top_k}")
    if settings.embedding_model != "BAAI/bge-small-en-v1.5":
        raise SystemExit(f"embedding model must stay BGE-small, got {settings.embedding_model}")

    production = _load_frame(settings.chunks_path)
    staging = _load_frame(STAGING_PARQUET)
    _verify_scheme_identity(production, staging)
    _verify_staging_shape(staging)

    client = open_client(settings.chroma_path)
    names = {item.name for item in client.list_collections()}
    if STAGING_COLLECTION not in names:
        raise SystemExit(
            f"missing staging collection {STAGING_COLLECTION!r}; "
            "run build_staging_corpus.py first"
        )
    staging_count = client.get_collection(STAGING_COLLECTION).count()
    if staging_count != EXPECTED_TOTAL:
        raise SystemExit(f"staging Chroma count {staging_count} != {EXPECTED_TOTAL}")
    if settings.chroma_collection not in names:
        raise SystemExit(f"missing production collection {settings.chroma_collection}")
    prod_count = client.get_collection(settings.chroma_collection).count()
    if prod_count != 77:
        raise SystemExit(
            f"refusing to promote: production count is {prod_count}, expected 77"
        )

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup_root = ROOT / "data" / "backups" / f"pre_10g_{stamp}"
    backup_root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(settings.chunks_path, backup_root / "chunks.parquet")
    shutil.copy2(settings.corpus_meta_path, backup_root / "corpus.meta.json")
    if settings.facts_path.is_file():
        shutil.copy2(settings.facts_path, backup_root / "facts.parquet")

    previous_meta: dict[str, Any] | None = None
    if settings.corpus_meta_path.is_file():
        previous_meta = json.loads(settings.corpus_meta_path.read_text(encoding="utf-8"))

    previous_scheme_ids = (
        production.filter(pl.col("scheme_id").is_not_null())["chunk_id"].to_list()
    )

    # Keep a live Chroma clone of the previous production collection.
    backup_count = _clone_collection(
        client,
        source_name=settings.chroma_collection,
        dest_name=BACKUP_COLLECTION,
    )

    backup_manifest = {
        "created_at": stamp,
        "backup_dir": str(backup_root),
        "backup_collection": BACKUP_COLLECTION,
        "backup_collection_count": backup_count,
        "previous_production_collection": settings.chroma_collection,
        "previous_chunk_count": prod_count,
        "previous_chunks_sha256": _sha256(backup_root / "chunks.parquet"),
        "previous_meta_sha256": _sha256(backup_root / "corpus.meta.json"),
        "staging_chunks_sha256": _sha256(STAGING_PARQUET),
        "staging_collection": STAGING_COLLECTION,
        "promoted_chunk_count": EXPECTED_TOTAL,
        "embedding_model": settings.embedding_model,
        "retrieval_top_k": settings.retrieval_top_k,
        "retrieval_min_score": settings.retrieval_min_score,
    }
    (backup_root / "manifest.json").write_text(
        json.dumps(backup_manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    # Promote parquet first (recoverable from backup_root on failure).
    _atomic_write_parquet(staging, settings.chunks_path)

    records = _to_records(staging)
    try:
        published = publish_chunks(
            records,
            path=settings.chroma_path,
            collection_name=settings.chroma_collection,
        )
    except Exception:
        # Restore previous parquet immediately; Chroma backup collection remains.
        shutil.copy2(backup_root / "chunks.parquet", settings.chunks_path)
        raise

    if published.chunk_count != EXPECTED_TOTAL:
        shutil.copy2(backup_root / "chunks.parquet", settings.chunks_path)
        raise SystemExit(
            f"publish returned {published.chunk_count}; restored previous parquet"
        )

    fact_count = (
        previous_meta.get("fact_count")
        if previous_meta and isinstance(previous_meta.get("fact_count"), int)
        else pl.read_parquet(settings.facts_path).height
    )
    _write_meta(
        meta_path=settings.corpus_meta_path,
        previous=previous_meta,
        chunk_count=EXPECTED_TOTAL,
        embedding_model=settings.embedding_model,
        chroma_path=settings.chroma_path,
        chroma_collection=settings.chroma_collection,
        fact_count=fact_count,
        backup_dir=str(backup_root),
        backup_collection=BACKUP_COLLECTION,
    )

    verification = _verify_production(
        settings=settings,
        staging_frame=staging,
        previous_scheme_ids=previous_scheme_ids,
    )

    report = {
        "phase": "10G",
        "status": "promoted",
        "backup": backup_manifest,
        "verification": verification,
        "production_chunks_sha256": _sha256(settings.chunks_path),
        "constraints_unchanged": {
            "embedding_model": settings.embedding_model,
            "retrieval_top_k": settings.retrieval_top_k,
            "retrieval_min_score": settings.retrieval_min_score,
        },
    }
    out = RESULTS_DIR / "promotion_report.json"
    out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "promoted",
        "chunk_count": EXPECTED_TOTAL,
        "backup_dir": str(backup_root),
        "backup_collection": BACKUP_COLLECTION,
        "report": str(out),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
