#!/usr/bin/env python3
"""Manual check: sample stored embeddings and ask questions against Chroma.

Usage (from repo root, venv active):

    python scripts/verify_embeddings.py

Shows:
  1. A few stored chunk embeddings (truncated vectors)
  2. Query embeddings for sample questions
  3. Cosine matches — filtered by expected doc_id (production path)
  4. Unfiltered top hits across the whole collection (sanity check)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running as `python scripts/verify_embeddings.py` without install tricks.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.corpus.chroma_store import (
    cosine_similarity_from_distance,
    open_client,
    search_question,
)
from app.corpus.embed import FastEmbedEmbedder

# Questions we expect to land on a specific general document.
PROBE_QUESTIONS: list[tuple[str, str]] = [
    ("What is the ELSS lock-in period?", "elss-lock-in"),
    ("How long are ELSS units locked?", "elss-lock-in"),
    ("How do I download a capital gains statement?", "capital-gains-statement"),
    ("Where can I get my mutual fund capital gain statement?", "capital-gains-statement"),
]

# Sample chunk ids to print stored vectors for.
SAMPLE_CHUNK_IDS = [
    "elss-lock-in:lock-in-period",
    "capital-gains-statement:how-to-download-it",
    "hdfc-mid-cap:expense_ratio",
]

PREVIEW_DIMS = 8


def _fmt_vector(values: list[float], n: int = PREVIEW_DIMS) -> str:
    head = ", ".join(f"{v:+.4f}" for v in values[:n])
    return f"[{head}, ...]  dim={len(values)}"


def _preview_text(text: str, limit: int = 90) -> str:
    one_line = " ".join(text.split())
    if len(one_line) <= limit:
        return one_line
    return one_line[: limit - 3] + "..."


def show_stored_embeddings(collection, chunk_ids: list[str]) -> None:
    print("=" * 72)
    print("1) STORED CHUNK EMBEDDINGS (sample)")
    print("=" * 72)
    result = collection.get(
        ids=chunk_ids,
        include=["documents", "metadatas", "embeddings"],
    )
    ids = result.get("ids") or []
    if not ids:
        print("  (none of the sample chunk ids were found in Chroma)")
        return

    embeddings = result.get("embeddings")
    # chromadb may return a numpy array; normalize to nested lists.
    if embeddings is None:
        print("  (collection returned no embeddings — re-run index_chroma)")
        return

    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    for i, chunk_id in enumerate(ids):
        vec = list(map(float, embeddings[i]))
        meta = metadatas[i] or {}
        doc = documents[i] or ""
        print(f"\n  chunk_id : {chunk_id}")
        print(f"  doc_id   : {meta.get('doc_id')!r}  scheme_id: {meta.get('scheme_id')!r}")
        print(f"  text     : {_preview_text(doc)}")
        print(f"  vector   : {_fmt_vector(vec)}")


def show_query_and_matches(
    collection,
    embedder: FastEmbedEmbedder,
    *,
    top_k: int,
    min_score: float,
) -> list[bool]:
    print("\n" + "=" * 72)
    print("2) QUESTIONS → QUERY EMBEDDING → CHROMA MATCHES")
    print("=" * 72)

    outcomes: list[bool] = []
    for question, expected_doc_id in PROBE_QUESTIONS:
        query_vec = embedder.embed_query(question)
        print(f"\n  Q: {question}")
        print(f"  expected doc_id : {expected_doc_id}")
        print(f"  query vector   : {_fmt_vector(query_vec)}")

        # Production path: filter to the expected document family.
        filtered = search_question(
            collection,
            embedder,
            question,
            expected_doc_id,
            top_k=top_k,
            min_score=min_score,
        )
        print(f"  filtered hits (doc_id={expected_doc_id}, min_score={min_score}):")
        if not filtered:
            print("    (none above threshold)")
            outcomes.append(False)
        else:
            for rank, chunk in enumerate(filtered, start=1):
                print(
                    f"    {rank}. {chunk.chunk_id}  "
                    f"doc_id={chunk.doc_id}  "
                    f"text={_preview_text(chunk.text, 70)}"
                )
            ok = all(c.doc_id == expected_doc_id for c in filtered) and bool(filtered)
            outcomes.append(ok)
            print(f"  filtered OK    : {ok}")

        # Sanity: unfiltered ANN over the whole collection (no doc_id where).
        raw = collection.query(
            query_embeddings=[query_vec],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        print("  unfiltered top hits (whole corpus):")
        ids = (raw.get("ids") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        for rank, (chunk_id, meta, dist, doc) in enumerate(
            zip(ids, metas, dists, docs, strict=False),
            start=1,
        ):
            score = cosine_similarity_from_distance(dist)
            meta = meta or {}
            marker = "✓" if meta.get("doc_id") == expected_doc_id else "·"
            print(
                f"    {marker} {rank}. score={score:.3f}  {chunk_id}  "
                f"doc_id={meta.get('doc_id')!r}  "
                f"text={_preview_text(doc or '', 60)}"
            )
        top_doc = (metas[0] or {}).get("doc_id") if metas else None
        print(
            f"  unfiltered top doc_id matches expected: "
            f"{top_doc == expected_doc_id}  (top={top_doc!r})"
        )

    return outcomes


def main() -> int:
    settings = Settings()
    chroma_path = settings.chroma_path
    if not chroma_path.exists():
        print(f"missing Chroma dir: {chroma_path}", file=sys.stderr)
        print("run: python -m app.corpus.index_chroma", file=sys.stderr)
        return 1

    client = open_client(chroma_path)
    try:
        collection = client.get_collection(settings.chroma_collection)
    except Exception as exc:  # noqa: BLE001
        print(f"cannot open collection {settings.chroma_collection!r}: {exc}", file=sys.stderr)
        return 1

    print(f"model      : {settings.embedding_model}")
    print(f"chroma     : {chroma_path} / {settings.chroma_collection}")
    print(f"count      : {collection.count()}")
    print(f"space      : {collection.metadata}")
    print(f"min_score  : {settings.retrieval_min_score}  top_k: {settings.retrieval_top_k}")

    show_stored_embeddings(collection, SAMPLE_CHUNK_IDS)

    print("\nLoading FastEmbed (local)…")
    embedder = FastEmbedEmbedder(settings.embedding_model)
    print(f"embedder OK  dim={embedder.dimension}")

    outcomes = show_query_and_matches(
        collection,
        embedder,
        top_k=settings.retrieval_top_k,
        min_score=settings.retrieval_min_score,
    )

    print("\n" + "=" * 72)
    print("3) SUMMARY")
    print("=" * 72)
    passed = sum(1 for ok in outcomes if ok)
    total = len(outcomes)
    print(f"  filtered retrieval checks passed: {passed}/{total}")
    if passed != total:
        print("  Some filtered searches returned nothing or mixed doc_ids.")
        print("  Re-check embed_chunks / index_chroma if this persists.")
        return 1
    print("  Embeddings look consistent with the expected documents.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
