"""Freeze the baseline dataset from facts.parquet and chunks.parquet.

Does not call retrieval, intent classification, or Chroma. Re-run only when
the corpus snapshot is intentionally rebaselined.

    python evaluation/baseline/build_dataset.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import date, datetime
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.baseline.label import LabelError, label_cases  # noqa: E402
from evaluation.baseline.specs import CASES, validate_specs  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
DATASET_PATH = OUT_DIR / "dataset.jsonl"
META_PATH = OUT_DIR / "dataset_meta.json"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RETRIEVAL_TOP_K = 4
RETRIEVAL_MIN_SCORE = 0.45


def _jsonable(value: object) -> object:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return value


def _frame_rows(frame: pl.DataFrame) -> list[dict]:
    rows: list[dict] = []
    for row in frame.iter_rows(named=True):
        rows.append({key: _jsonable(val) for key, val in row.items() if key != "embedding"})
    return rows


def build(facts_path: Path, chunks_path: Path) -> tuple[list[dict], dict]:
    validate_specs()
    facts = _frame_rows(pl.read_parquet(facts_path))
    chunks = _frame_rows(pl.read_parquet(chunks_path))
    try:
        cases = label_cases(CASES, facts, chunks)
    except LabelError as exc:
        raise SystemExit(f"label error: {exc}") from exc
    as_of_values = [_jsonable(row.get("as_of")) for row in facts]
    meta = {
        "phase": "10A",
        "built_from": {
            "facts_path": str(facts_path.relative_to(ROOT)),
            "chunks_path": str(chunks_path.relative_to(ROOT)),
        },
        "case_count": len(cases),
        "fact_count": len(facts),
        "chunk_count": len(chunks),
        "fact_as_of_values": sorted({str(value) for value in as_of_values if value}),
        "embedding_model": EMBEDDING_MODEL,
        "retrieval_top_k": RETRIEVAL_TOP_K,
        "retrieval_min_score": RETRIEVAL_MIN_SCORE,
        "k_by_path": {"A": 1, "B": 1, "C": RETRIEVAL_TOP_K, "none": 1},
        "label_source": "facts.parquet and chunks.parquet only; retrieval engine not used",
    }
    return cases, meta


def write_dataset(cases: list[dict], meta: dict) -> None:
    lines = [json.dumps(case, ensure_ascii=False, sort_keys=True) for case in cases]
    payload = "\n".join(lines) + "\n"
    DATASET_PATH.write_text(payload, encoding="utf-8")
    meta["dataset_sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    meta["dataset_path"] = "evaluation/baseline/dataset.jsonl"
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    facts_path = ROOT / "data" / "facts.parquet"
    chunks_path = ROOT / "data" / "chunks.parquet"
    cases, meta = build(facts_path, chunks_path)
    write_dataset(cases, meta)
    by_cat: dict[str, int] = {}
    by_path: dict[str, int] = {}
    for case in cases:
        by_cat[case["category"]] = by_cat.get(case["category"], 0) + 1
        by_path[case["expected_path"]] = by_path.get(case["expected_path"], 0) + 1
    print(f"wrote {len(cases)} cases to {DATASET_PATH}")
    print(f"categories: {by_cat}")
    print(f"paths: {by_path}")
    print(f"sha256: {meta['dataset_sha256']}")


if __name__ == "__main__":
    main()
