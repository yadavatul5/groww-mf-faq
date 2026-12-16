"""Phase 10A harness checks. Does not load FastEmbed or replace FakeEmbedder tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from evaluation.baseline.label import label_cases
from evaluation.baseline.metrics import percentile, ranking_metrics, summarize_rows
from evaluation.baseline.specs import CASES, validate_specs

ROOT = Path(__file__).resolve().parents[1]


def test_specs_cover_required_slices() -> None:
    validate_specs()
    assert len(CASES) >= 100


def test_labeler_source_does_not_import_the_retrieval_engine() -> None:
    label_src = (ROOT / "evaluation" / "baseline" / "label.py").read_text(encoding="utf-8")
    build_src = (ROOT / "evaluation" / "baseline" / "build_dataset.py").read_text(encoding="utf-8")
    specs_src = (ROOT / "evaluation" / "baseline" / "specs.py").read_text(encoding="utf-8")
    for name, source in (
        ("label.py", label_src),
        ("build_dataset.py", build_src),
        ("specs.py", specs_src),
    ):
        assert "app.answer" not in source, name
        assert "app.gate" not in source, name
        assert "chromadb" not in source, name
        assert "app.corpus.chroma_store" not in source, name


def test_ranking_metrics_hit_and_false_retrieval() -> None:
    perfect = ranking_metrics(["a"], ["a"], k=1)
    assert perfect["hit"] == 1.0
    assert perfect["precision"] == 1.0
    assert perfect["recall"] == 1.0
    assert perfect["mrr"] == 1.0
    assert perfect["false_retrieval"] is False

    # One relevant hit in a top-4 list: precision uses K, not the list length.
    partial = ranking_metrics(["gold", "other"], ["gold"], k=4)
    assert partial["hit"] == 1.0
    assert partial["precision"] == 0.25
    assert partial["recall"] == 1.0
    assert partial["mrr"] == 1.0
    assert partial["false_retrieval"] is True

    miss = ranking_metrics(["other"], ["gold"], k=1)
    assert miss["hit"] == 0.0
    assert miss["mrr"] == 0.0
    assert miss["false_retrieval"] is True

    # No gold chunk: ranking metrics are undefined; any return is a false retrieval.
    empty_gold = ranking_metrics(["x"], [], k=4)
    assert empty_gold["hit"] is None
    assert empty_gold["recall"] is None
    assert empty_gold["false_retrieval"] is True

    quiet = ranking_metrics([], [], k=1)
    assert quiet["false_retrieval"] is False
    assert quiet["hit"] is None


def test_percentile_and_summary_skip_undefined_recall() -> None:
    assert percentile([10.0, 20.0, 30.0], 50) == 20.0
    rows = [
        {
            "expected_path": "C",
            "relevant_chunk_ids": ["a"],
            "intent_correct": True,
            "target_correct": True,
            "scheme_correct": True,
            "structured_correct": None,
            "exact_chunk_correct": None,
            "hit": 1.0,
            "precision": 0.25,
            "recall": 1.0,
            "mrr": 1.0,
            "false_retrieval": False,
            "retrieval_ms": 10.0,
        },
        {
            "expected_path": "none",
            "relevant_chunk_ids": [],
            "intent_correct": False,
            "target_correct": False,
            "scheme_correct": True,
            "structured_correct": None,
            "exact_chunk_correct": None,
            "hit": None,
            "precision": None,
            "recall": None,
            "mrr": None,
            "false_retrieval": True,
            "retrieval_ms": None,
        },
    ]
    summary = summarize_rows(rows)
    assert summary["n"] == 2
    assert summary["intent_accuracy"] == 0.5
    assert summary["hit_rate_at_k"] == 1.0
    assert summary["ranking_n"] == 1
    assert summary["false_retrieval_rate"] == 0.5
    assert summary["false_retrieval_rate_when_no_gold"] == 1.0
    assert summary["retrieval_latency_ms"]["n"] == 1


def test_gold_expense_ratio_comes_from_facts_not_retrieval() -> None:
    facts_path = ROOT / "data" / "facts.parquet"
    chunks_path = ROOT / "data" / "chunks.parquet"
    if not facts_path.is_file() or not chunks_path.is_file():
        pytest.skip("production parquet corpus is not present")
    import polars as pl

    facts = list(pl.read_parquet(facts_path).iter_rows(named=True))
    chunks = list(pl.read_parquet(chunks_path).drop("embedding").iter_rows(named=True))
    # Label only the Path A expense-ratio case. Full CASES still includes frozen
    # 10A Path C heading ids that are intentionally absent after the 10G corpus
    # promotion; those gold ids remain in evaluation/baseline/dataset.jsonl.
    ef01_spec = next(case for case in CASES if case["id"] == "EF01")
    labeled = label_cases([ef01_spec], facts, chunks)
    mid = next(row for row in facts if row["scheme_id"] == "hdfc-mid-cap")
    ef01 = labeled[0]
    assert ef01["id"] == "EF01"
    assert ef01["relevant_chunk_ids"] == ["hdfc-mid-cap:expense_ratio"]
    assert mid["expense_ratio"] in ef01["expected_contains"]
    assert "app.answer.retrieve" not in ef01["provenance"]
