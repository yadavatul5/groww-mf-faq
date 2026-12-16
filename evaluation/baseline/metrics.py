"""Ranking and gate metrics for the frozen baseline.

Pure functions. They do not load a model or open Chroma.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any


def ranking_metrics(
    retrieved: list[str],
    relevant: list[str],
    k: int,
) -> dict[str, float | bool | None]:
    """Score one ranked list.

    Precision@K divides by K, including empty slots when fewer than K chunks
    are returned. Recall@K, Hit Rate@K, and MRR are undefined when ``relevant``
    is empty (there is no chunk that should be found). False retrieval is true
    when any returned id is outside the gold set, including when gold is empty.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    rel = set(relevant)
    top = retrieved[:k]
    false_retrieval = any(chunk_id not in rel for chunk_id in retrieved)
    if not rel:
        return {
            "hit": None,
            "precision": None,
            "recall": None,
            "mrr": None,
            "false_retrieval": false_retrieval,
        }
    hits = sum(1 for chunk_id in top if chunk_id in rel)
    rank = next((i for i, chunk_id in enumerate(retrieved, start=1) if chunk_id in rel), None)
    return {
        "hit": 1.0 if hits else 0.0,
        "precision": hits / k,
        "recall": hits / len(rel),
        "mrr": (1.0 / rank) if rank else 0.0,
        "false_retrieval": false_retrieval,
    }


def percentile(values: list[float], p: float) -> float | None:
    """Linear percentile. ``p`` is in 0..100."""
    if not values:
        return None
    if not 0 <= p <= 100:
        raise ValueError("p must be between 0 and 100")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (p / 100)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def _mean(values: list[float | None]) -> float | None:
    defined = [value for value in values if value is not None]
    if not defined:
        return None
    return sum(defined) / len(defined)


def _rate(flags: list[bool]) -> float | None:
    if not flags:
        return None
    return sum(1 for flag in flags if flag) / len(flags)


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Macro-average metrics already computed on each row."""
    latencies = [
        float(row["retrieval_ms"])
        for row in rows
        if row.get("retrieval_ms") is not None
    ]
    no_gold = [row for row in rows if not row.get("relevant_chunk_ids")]
    with_gold = [row for row in rows if row.get("relevant_chunk_ids")]
    conditional = [
        row
        for row in rows
        if row.get("intent_correct") and row.get("target_correct") and row.get("scheme_correct")
    ]
    return {
        "n": len(rows),
        "intent_accuracy": _rate([bool(row["intent_correct"]) for row in rows]),
        "target_accuracy": _rate([bool(row["target_correct"]) for row in rows]),
        "scheme_accuracy": _rate([bool(row["scheme_correct"]) for row in rows]),
        "structured_retrieval_accuracy": _mean(
            [row["structured_correct"] for row in rows if row.get("structured_correct") is not None]
        ),
        "structured_n": sum(1 for row in rows if row.get("structured_correct") is not None),
        "exact_chunk_accuracy": _mean(
            [
                row["exact_chunk_correct"]
                for row in rows
                if row.get("exact_chunk_correct") is not None
            ]
        ),
        "exact_chunk_n": sum(1 for row in rows if row.get("exact_chunk_correct") is not None),
        "exact_chunk_accuracy_given_correct_gate": _mean(
            [
                row["exact_chunk_correct"]
                for row in conditional
                if row.get("exact_chunk_correct") is not None
            ]
        ),
        "hit_rate_at_k": _mean([row["hit"] for row in rows]),
        "precision_at_k": _mean([row["precision"] for row in rows]),
        "recall_at_k": _mean([row["recall"] for row in rows]),
        "mrr": _mean([row["mrr"] for row in rows]),
        "ranking_n": sum(1 for row in rows if row.get("hit") is not None),
        "false_retrieval_rate": _rate([bool(row["false_retrieval"]) for row in rows]),
        "false_retrieval_rate_when_no_gold": _rate(
            [bool(row["false_retrieval"]) for row in no_gold]
        ),
        "contamination_rate": _rate([bool(row["false_retrieval"]) for row in with_gold]),
        "retrieval_latency_ms": {
            "n": len(latencies),
            "mean": _mean(latencies),
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
        },
    }


def summarize_by(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    return {name: summarize_rows(group) for name, group in sorted(groups.items())}
