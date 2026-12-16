"""Representative questions shared by the 10A Groq sample and the 10C benchmark.

Frozen IDs and questions from ``evaluation/baseline/dataset.jsonl`` (groq_sample).
Corpus snapshot expectations use production fact/chunk values at benchmark time;
``expected_contains`` below mirrors the frozen dataset labels for accuracy checks.
"""

from __future__ import annotations

from typing import Any

# Same six IDs as Phase 10A Groq sample (documents/evals.md §8).
SAMPLE: tuple[dict[str, Any], ...] = (
    {
        "id": "EF01",
        "path": "A",
        "target": "expense_ratio",
        "question": "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
        "expected_contains": ["0.73%"],
        "template_supported": True,
    },
    {
        "id": "EF16",
        "path": "A",
        "target": "nav",
        "question": "What is the NAV of HDFC Large Cap Fund Direct Growth?",
        "expected_contains": ["₹1300.54", "15-Dec-2026"],
        "template_supported": True,
    },
    {
        "id": "EB01",
        "path": "B",
        "target": "objective",
        "question": "What is the investment objective of HDFC Mid Cap Fund Direct Growth?",
        "expected_contains": [],  # passage-dependent; scored as model answer present
        "template_supported": False,
    },
    {
        "id": "EB08",
        "path": "B",
        "target": "holdings",
        "question": "What are the top holdings of HDFC Large Cap Fund Direct Growth?",
        "expected_contains": [],
        "template_supported": False,
    },
    {
        "id": "GD02",
        "path": "C",
        "target": "elss_lock_in",
        "question": "What is the meaning of ELSS?",
        "expected_contains": [],
        "template_supported": False,
    },
    {
        "id": "GD10",
        "path": "C",
        "target": "statements",
        "question": "Where can I find the capital gains calculators?",
        "expected_contains": [],
        "template_supported": False,
    },
)

# Phase 10A published totals for the five calls that reached Groq (pre-10C).
# Path A share (EF01+EF16) is the optimization target; GD10 intent may differ
# from the frozen 10A note depending on later gate tweaks.
BASELINE_10A = {
    "llm_calls": 5,
    "prompt_tokens": 1515,
    "completion_tokens": 460,
    "total_tokens": 1975,
    "mean_latency_ms": 837.0,
    "path_a_calls": 2,
    "path_a_tokens": 625,  # EF01 308 + EF16 317 in the mocked replay
}
