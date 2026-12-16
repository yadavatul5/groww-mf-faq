"""Phase 10C: template-first Path A + mocked cost benchmark (no live Groq)."""

from __future__ import annotations

from evaluation.phase10c.run_cost_benchmark import run_mocked_benchmark
from evaluation.phase10c.sample import BASELINE_10A, SAMPLE


def test_mocked_benchmark_avoids_path_a_llm_calls():
    report = run_mocked_benchmark()
    assert report["available"] is True
    assert report["mode"] == "mocked"
    assert report["sample_size"] == len(SAMPLE)
    assert report["llm_calls_avoided"] == 2

    # Six factual paths under the current gate (GD10 → statements).
    assert report["before"]["llm_calls"] == 6
    assert report["after"]["llm_calls"] == 4

    path_a = BASELINE_10A["path_a_tokens"]
    assert report["token_delta"]["total_tokens"] == -path_a
    assert (
        report["before"]["total_tokens"] - report["after"]["total_tokens"] == path_a
    )

    assert report["before"]["accurate"] == report["before"]["n"]
    assert report["after"]["accurate"] == report["after"]["n"]

    after_by_id = {row["id"]: row for row in report["rows_after"]}
    assert after_by_id["EF01"]["llm_called"] is False
    assert after_by_id["EF01"]["sentence_source"] == "template"
    assert after_by_id["EF16"]["llm_called"] is False
    assert after_by_id["EF16"]["sentence_source"] == "template"
    assert after_by_id["EB01"]["llm_called"] is True
    assert after_by_id["EB08"]["llm_called"] is True
    assert after_by_id["GD02"]["llm_called"] is True
    assert after_by_id["GD10"]["llm_called"] is True
