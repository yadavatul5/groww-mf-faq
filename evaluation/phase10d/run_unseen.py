"""Score the Phase 10D unseen paraphrase / edge-case set.

Uses the same gate + retrieval scoring path as the frozen baseline runner.
Does not modify the production corpus or frozen dataset.jsonl.

    python evaluation/phase10d/run_unseen.py
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.corpus.embed import FastEmbedEmbedder  # noqa: E402
from app.corpus.store import CorpusStore  # noqa: E402
from evaluation.baseline.metrics import summarize_by, summarize_rows  # noqa: E402
from evaluation.baseline.run_baseline import (  # noqa: E402
    _copy_chroma,
    _score_case,
)

PHASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = PHASE_DIR / "unseen.jsonl"
DEFAULT_OUT = PHASE_DIR / "results" / "unseen.json"


def _load_cases() -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def run(out_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    cases = _load_cases()
    settings = Settings()
    chroma_copy = _copy_chroma(settings.chroma_path)
    eval_settings = settings.model_copy(update={"chroma_path": chroma_copy})
    try:
        started = time.perf_counter()
        store = CorpusStore.load(eval_settings)
        load_ms = (time.perf_counter() - started) * 1000
        if not isinstance(store.embedder, FastEmbedEmbedder):
            raise SystemExit(
                f"unseen eval requires FastEmbedEmbedder, got {type(store.embedder).__name__}"
            )
        payloads = [_score_case(case, store, store.catalog) for case in cases]
        rows = [payload["row"] for payload in payloads]
        summary = summarize_rows(rows)
        by_category = summarize_by(rows, "category")
        report = {
            "phase": "10D-unseen",
            "case_count": len(rows),
            "corpus_load_ms": round(load_ms, 2),
            "summary": summary,
            "by_category": by_category,
            "cases": rows,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    finally:
        parent = chroma_copy.parent
        if parent.exists() and parent.name.startswith("baseline-chroma-"):
            shutil.rmtree(parent, ignore_errors=True)


def main() -> None:
    report = run()
    s = report["summary"]
    print(
        f"unseen n={report['case_count']} "
        f"intent={s['intent_accuracy']:.3f} "
        f"scheme={s['scheme_accuracy']:.3f} "
        f"exact={s.get('exact_chunk_accuracy')} "
        f"false_retrieval={s['false_retrieval_rate']:.3f}"
    )
    print(f"wrote {DEFAULT_OUT}")


if __name__ == "__main__":
    main()
