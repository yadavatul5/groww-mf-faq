"""Score Path C against the Phase 10G staging Chroma collection.

Uses the same embedding model, Top K = 4, and min score = 0.45 as production.
Does not modify intent rules, thresholds, the embedding model, or production data.

    python evaluation/phase10g/run_path_c_eval.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.answer.retrieve import RetrievalError, SimpleRetrievalStore  # noqa: E402
from app.answer.service import _retrieve_for_intent  # noqa: E402
from app.config import Settings  # noqa: E402
from app.corpus.chroma_store import open_client  # noqa: E402
from app.corpus.embed import FastEmbedEmbedder  # noqa: E402
from app.corpus.sources import load_sources  # noqa: E402
from app.corpus.store import load_facts  # noqa: E402
from app.gate.intent import classify  # noqa: E402
from app.gate.schemes import match_schemes  # noqa: E402
from evaluation.baseline.metrics import ranking_metrics, summarize_rows  # noqa: E402
from evaluation.phase10g.path_c_gold import PATH_C_GOLD_10A, path_c_cases  # noqa: E402

PHASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PHASE_DIR / "results"
STAGING_COLLECTION = "mf_faq_chunks_staging_10g"
BASELINE_JSON = ROOT / "evaluation" / "baseline" / "results" / "baseline.json"


def _markers_hit(
    passages: list[str],
    markers: list[str],
    *,
    mode: str = "all",
) -> bool:
    if not markers:
        return False
    blob = "\n".join(passages).casefold()
    hits = [marker.casefold() in blob for marker in markers]
    if mode == "any":
        return any(hits)
    return all(hits)


def _load_baseline_path_c() -> dict[str, Any]:
    if not BASELINE_JSON.is_file():
        return {}
    payload = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    rows = [
        row
        for row in payload.get("cases", [])
        if row.get("expected_path") == "C"
    ]
    summary = (payload.get("summary") or {}).get("by_path", {}).get("C") or {}
    path_c_at_1 = (payload.get("summary") or {}).get("path_c_at_1") or {}
    return {
        "summary": summary,
        "path_c_at_1": path_c_at_1,
        "rows": {
            row["id"]: {
                "hit": row.get("hit"),
                "precision": row.get("precision"),
                "recall": row.get("recall"),
                "mrr": row.get("mrr"),
                "relevant_chunk_ids": row.get("relevant_chunk_ids"),
                "retrieved_chunk_ids": row.get("retrieved_chunk_ids"),
                "answer_supported": row.get("answer_supported"),
            }
            for row in rows
        },
    }


def _score_case(case: dict[str, Any], store: Any, catalog: Any) -> dict[str, Any]:
    question = case["question"]
    matched = match_schemes(question, catalog)
    intent = classify(question, matched)
    retrieved_ids: list[str] = []
    passages: list[str] = []
    error: str | None = None
    started = time.perf_counter()
    try:
        result = _retrieve_for_intent(
            store,
            question,
            target=intent.target or "",
            scheme_id=intent.scheme_id,
        )
        retrieved_ids = [chunk.chunk_id for chunk in result.passages]
        passages = list(result.passage_texts)
    except RetrievalError as exc:
        error = type(exc).__name__
    retrieval_ms = (time.perf_counter() - started) * 1000

    ranked = ranking_metrics(retrieved_ids, case["relevant_chunk_ids"], k=4)
    ranked_at_1 = ranking_metrics(retrieved_ids, case["relevant_chunk_ids"], k=1)
    marker_mode = case.get("answer_markers_mode") or "all"
    answer_bearing = _markers_hit(
        passages,
        case.get("answer_markers") or [],
        mode=marker_mode,
    )

    return {
        "id": case["id"],
        "category": "general_document",
        "expected_path": "C",
        "question": question,
        "expected_intent": case["expected_intent"],
        "predicted_intent": intent.name,
        "intent_correct": intent.name == case["expected_intent"],
        "expected_target": case["expected_target"],
        "predicted_target": intent.target,
        "target_correct": intent.target == case["expected_target"],
        "expected_scheme_ids": [],
        "predicted_scheme_ids": matched,
        "scheme_correct": matched == [],
        "doc_id": case["doc_id"],
        "relevant_chunk_ids": list(case["relevant_chunk_ids"]),
        "relevant_chunk_ids_10a": list(PATH_C_GOLD_10A.get(case["id"], [])),
        "retrieved_chunk_ids": retrieved_ids,
        "retrieval_ms": retrieval_ms,
        "retrieval_error": error,
        "k": 4,
        "structured_correct": None,
        "exact_chunk_correct": None,
        "hit": ranked["hit"],
        "precision": ranked["precision"],
        "recall": ranked["recall"],
        "mrr": ranked["mrr"],
        "false_retrieval": bool(ranked["false_retrieval"]),
        "hit_at_1": ranked_at_1["hit"],
        "precision_at_1": ranked_at_1["precision"],
        "recall_at_1": ranked_at_1["recall"],
        "mrr_at_1": ranked_at_1["mrr"],
        "answer_markers": list(case.get("answer_markers") or []),
        "answer_bearing_context": answer_bearing,
        "answer_supported": bool(case["relevant_chunk_ids"]) and answer_bearing,
        "notes": case.get("notes") or "",
        "passages_preview": [" ".join(text.split())[:180] for text in passages],
    }


def _validate_gold_against_staging(store: Any, cases: list[dict[str, Any]]) -> list[str]:
    """Ensure every non-empty gold id exists and contains its answer markers."""
    errors: list[str] = []
    for case in cases:
        markers = case.get("answer_markers") or []
        for chunk_id in case["relevant_chunk_ids"]:
            got = store.collection.get(ids=[chunk_id], include=["documents"])
            ids = got.get("ids") or []
            docs = got.get("documents") or []
            if not ids:
                errors.append(f"{case['id']}: missing gold chunk {chunk_id}")
                continue
            text = (docs[0] or "").casefold()
            missing = [m for m in markers if m.casefold() not in text]
            # Markers may be split across the gold set; check set union later.
            _ = missing
        if case["relevant_chunk_ids"] and markers:
            texts = []
            for chunk_id in case["relevant_chunk_ids"]:
                got = store.collection.get(ids=[chunk_id], include=["documents"])
                docs = got.get("documents") or []
                if docs:
                    texts.append(docs[0] or "")
            mode = case.get("answer_markers_mode") or "all"
            if not _markers_hit(texts, markers, mode=mode):
                errors.append(
                    f"{case['id']}: gold chunks lack markers {markers}"
                )
    return errors


def main() -> int:
    settings = Settings()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if abs(settings.retrieval_min_score - 0.45) > 1e-9:
        raise SystemExit(f"expected retrieval_min_score=0.45, got {settings.retrieval_min_score}")
    if settings.retrieval_top_k != 4:
        raise SystemExit(f"expected retrieval_top_k=4, got {settings.retrieval_top_k}")

    client = open_client(settings.chroma_path)
    names = {item.name for item in client.list_collections()}
    if STAGING_COLLECTION not in names:
        raise SystemExit(
            f"missing staging collection {STAGING_COLLECTION!r}. "
            "Run evaluation/phase10g/build_staging_corpus.py first."
        )

    embedder = FastEmbedEmbedder(settings.embedding_model)
    collection = client.get_collection(STAGING_COLLECTION)
    catalog = load_sources(settings.sources_path)
    facts = load_facts(settings.facts_path)
    store = SimpleRetrievalStore(
        facts_by_scheme=facts,
        collection=collection,
        embedder=embedder,
        retrieval_top_k=settings.retrieval_top_k,
        retrieval_min_score=settings.retrieval_min_score,
    )

    cases = path_c_cases()
    gold_errors = _validate_gold_against_staging(store, cases)
    if gold_errors:
        print("Gold validation failed:", file=sys.stderr)
        for err in gold_errors:
            print(f"  - {err}", file=sys.stderr)
        return 2

    rows = [_score_case(case, store, catalog) for case in cases]
    summary = summarize_rows(rows)
    answer_bearing_rate = (
        sum(1 for row in rows if row["answer_bearing_context"]) / len(rows)
        if rows
        else None
    )
    # Among questions that have markers / gold bodies.
    with_markers = [row for row in rows if row["answer_markers"]]
    answer_bearing_when_expected = (
        sum(1 for row in with_markers if row["answer_bearing_context"]) / len(with_markers)
        if with_markers
        else None
    )

    baseline = _load_baseline_path_c()
    baseline_summary = baseline.get("summary") or {}
    baseline_at_1 = baseline.get("path_c_at_1") or {}
    after_at_1 = summarize_rows(
        [
            {
                **row,
                "hit": row["hit_at_1"],
                "precision": row["precision_at_1"],
                "recall": row["recall_at_1"],
                "mrr": row["mrr_at_1"],
            }
            for row in rows
        ]
    )

    comparison = {
        "metric": [
            "hit_rate_at_4",
            "hit_rate_at_1",
            "precision_at_4",
            "recall_at_4",
            "mrr",
            "answer_bearing_context",
        ],
        "before_10a": {
            "hit_rate_at_4": baseline_summary.get("hit_rate_at_k"),
            "hit_rate_at_1": baseline_at_1.get("hit_rate_at_k"),
            "precision_at_4": baseline_summary.get("precision_at_k"),
            "recall_at_4": baseline_summary.get("recall_at_k"),
            "mrr": baseline_summary.get("mrr"),
            "answer_bearing_context": 0.0,
            "ranking_n": baseline_summary.get("ranking_n"),
            "notes": (
                "10A general-document chunks were heading-only; "
                "answer_supported was false for all 14 Path C questions."
            ),
        },
        "after_10g_staging": {
            "hit_rate_at_4": summary.get("hit_rate_at_k"),
            "hit_rate_at_1": after_at_1.get("hit_rate_at_k"),
            "precision_at_4": summary.get("precision_at_k"),
            "recall_at_4": summary.get("recall_at_k"),
            "mrr": summary.get("mrr"),
            "answer_bearing_context": answer_bearing_when_expected,
            "answer_bearing_context_all_path_c": answer_bearing_rate,
            "ranking_n": summary.get("ranking_n"),
        },
    }

    failures = [
        {
            "id": row["id"],
            "question": row["question"],
            "reason": (
                "no answer-bearing context"
                if row["answer_markers"] and not row["answer_bearing_context"]
                else "missed relevant chunk"
                if row["hit"] == 0.0
                else "false retrieval / empty gold"
            ),
            "retrieved_chunk_ids": row["retrieved_chunk_ids"],
            "relevant_chunk_ids": row["relevant_chunk_ids"],
            "answer_bearing_context": row["answer_bearing_context"],
            "hit": row["hit"],
        }
        for row in rows
        if (row["answer_markers"] and not row["answer_bearing_context"])
        or row["hit"] == 0.0
        or (not row["relevant_chunk_ids"] and row["retrieved_chunk_ids"])
    ]

    payload = {
        "phase": "10G",
        "staging_collection": STAGING_COLLECTION,
        "embedding_model": settings.embedding_model,
        "retrieval_top_k": settings.retrieval_top_k,
        "retrieval_min_score": settings.retrieval_min_score,
        "n": len(rows),
        "summary": summary,
        "answer_bearing_context_rate": answer_bearing_when_expected,
        "answer_bearing_context_rate_all": answer_bearing_rate,
        "comparison": comparison,
        "remaining_failures": failures,
        "rows": rows,
        "gold_validated": True,
    }
    out = RESULTS_DIR / "path_c_eval.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "n": len(rows),
                "hit_rate_at_4": summary.get("hit_rate_at_k"),
                "hit_rate_at_1": comparison["after_10g_staging"]["hit_rate_at_1"],
                "precision_at_4": summary.get("precision_at_k"),
                "recall_at_4": summary.get("recall_at_k"),
                "mrr": summary.get("mrr"),
                "answer_bearing_context": answer_bearing_when_expected,
                "remaining_failures": len(failures),
                "out": str(out),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
