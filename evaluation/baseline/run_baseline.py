"""Score the frozen Phase 10A dataset.

Uses FastEmbed BGE and a byte copy of the persisted Chroma collection.
Does not modify retrieval, intent rules, thresholds, or the production corpus.

    python evaluation/baseline/run_baseline.py
    python evaluation/baseline/run_baseline.py --skip-groq
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.answer.guard import guard_sentences  # noqa: E402
from app.answer.llm import GroqLLMClient, parse_model_content  # noqa: E402
from app.answer.prompt import (  # noqa: E402
    build_messages,
    build_repair_messages,
    completion_token_budget,
)
from app.answer.retrieve import RetrievalError  # noqa: E402
from app.answer.service import _retrieve_for_intent  # noqa: E402
from app.config import Settings  # noqa: E402
from app.corpus.chroma_store import cosine_similarity_from_distance  # noqa: E402
from app.corpus.embed import FastEmbedEmbedder  # noqa: E402
from app.corpus.store import CorpusStore  # noqa: E402
from app.gate.intent import classify  # noqa: E402
from app.gate.pii import find_pii  # noqa: E402
from app.gate.schemes import match_schemes  # noqa: E402
from evaluation.baseline.metrics import ranking_metrics, summarize_by, summarize_rows  # noqa: E402

BASELINE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASELINE_DIR / "dataset.jsonl"
META_PATH = BASELINE_DIR / "dataset_meta.json"
DEFAULT_OUT = BASELINE_DIR / "results" / "baseline.json"


def _load_dataset() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = DATASET_PATH.read_bytes()
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    digest = hashlib.sha256(payload).hexdigest()
    if digest != meta.get("dataset_sha256"):
        raise SystemExit(
            "dataset.jsonl hash does not match dataset_meta.json. "
            "Restore the frozen files or rebaseline with build_dataset.py."
        )
    cases = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
    if len(cases) != meta.get("case_count"):
        raise SystemExit(
            f"dataset has {len(cases)} cases; meta records {meta.get('case_count')}"
        )
    return cases, meta


def _assert_frozen_params(settings: Any, meta: dict[str, Any]) -> None:
    if settings.embedding_model != meta["embedding_model"]:
        raise SystemExit(
            f"embedding model is {settings.embedding_model!r}; "
            f"baseline froze {meta['embedding_model']!r}"
        )
    if settings.retrieval_top_k != meta["retrieval_top_k"]:
        raise SystemExit(
            f"RETRIEVAL_TOP_K is {settings.retrieval_top_k}; "
            f"baseline froze {meta['retrieval_top_k']}"
        )
    if abs(settings.retrieval_min_score - float(meta["retrieval_min_score"])) > 1e-9:
        raise SystemExit(
            f"RETRIEVAL_MIN_SCORE is {settings.retrieval_min_score}; "
            f"baseline froze {meta['retrieval_min_score']}"
        )


def _copy_chroma(source: Path) -> Path:
    """Copy the persisted index so scoring does not open the production directory."""
    if not source.exists():
        raise SystemExit(f"missing Chroma directory: {source}")
    temp_root = Path(tempfile.mkdtemp(prefix="baseline-chroma-"))
    dest = temp_root / "chroma_db"
    shutil.copytree(source, dest)
    return dest


def _clip(text: str | None, limit: int = 180) -> str | None:
    if text is None:
        return None
    compact = " ".join(str(text).split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def _contains_all(blob: str, tokens: list[str]) -> bool:
    folded = blob.casefold()
    return all(token.casefold() in folded for token in tokens)


def _score_case(case: dict[str, Any], store: Any, catalog: Any) -> dict[str, Any]:
    question = case["question"]
    matched = match_schemes(question, catalog)
    pii = find_pii(question)
    predicted_target: str | None = None
    retrieval_called = False
    retrieval_ms: float | None = None
    error: str | None = None
    retrieved_ids: list[str] = []
    value: str | None = None
    passages: list[str] = []
    result: Any = None

    if pii:
        predicted_intent = "pii"
    else:
        intent = classify(question, matched)
        predicted_intent = intent.name
        predicted_target = intent.target
        if intent.name == "factual":
            retrieval_called = True
            started = time.perf_counter()
            try:
                result = _retrieve_for_intent(
                    store,
                    question,
                    target=intent.target or "",
                    scheme_id=intent.scheme_id,
                )
            except RetrievalError as exc:
                error = type(exc).__name__
            else:
                retrieved_ids = [chunk.chunk_id for chunk in result.passages]
                value = None if result.value is None else str(result.value)
                passages = list(result.passage_texts)
            retrieval_ms = (time.perf_counter() - started) * 1000

    path = case["expected_path"]
    k = 4 if path == "C" else 1
    ranked = ranking_metrics(retrieved_ids, case["relevant_chunk_ids"], k)
    ranked_at_1 = ranking_metrics(retrieved_ids, case["relevant_chunk_ids"], 1)

    blob = "\n".join([value or "", *passages])
    structured: float | None
    if path != "A":
        structured = None
    else:
        scheme_ok = bool(result is not None and result.scheme_id == case["expected_scheme_ids"][0])
        same_target = result is not None and (
            result.attribute == case["expected_target"] or result.target == case["expected_target"]
        )
        target_ok = bool(same_target)
        text_ok = bool(case["expected_contains"]) and _contains_all(blob, case["expected_contains"])
        structured = 1.0 if scheme_ok and target_ok and text_ok else 0.0

    exact: float | None
    if path not in {"A", "B"} or not case["relevant_chunk_ids"]:
        exact = None
    else:
        exact = 1.0 if set(retrieved_ids) == set(case["relevant_chunk_ids"]) else 0.0

    expected_target = case.get("expected_target")
    row = {
        "id": case["id"],
        "category": case["category"],
        "expected_path": path,
        "question": question,
        "expected_intent": case["expected_intent"],
        "predicted_intent": predicted_intent,
        "intent_correct": predicted_intent == case["expected_intent"],
        "expected_target": expected_target,
        "predicted_target": predicted_target,
        "target_correct": predicted_target == expected_target,
        "expected_scheme_ids": list(case["expected_scheme_ids"]),
        "predicted_scheme_ids": matched,
        "scheme_correct": set(matched) == set(case["expected_scheme_ids"]),
        "relevant_chunk_ids": list(case["relevant_chunk_ids"]),
        "retrieved_chunk_ids": retrieved_ids,
        "retrieval_called": retrieval_called,
        "retrieval_ms": retrieval_ms,
        "retrieval_error": error,
        "retrieved_value": _clip(value),
        "k": k,
        "structured_correct": structured,
        "exact_chunk_correct": exact,
        "hit": ranked["hit"],
        "precision": ranked["precision"],
        "recall": ranked["recall"],
        "mrr": ranked["mrr"],
        "false_retrieval": bool(ranked["false_retrieval"]),
        "hit_at_1": ranked_at_1["hit"],
        "precision_at_1": ranked_at_1["precision"],
        "recall_at_1": ranked_at_1["recall"],
        "mrr_at_1": ranked_at_1["mrr"],
        "answer_supported": case["answer_supported"],
        "notes": case.get("notes") or "",
    }
    return {"row": row, "result": result}


def _diagnostic_path_c(store: Any, case: dict[str, Any]) -> dict[str, Any] | None:
    """Untimed scores for the gold document. Not the official metric."""
    if case["expected_path"] != "C" or not case.get("doc_id"):
        return None

    doc_id = case["doc_id"]
    present = store.collection.get(where={"doc_id": doc_id}, include=["metadatas"])
    ids = list(present.get("ids") or [])
    if not ids:
        return {"doc_id": doc_id, "error": "no chunks in collection"}
    vector = store.embedder.embed_query(case["question"])
    queried = store.collection.query(
        query_embeddings=[vector],
        n_results=len(ids),
        where={"doc_id": doc_id},
        include=["distances"],
    )
    got_ids = (queried.get("ids") or [[]])[0]
    distances = (queried.get("distances") or [[]])[0]
    scored = []
    for chunk_id, distance in zip(got_ids, distances, strict=False):
        score = cosine_similarity_from_distance(distance)
        scored.append(
            {
                "chunk_id": chunk_id,
                "score": round(score, 4),
                "above_min_score": score >= store.retrieval_min_score,
                "relevant": chunk_id in set(case["relevant_chunk_ids"]),
            }
        )
    return {
        "doc_id": doc_id,
        "min_score": store.retrieval_min_score,
        "top_k": store.retrieval_top_k,
        "ranked": scored,
    }


def _corpus_consistency(store: Any, chunks_path: Path) -> dict[str, Any]:
    """Compare parquet text to the Chroma copy. Does not write either store."""
    import polars as pl

    frame = pl.read_parquet(chunks_path).select(
        ["chunk_id", "text", "scheme_id", "doc_id", "section"]
    )
    parquet_ids = set(frame["chunk_id"].to_list())
    chroma = store.collection.get(include=["documents", "metadatas"])
    chroma_ids = list(chroma.get("ids") or [])
    documents = list(chroma.get("documents") or [])
    chroma_text = {
        chunk_id: document or ""
        for chunk_id, document in zip(chroma_ids, documents, strict=False)
    }
    text_mismatches = []
    for row in frame.iter_rows(named=True):
        chunk_id = row["chunk_id"]
        if chunk_id not in chroma_text:
            continue
        if (row["text"] or "") != chroma_text[chunk_id]:
            text_mismatches.append(chunk_id)
    return {
        "parquet_chunk_count": frame.height,
        "chroma_chunk_count": len(chroma_ids),
        "ids_only_in_parquet": sorted(parquet_ids - set(chroma_ids)),
        "ids_only_in_chroma": sorted(set(chroma_ids) - parquet_ids),
        "text_mismatch_ids": text_mismatches,
    }


def _groq_sample(
    settings: Any,
    cases: list[dict[str, Any]],
    results_by_id: dict[str, Any],
) -> dict[str, Any]:
    """Primary completion only, plus one repair if JSON fails. Bounded to the sample."""
    sample = [case for case in cases if case.get("groq_sample")]
    if not settings.llm_configured:
        return {
            "available": False,
            "reason": "LLM_BASE_URL, LLM_API_KEY, or LLM_MODEL is unset",
            "calls": [],
        }

    client = GroqLLMClient.from_settings(settings)
    calls: list[dict[str, Any]] = []
    try:
        for case in sample:
            try:
                calls.append(_groq_one_case(client, case, results_by_id[case["id"]]))
            except Exception as exc:  # noqa: BLE001 — keep the retrieval report if Groq fails
                calls.append(
                    {
                        "id": case["id"],
                        "available": False,
                        "reason": type(exc).__name__,
                    }
                )
    finally:
        client.close()

    with_usage = [call for call in calls if "prompt_tokens" in call]
    prompt_tokens = sum(int(call.get("prompt_tokens") or 0) for call in with_usage)
    completion_tokens = sum(int(call.get("completion_tokens") or 0) for call in with_usage)
    return {
        "available": True,
        "model": settings.llm_model,
        "sample_size": len(sample),
        "measured_calls": len(with_usage),
        "unavailable_calls": len(sample) - len(with_usage),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "calls": calls,
    }


def _post_usage(client: Any, messages: list[dict[str, str]], *, max_tokens: int) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": client.model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    if "gpt-oss" in client.model:
        body["reasoning_effort"] = "low"
    started = time.perf_counter()
    response = client._http().post("/chat/completions", json=body)
    latency_ms = (time.perf_counter() - started) * 1000
    if response.status_code >= 400:
        return {
            "ok": False,
            "status": response.status_code,
            "latency_ms": latency_ms,
            "reason": f"HTTP {response.status_code}",
        }
    data = response.json()
    usage = data.get("usage") or {}
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return {
            "ok": False,
            "status": response.status_code,
            "latency_ms": latency_ms,
            "reason": "response missing message content",
            "usage": usage,
        }
    return {
        "ok": True,
        "status": response.status_code,
        "latency_ms": latency_ms,
        "content": content if isinstance(content, str) else "",
        "usage": usage,
    }


def _usage_tokens(usage: dict[str, Any]) -> tuple[int, int]:
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    return prompt, completion


def _groq_one_case(client: Any, case: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    result = payload["result"]
    row = payload["row"]
    if result is None:
        return {
            "id": case["id"],
            "available": False,
            "reason": (
                "production would not call the model "
                f"(intent={row['predicted_intent']}, "
                f"retrieval_called={row['retrieval_called']}, "
                f"error={row['retrieval_error']})"
            ),
        }
    budget = completion_token_budget(result.target, configured_max=client.max_tokens)
    call = _one_groq_question(
        client,
        case_id=case["id"],
        question=case["question"],
        result=result,
        budget=budget,
    )
    if call.get("sentences") is not None:
        extra_texts: list[str] = []
        if result.value is not None:
            extra_texts.append(str(result.value))
        if result.category is not None:
            extra_texts.append(result.category)
        guarded = guard_sentences(
            call["sentences"],
            citation_url=result.source_url,
            expected_source_url=result.source_url,
            fact=result.fact,
            attribute=result.attribute,
            passages=result.passage_texts,
            extra_texts=extra_texts,
        )
        call["guard_ok"] = guarded.ok
        call["guard_reason"] = guarded.reason
        call["guarded_sentences"] = guarded.sentences
    return call


def _one_groq_question(
    client: Any,
    *,
    case_id: str,
    question: str,
    result: Any,
    budget: int,
) -> dict[str, Any]:
    primary = _post_usage(client, build_messages(question, result), max_tokens=budget)
    if not primary["ok"]:
        return {
            "id": case_id,
            "available": False,
            "reason": primary["reason"],
            "latency_ms": primary["latency_ms"],
            "http_status": primary["status"],
        }
    prompt_tokens, completion_tokens = _usage_tokens(primary["usage"])
    latency_ms = float(primary["latency_ms"])
    repaired = False
    try:
        sentences = parse_model_content(primary["content"])
    except Exception as exc:  # noqa: BLE001 — record the production repair path
        repair_budget = min(budget, 160)
        repair = _post_usage(
            client,
            build_repair_messages(
                question,
                result,
                bad_content=primary["content"],
                parse_error=str(exc),
            ),
            max_tokens=repair_budget,
        )
        repaired = True
        latency_ms += float(repair["latency_ms"])
        if not repair["ok"]:
            return {
                "id": case_id,
                "available": False,
                "reason": f"repair {repair['reason']}",
                "latency_ms": latency_ms,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "repaired": True,
            }
        extra_prompt, extra_completion = _usage_tokens(repair["usage"])
        prompt_tokens += extra_prompt
        completion_tokens += extra_completion
        try:
            sentences = parse_model_content(repair["content"])
        except Exception as repair_exc:  # noqa: BLE001
            return {
                "id": case_id,
                "available": True,
                "parse_ok": False,
                "reason": type(repair_exc).__name__,
                "latency_ms": latency_ms,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "repaired": True,
                "sentences": None,
            }
    return {
        "id": case_id,
        "available": True,
        "parse_ok": True,
        "repaired": repaired,
        "latency_ms": latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "max_tokens": budget,
        "sentences": sentences,
    }


def _confusion(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str], int] = {}
    for row in rows:
        if row["intent_correct"]:
            continue
        key = (row["expected_intent"], row["predicted_intent"])
        counts[key] = counts.get(key, 0) + 1
    return [
        {"expected": expected, "predicted": predicted, "n": count}
        for (expected, predicted), count in sorted(counts.items(), key=lambda item: -item[1])
    ]


def _path_c_at_1(rows: list[dict[str, Any]]) -> dict[str, Any]:
    copies = []
    for row in rows:
        if row["expected_path"] != "C":
            continue
        copied = dict(row)
        copied["hit"] = row["hit_at_1"]
        copied["precision"] = row["precision_at_1"]
        copied["recall"] = row["recall_at_1"]
        copied["mrr"] = row["mrr_at_1"]
        copies.append(copied)
    summary = summarize_rows(copies)
    summary["k"] = 1
    return summary


def run(out_path: Path, *, skip_groq: bool) -> dict[str, Any]:
    cases, meta = _load_dataset()
    settings = Settings()
    _assert_frozen_params(settings, meta)

    chroma_copy = _copy_chroma(settings.chroma_path)
    eval_settings = settings.model_copy(update={"chroma_path": chroma_copy})
    try:
        started = time.perf_counter()
        store = CorpusStore.load(eval_settings)
        load_ms = (time.perf_counter() - started) * 1000
        if not isinstance(store.embedder, FastEmbedEmbedder):
            raise SystemExit(
                f"semantic eval requires FastEmbedEmbedder, got {type(store.embedder).__name__}"
            )
        if store.embedder.model_id != meta["embedding_model"]:
            raise SystemExit(
                f"loaded embedder {store.embedder.model_id!r} "
                f"!= frozen {meta['embedding_model']!r}"
            )
        warm_started = time.perf_counter()
        store.embedder.embed_query("baseline warmup")
        warmup_ms = (time.perf_counter() - warm_started) * 1000

        consistency = _corpus_consistency(store, settings.chunks_path)
        payloads = []
        for case in cases:
            payloads.append(_score_case(case, store, store.catalog))
        for case, payload in zip(cases, payloads, strict=True):
            payload["row"]["diagnostic_path_c"] = _diagnostic_path_c(store, case)

        rows = [payload["row"] for payload in payloads]
        by_id = {payload["row"]["id"]: payload for payload in payloads}
        if skip_groq:
            groq = {
                "available": False,
                "reason": "skipped with --skip-groq",
                "calls": [],
            }
        else:
            groq = _groq_sample(settings, cases, by_id)

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {
            "phase": "10A",
            "dataset_sha256": meta["dataset_sha256"],
            "case_count": len(rows),
            "params": {
                "embedding_model": store.embedder.model_id,
                "embedding_dimension": store.embedder.dimension,
                "embedder_class": type(store.embedder).__name__,
                "retrieval_top_k": store.retrieval_top_k,
                "retrieval_min_score": store.retrieval_min_score,
                "k_by_path": meta["k_by_path"],
                "chroma_collection": eval_settings.chroma_collection,
                "chroma_source": str(settings.chroma_path),
                "chroma_opened": "byte copy; production directory was not opened",
            },
            "cold_start": {
                "store_load_ms": load_ms,
                "warmup_embed_ms": warmup_ms,
                "ru_maxrss": rss,
                "ru_maxrss_note": (
                    "resource.RUSAGE_SELF ru_maxrss; on macOS this value is bytes. "
                    "Docker image size was not measured."
                ),
            },
            "corpus_consistency": consistency,
            "summary": {
                "overall": summarize_rows(rows),
                "by_path": summarize_by(rows, "expected_path"),
                "by_category": summarize_by(rows, "category"),
                "path_c_at_1": _path_c_at_1(rows),
            },
            "intent_confusion": _confusion(rows),
            "groq": groq,
            "unavailable_measurements": [
                "Docker image size",
                "Host RAM beyond this process ru_maxrss after the eval load",
                "Groq tokens for questions that never reach the model",
                "Groq tokens outside the 6-question sample",
            ],
            "cases": rows,
        }
    finally:
        shutil.rmtree(chroma_copy.parent, ignore_errors=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _print_summary(report: dict[str, Any]) -> None:
    print(f"cases: {report['case_count']}")
    print(f"embedder: {report['params']['embedder_class']} {report['params']['embedding_model']}")
    print(f"chroma chunks: {report['corpus_consistency']['chroma_chunk_count']}")
    for path, summary in report["summary"]["by_path"].items():
        intent = summary["intent_accuracy"]
        hit = summary["hit_rate_at_k"]
        false_rate = summary["false_retrieval_rate"]
        print(
            f"path {path}: n={summary['n']} intent={intent} "
            f"hit@k={hit} false_retrieval={false_rate}"
        )
    groq = report["groq"]
    if groq.get("available"):
        print(
            "groq measured "
            f"{groq['measured_calls']}/{groq['sample_size']} "
            f"tokens={groq['total_tokens']}"
        )
    else:
        print(f"groq unavailable: {groq.get('reason')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Phase 10A baseline")
    parser.add_argument("--skip-groq", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    try:
        report = run(args.out, skip_groq=args.skip_groq)
    except Exception:
        traceback.print_exc()
        raise SystemExit(1) from None
    _print_summary(report)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
