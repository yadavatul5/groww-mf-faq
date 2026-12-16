"""Phase 10C cost / latency benchmark: previous (always-LLM) vs template-first.

Default mode uses mocked LLM calls (offline, CI-safe). Optional ``--live`` runs
the same six-question sample against the production corpus and Groq.

Does not modify retrieval, embeddings, intent, or the corpus.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from evaluation.phase10c.sample import BASELINE_10A, SAMPLE

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parent / "results"

DIM = 8
AS_OF = date(2026, 11, 30)
MID_URL = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
LARGE_URL = "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth"
ELSS_URL = "https://investor.sebi.gov.in/elss.html"
STATEMENT_URL = (
    "https://www.mutualfundssahihai.com/en/how-get-capital-gain-statement-mutual-funds"
)


def _contains_all(text: str, needles: list[str]) -> bool:
    folded = text.casefold()
    return all(n.casefold() in folded for n in needles)


def _usage_dict(usage: Any) -> dict[str, int] | None:
    if usage is None:
        return None
    return {
        "prompt_tokens": int(usage.prompt_tokens),
        "completion_tokens": int(usage.completion_tokens),
        "total_tokens": int(usage.total_tokens),
    }


def _summarize(
    before_rows: list[dict[str, Any]],
    after_rows: list[dict[str, Any]],
    *,
    mode: str,
) -> dict[str, Any]:
    def _totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
        called = [r for r in rows if r.get("llm_called")]
        prompt = sum((r.get("usage") or {}).get("prompt_tokens", 0) for r in called)
        completion = sum(
            (r.get("usage") or {}).get("completion_tokens", 0) for r in called
        )
        total = sum((r.get("usage") or {}).get("total_tokens", 0) for r in called)
        latencies = [float(r["latency_ms"]) for r in rows if "latency_ms" in r]
        mean_latency = sum(latencies) / len(latencies) if latencies else 0.0
        accurate = sum(1 for r in rows if r.get("accurate"))
        return {
            "llm_calls": len(called),
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
            "mean_latency_ms": round(mean_latency, 3),
            "accurate": accurate,
            "n": len(rows),
        }

    before = _totals(before_rows)
    after = _totals(after_rows)
    return {
        "mode": mode,
        "available": True,
        "sample_size": len(SAMPLE),
        "llm_calls_avoided": before["llm_calls"] - after["llm_calls"],
        "before": before,
        "after": after,
        "token_delta": {
            "prompt_tokens": after["prompt_tokens"] - before["prompt_tokens"],
            "completion_tokens": after["completion_tokens"]
            - before["completion_tokens"],
            "total_tokens": after["total_tokens"] - before["total_tokens"],
        },
        "baseline_10a": BASELINE_10A,
        "rows_before": before_rows,
        "rows_after": after_rows,
    }


def _build_mock_store():
    from dataclasses import dataclass

    from app.corpus.chroma_store import open_client, publish_chunks
    from app.corpus.embed import FakeEmbedder
    from app.corpus.schema import ChunkRecord, FactRow, FixedLink
    from app.corpus.sources import SourceCatalog, load_sources

    @dataclass
    class _Store:
        facts_by_scheme: dict
        collection: object
        embedder: FakeEmbedder
        catalog: SourceCatalog
        built_at: datetime
        retrieval_top_k: int = 4
        retrieval_min_score: float = 0.45
        _links: dict[str, FixedLink] | None = None

        def __post_init__(self) -> None:
            self._links = {link.id: link for link in self.catalog.fixed_links}

        def fixed_link(self, link_id: str) -> FixedLink:
            assert self._links is not None
            return self._links[link_id]

    catalog = load_sources(ROOT / "data" / "sources.yaml")
    embedder = FakeEmbedder(model_id="fake", dimension=DIM)

    def fact(scheme_id: str) -> FactRow:
        return FactRow(
            scheme_id=scheme_id,
            display_name="HDFC Mid Cap Fund Direct Growth",
            groww_url=MID_URL,
            source_url=MID_URL,
            plan="direct",
            option="growth",
            category="Equity — Mid Cap",
            expense_ratio="0.73%",
            exit_load="1% if units are redeemed within 1 year from allotment.",
            min_sip_inr=100,
            min_lumpsum_inr=100,
            riskometer="Very High",
            benchmark="NIFTY Midcap 150 Index (Total Returns Index)",
            lock_in="None",
            objective="The Scheme shall follow a predominantly mid-cap strategy.",
            nav="₹234.19",
            nav_as_of="14-Dec-2026",
            aum="₹109,847.79 Cr",
            aum_as_of=None,
            fund_managers="Chirag Setalvad",
            inception_date="01-Jan-2013",
            as_of=AS_OF,
            fetched_on=date(2026, 12, 15),
        )

    def chunk(
        chunk_id: str,
        text: str,
        *,
        source_url: str,
        title: str,
    ) -> ChunkRecord:
        owner, section = chunk_id.split(":", 1)
        if owner.startswith("hdfc-"):
            scheme_id, doc_id = owner, None
        else:
            scheme_id, doc_id = None, owner
        return ChunkRecord(
            chunk_id=chunk_id,
            scheme_id=scheme_id,
            doc_id=doc_id,
            section=section,
            source_url=source_url,
            title=title,
            text=text,
            as_of=AS_OF,
            embedding=embedder.embed_documents([text])[0],
        )

    mid = fact("hdfc-mid-cap")
    large = fact("hdfc-large-cap").model_copy(
        update={
            "scheme_id": "hdfc-large-cap",
            "display_name": "HDFC Large Cap Fund Direct Growth",
            "source_url": LARGE_URL,
            "groww_url": LARGE_URL,
            "expense_ratio": "0.99%",
            "nav": "₹1300.54",
            "nav_as_of": "15-Dec-2026",
            "category": "Equity — Large Cap",
        }
    )
    chunks = [
        chunk(
            "hdfc-mid-cap:expense_ratio",
            "0.73%",
            source_url=MID_URL,
            title="HDFC Mid Cap Direct",
        ),
        chunk(
            "hdfc-large-cap:nav",
            "₹1300.54 as of 15-Dec-2026",
            source_url=LARGE_URL,
            title="HDFC Large Cap Direct",
        ),
        chunk(
            "hdfc-mid-cap:objective",
            "The Scheme invests predominantly in mid-cap stocks.",
            source_url=MID_URL,
            title="HDFC Mid Cap Direct",
        ),
        chunk(
            "hdfc-large-cap:holdings",
            "HDFC Bank 8.0%, ICICI Bank 6.0%.",
            source_url=LARGE_URL,
            title="HDFC Large Cap Direct",
        ),
        chunk(
            "elss-lock-in:meaning-of-elss",
            "ELSS means Equity Linked Savings Scheme with a three-year lock-in.",
            source_url=ELSS_URL,
            title="SEBI ELSS",
        ),
        chunk(
            "capital-gains-statement:calculators",
            "AMFI hosts capital gains calculators on the Mutual Funds Sahi Hai site.",
            source_url=STATEMENT_URL,
            title="AMFI statements",
        ),
    ]
    tmp = tempfile.TemporaryDirectory()
    chroma_path = Path(tmp.name) / "chroma_db"
    publish_chunks(chunks, path=chroma_path, collection_name="mf_faq_chunks")
    client = open_client(chroma_path)
    store = _Store(
        facts_by_scheme={"hdfc-mid-cap": mid, "hdfc-large-cap": large},
        collection=client.get_collection("mf_faq_chunks"),
        embedder=embedder,
        catalog=catalog,
        built_at=datetime(2026, 12, 15, 14, 7, 22, tzinfo=UTC),
    )
    return store, tmp


def run_mocked_benchmark() -> dict[str, Any]:
    """Compare old force-LLM Path A vs production template-first with FakeLLMClient."""
    from app.answer.llm import FakeLLMClient, TokenUsage
    from app.answer.service import _retrieve_for_intent, answer_question
    from app.config import Settings
    from app.gate.intent import classify
    from app.gate.schemes import match_schemes

    store, tmp = _build_mock_store()
    try:
        settings = Settings(
            llm_base_url="https://api.groq.com/openai/v1",
            llm_api_key="test-key",
            llm_model="openai/gpt-oss-120b",
        )
        # Usage mirrors the 10A Groq sample for the five measured IDs; GD10 is
        # a small extra Path C call under the current statements mapping.
        fake_usage = {
            "EF01": TokenUsage(231, 77, 308),
            "EF16": TokenUsage(256, 61, 317),
            "EB01": TokenUsage(254, 87, 341),
            "EB08": TokenUsage(540, 207, 747),
            "GD02": TokenUsage(234, 28, 262),
            "GD10": TokenUsage(200, 40, 240),
        }
        fake_sentences = {
            "EF01": [
                "HDFC Mid Cap Fund Direct Growth: the total expense ratio is 0.73%."
            ],
            "EF16": [
                "HDFC Large Cap Fund Direct Growth: the NAV is ₹1300.54 "
                "(as of 15-Dec-2026)."
            ],
            "EB01": ["The Scheme invests predominantly in mid-cap stocks."],
            "EB08": ["HDFC Bank 8.0%, ICICI Bank 6.0%."],
            "GD02": [
                "ELSS means Equity Linked Savings Scheme with a three-year lock-in."
            ],
            "GD10": [
                "AMFI hosts capital gains calculators on the Mutual Funds Sahi Hai site."
            ],
        }

        before_rows: list[dict[str, Any]] = []
        after_rows: list[dict[str, Any]] = []

        for case in SAMPLE:
            case_id = case["id"]
            schemes = match_schemes(case["question"], store.catalog)
            intent = classify(case["question"], schemes)
            if intent.name != "factual" or intent.target is None:
                row = {
                    "id": case_id,
                    "llm_called": False,
                    "reason": f"intent={intent.name}",
                    "latency_ms": 0.0,
                    "accurate": True,
                }
                before_rows.append({**row, "mode": "before"})
                after_rows.append({**row, "mode": "after"})
                continue

            llm_before = FakeLLMClient(
                sentences=fake_sentences[case_id],
                usage_per_call=fake_usage[case_id],
            )
            retrieval = _retrieve_for_intent(
                store,
                case["question"],
                target=intent.target,
                scheme_id=intent.scheme_id,
            )
            started = time.perf_counter()
            sentences = llm_before.generate_sentences(
                case["question"], retrieval, max_tokens=160
            )
            before_latency = (time.perf_counter() - started) * 1000
            before_text = " ".join(sentences)
            before_ok = (
                _contains_all(before_text, case["expected_contains"])
                if case["expected_contains"]
                else bool(sentences)
            )
            before_rows.append(
                {
                    "id": case_id,
                    "mode": "before",
                    "llm_called": True,
                    "latency_ms": round(before_latency, 3),
                    "usage": _usage_dict(llm_before.last_token_usage),
                    "accurate": before_ok,
                    "sentence_source": "model",
                }
            )

            llm_after = FakeLLMClient(
                sentences=fake_sentences[case_id],
                usage_per_call=fake_usage[case_id],
            )
            started = time.perf_counter()
            outcome = answer_question(
                case["question"], store, settings, llm=llm_after
            )
            after_latency = (time.perf_counter() - started) * 1000
            after_text = outcome.body.text
            after_ok = (
                _contains_all(after_text, case["expected_contains"])
                if case["expected_contains"]
                else outcome.body.type == "answer" and bool(outcome.body.sentences)
            )
            after_rows.append(
                {
                    "id": case_id,
                    "mode": "after",
                    "llm_called": len(llm_after.calls) > 0,
                    "latency_ms": round(after_latency, 3),
                    "usage": _usage_dict(outcome.token_usage),
                    "accurate": after_ok,
                    "sentence_source": outcome.sentence_source,
                }
            )

        return _summarize(before_rows, after_rows, mode="mocked")
    finally:
        tmp.cleanup()


def run_live_benchmark() -> dict[str, Any]:
    """Small live Groq sample against the production corpus (same six questions)."""
    from app.answer.guard import format_attribute_value, guard_sentences, template_sentence
    from app.answer.llm import GroqLLMClient
    from app.answer.prompt import completion_token_budget
    from app.answer.service import _retrieve_for_intent, answer_question
    from app.config import Settings
    from app.corpus.store import CorpusStore
    from app.gate.intent import classify
    from app.gate.schemes import match_schemes

    settings = Settings()
    if not settings.llm_configured:
        return {
            "mode": "live",
            "available": False,
            "reason": "LLM_BASE_URL, LLM_API_KEY, or LLM_MODEL is unset",
            "baseline_10a": BASELINE_10A,
        }

    store = CorpusStore.load(settings)
    client = GroqLLMClient.from_settings(settings)
    before_rows: list[dict[str, Any]] = []
    after_rows: list[dict[str, Any]] = []

    try:
        for case in SAMPLE:
            case_id = case["id"]
            question = case["question"]
            schemes = match_schemes(question, store.catalog)
            intent = classify(question, schemes)

            if intent.name != "factual" or intent.target is None:
                row = {
                    "id": case_id,
                    "llm_called": False,
                    "reason": f"intent={intent.name}",
                    "latency_ms": 0.0,
                    "accurate": True,
                }
                before_rows.append({**row, "mode": "before"})
                after_rows.append({**row, "mode": "after"})
                continue

            try:
                retrieval = _retrieve_for_intent(
                    store,
                    question,
                    target=intent.target,
                    scheme_id=intent.scheme_id,
                )
            except Exception as exc:  # noqa: BLE001
                row = {
                    "id": case_id,
                    "llm_called": False,
                    "reason": type(exc).__name__,
                    "latency_ms": 0.0,
                    "accurate": False,
                }
                before_rows.append({**row, "mode": "before"})
                after_rows.append({**row, "mode": "after"})
                continue

            needles = list(case["expected_contains"])
            if retrieval.attribute and retrieval.fact is not None:
                needles = [
                    format_attribute_value(retrieval.fact, retrieval.attribute)
                ]

            budget = completion_token_budget(
                retrieval.target, configured_max=client.max_tokens
            )
            started = time.perf_counter()
            sentences = client.generate_sentences(
                question, retrieval, max_tokens=budget
            )
            before_latency = (time.perf_counter() - started) * 1000
            before_usage = client.last_token_usage
            extra_texts: list[str] = []
            if retrieval.value is not None:
                extra_texts.append(str(retrieval.value))
            if retrieval.category is not None:
                extra_texts.append(retrieval.category)
            guarded = guard_sentences(
                sentences,
                citation_url=retrieval.source_url,
                expected_source_url=retrieval.source_url,
                fact=retrieval.fact,
                attribute=retrieval.attribute,
                passages=retrieval.passage_texts,
                extra_texts=extra_texts,
            )
            if guarded.ok and guarded.sentences:
                before_text = " ".join(guarded.sentences)
            elif retrieval.attribute and retrieval.fact is not None:
                before_text = template_sentence(
                    retrieval.fact, retrieval.attribute
                )
            else:
                before_text = ""
            before_rows.append(
                {
                    "id": case_id,
                    "mode": "before",
                    "llm_called": True,
                    "latency_ms": round(before_latency, 1),
                    "usage": _usage_dict(before_usage),
                    "accurate": bool(before_text)
                    and (not needles or _contains_all(before_text, needles)),
                    "sentence_source": "model",
                }
            )

            started = time.perf_counter()
            outcome = answer_question(question, store, settings, llm=client)
            after_latency = (time.perf_counter() - started) * 1000
            after_text = outcome.body.text
            # Count a call whenever Groq returned usage, even if the guard
            # fell through to unsupported (sentence_source is then None).
            after_called = (
                outcome.sentence_source == "model" or outcome.token_usage is not None
            )
            after_rows.append(
                {
                    "id": case_id,
                    "mode": "after",
                    "llm_called": after_called,
                    "latency_ms": round(after_latency, 1),
                    "usage": _usage_dict(outcome.token_usage),
                    "accurate": outcome.body.type == "answer"
                    and (not needles or _contains_all(after_text, needles)),
                    "sentence_source": outcome.sentence_source,
                }
            )
    finally:
        client.close()

    return _summarize(before_rows, after_rows, mode="live")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Call Groq on the production corpus (small six-question sample).",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help=f"Write JSON under {RESULTS_DIR}",
    )
    args = parser.parse_args(argv)

    report = run_live_benchmark() if args.live else run_mocked_benchmark()
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.write:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        name = "cost_benchmark_live.json" if args.live else "cost_benchmark_mocked.json"
        (RESULTS_DIR / name).write_text(text + "\n", encoding="utf-8")
    return 0 if report.get("available", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
