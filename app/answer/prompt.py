"""Compact system prompt and source payload for the factual LLM path.

Token budget notes (Groq ``openai/gpt-oss-120b``: 8K TPM / 200K TPD):
- System text stays short and static (cache-friendly across calls).
- Passages are truncated; attribute calls send value + one short passage.
- Completion ``max_tokens`` is chosen per target in ``completion_token_budget``.
- The Groq client sets ``reasoning_effort=low`` for gpt-oss, but hidden
  reasoning still often uses ~150–250 tokens before any JSON — holdings /
  long lists need a higher soft cap than short attribute answers.
"""

from __future__ import annotations

import json
from typing import Any

from app.answer.retrieve import RetrievalResult

# Keep under ~120 tokens; identical for every call so providers can cache it.
SYSTEM_PROMPT = (
    "Facts-only mutual fund FAQ. Answer only from SOURCE. "
    'Return JSON {"sentences":["..."]} with 1-3 short sentences. '
    "Each array item must be exactly one sentence. "
    "Copy figures as digits from SOURCE only. "
    'If SOURCE lacks the answer, return {"sentences":[]} '
    "(an empty array — never the characters [] as a sentence). "
    "No advice, comparisons, returns estimates, URLs, citations, or footers."
)

REPAIR_SYSTEM = (
    "Fix the previous reply into valid JSON only: "
    '{"sentences":["..."]} with 0-3 strings. No other keys or prose.'
)

# Soft caps so one call stays well under the 8K tokens/minute budget.
_MAX_PASSAGE_CHARS = 500
_MAX_TOTAL_PASSAGE_CHARS = 1_000
_MAX_VALUE_CHARS = 400
_MAX_QUESTION_CHARS = 500


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split()).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _passages_for_prompt(retrieval: RetrievalResult) -> list[str]:
    """Truncate passages; stop once the total char budget is spent."""
    out: list[str] = []
    used = 0
    for raw in retrieval.passage_texts:
        remaining = _MAX_TOTAL_PASSAGE_CHARS - used
        if remaining <= 0:
            break
        clipped = _clip(raw, min(_MAX_PASSAGE_CHARS, remaining))
        if not clipped:
            continue
        out.append(clipped)
        used += len(clipped)
    return out


def build_source_payload(retrieval: RetrievalResult) -> dict[str, Any]:
    """Compact SOURCE object for the user message (architecture §6.8)."""
    source: dict[str, Any] = {}

    if retrieval.scheme_id and retrieval.fact is not None:
        source["scheme"] = retrieval.fact.display_name

    if retrieval.attribute:
        source["attribute"] = retrieval.attribute
    elif retrieval.target in {"objective", "holdings", "sector_allocation"}:
        source["attribute"] = retrieval.target
    elif retrieval.doc_id:
        source["document"] = retrieval.doc_id

    if retrieval.attribute == "min_lumpsum":
        source["answer_form"] = "Start with Yes or No, then the published minimum amount."

    value: str | None = None
    if retrieval.value is not None:
        value = _clip(str(retrieval.value), _MAX_VALUE_CHARS)
    elif retrieval.category is not None:
        value = _clip(retrieval.category, _MAX_VALUE_CHARS)

    passages = _passages_for_prompt(retrieval)
    # Holdings/sector put the same chunk in value and passage — send once.
    if value is not None and not (len(passages) == 1 and passages[0] == value):
        source["value"] = value

    if len(passages) == 1:
        source["passage"] = passages[0]
    elif passages:
        source["passages"] = passages
    elif value is not None:
        source["value"] = value

    return source


def build_user_payload(question: str, retrieval: RetrievalResult) -> dict[str, Any]:
    return {
        "question": _clip(question.strip(), _MAX_QUESTION_CHARS),
        "source": build_source_payload(retrieval),
    }


def build_messages(question: str, retrieval: RetrievalResult) -> list[dict[str, str]]:
    """Chat messages for the primary completion call."""
    payload = build_user_payload(question, retrieval)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
    ]


def build_repair_messages(
    question: str,
    retrieval: RetrievalResult,
    *,
    bad_content: str,
    parse_error: str,
) -> list[dict[str, str]]:
    """One follow-up repair call; reuses the compact source, not a long dump."""
    primary = build_messages(question, retrieval)
    return [
        primary[0],
        primary[1],
        {"role": "assistant", "content": _clip(bad_content, 800)},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "error": _clip(parse_error, 200),
                    "instruction": REPAIR_SYSTEM,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        },
    ]


def completion_token_budget(target: str, *, configured_max: int) -> int:
    """Adaptive completion cap: leave room for gpt-oss hidden reasoning."""
    if target in {
        "expense_ratio",
        "exit_load",
        "min_sip",
        "min_lumpsum",
        "riskometer",
        "benchmark",
        "lock_in",
        "nav",
        "aum",
        "fund_managers",
        "inception_date",
    }:
        soft = 160
    elif target == "objective":
        soft = 320
    elif target in {"holdings", "sector_allocation"}:
        # Long lists + ~200 reasoning tokens before valid JSON closes.
        soft = 512
    else:
        soft = 400
    return max(64, min(configured_max, soft))
