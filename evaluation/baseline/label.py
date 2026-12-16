"""Freeze gold answers from the parquet corpus.

This module must not import the retrieval engine, the intent gate, or Chroma.
Chunk ids and fact strings come from ``facts.parquet`` and ``chunks.parquet``.
"""

from __future__ import annotations

from typing import Any

# Corpus sections observed in chunks.parquet. min_lumpsum has no section of its
# own; the published amount is the min_sip chunk text ("₹100"). The labeler
# accepts that section only after the fact amount is found in the chunk text.
FACT_FIELD: dict[str, str] = {
    "expense_ratio": "expense_ratio",
    "exit_load": "exit_load",
    "min_sip": "min_sip_inr",
    "min_lumpsum": "min_lumpsum_inr",
    "riskometer": "riskometer",
    "benchmark": "benchmark",
    "lock_in": "lock_in",
    "nav": "nav",
    "aum": "aum",
    "fund_managers": "fund_managers",
    "inception_date": "inception_date",
    "category": "category",
}

SECTION_FOR_TARGET: dict[str, str] = {
    "min_lumpsum": "min_sip",
}


class LabelError(Exception):
    """A spec could not be grounded in the parquet corpus."""


def _text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _contains(haystack: str, needle: str) -> bool:
    return needle.casefold() in haystack.casefold()


def _index_facts(facts: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_scheme: dict[str, dict[str, Any]] = {}
    for row in facts:
        scheme_id = _text(row.get("scheme_id"))
        if not scheme_id:
            raise LabelError("fact row missing scheme_id")
        if scheme_id in by_scheme:
            raise LabelError(f"duplicate fact row for {scheme_id}")
        by_scheme[scheme_id] = row
    return by_scheme


def _index_chunks(
    chunks: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    by_id: dict[str, dict[str, Any]] = {}
    by_scheme_section: dict[tuple[str, str], dict[str, Any]] = {}
    for row in chunks:
        chunk_id = _text(row.get("chunk_id"))
        if not chunk_id:
            raise LabelError("chunk row missing chunk_id")
        if chunk_id in by_id:
            raise LabelError(f"duplicate chunk_id {chunk_id}")
        by_id[chunk_id] = row
        scheme_id = _text(row.get("scheme_id"))
        section = _text(row.get("section"))
        if scheme_id:
            key = (scheme_id, section)
            if key in by_scheme_section:
                raise LabelError(f"duplicate section {section} for {scheme_id}")
            by_scheme_section[key] = row
    return by_id, by_scheme_section


def _fact_tokens(row: dict[str, Any], target: str) -> list[str]:
    field = FACT_FIELD[target]
    raw = row.get(field)
    if raw is None or _text(raw) == "":
        raise LabelError(f"missing fact field {field} for {row.get('scheme_id')}")
    if target == "nav":
        tokens = [_text(raw)]
        as_of = _text(row.get("nav_as_of"))
        if as_of:
            tokens.append(as_of)
        return tokens
    if target in {"min_sip", "min_lumpsum"}:
        return [str(int(raw))]
    return [_text(raw)]


def _expected_answer(row: dict[str, Any], target: str, tokens: list[str]) -> str:
    if target == "nav":
        as_of = _text(row.get("nav_as_of"))
        if as_of:
            return f"{tokens[0]} as of {as_of}"
        return tokens[0]
    if target in {"min_sip", "min_lumpsum"}:
        return f"₹{tokens[0]}"
    return tokens[0]


def _base_case(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": spec["id"],
        "category": spec["category"],
        "question": spec["question"],
        "expected_intent": spec["expected_intent"],
        "expected_target": spec.get("expected_target"),
        "expected_scheme_ids": list(spec.get("expected_scheme_ids") or []),
        "expected_path": spec["expected_path"],
        "relevant_chunk_ids": [],
        "expected_contains": [],
        "expected_passage": "",
        "answer_supported": bool(spec.get("answer_supported", False)),
        "retrieval_expected": bool(spec.get("retrieval_expected", False)),
        "provenance": "",
        "notes": spec.get("notes") or "",
        "groq_sample": bool(spec.get("groq_sample", False)),
        "topical_chunk_ids": list(spec.get("topical_chunk_ids") or []),
        "doc_id": spec.get("doc_id"),
    }


def label_cases(
    specs: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach fact strings and chunk ids. Raises LabelError on a bad spec."""
    fact_index = _index_facts(facts)
    chunk_index, section_index = _index_chunks(chunks)
    labeled: list[dict[str, Any]] = []
    seen: set[str] = set()

    for spec in specs:
        case_id = spec["id"]
        if case_id in seen:
            raise LabelError(f"duplicate case id {case_id}")
        seen.add(case_id)
        kind = spec["kind"]
        case = _base_case(spec)

        if kind == "fact":
            _label_fact(case, spec, fact_index, section_index)
        elif kind == "section":
            _label_section(case, spec, section_index)
        elif kind == "general":
            _label_general(case, spec, chunk_index)
        elif kind == "none":
            case["provenance"] = "no corpus chunk should be retrieved"
            case["retrieval_expected"] = False
            case["answer_supported"] = False
            if case["relevant_chunk_ids"]:
                raise LabelError(f"{case_id}: none-path cases must not name chunks")
        else:
            raise LabelError(f"{case_id}: unknown kind {kind!r}")

        for topical_id in case["topical_chunk_ids"]:
            if topical_id not in chunk_index:
                raise LabelError(f"{case_id}: unknown topical chunk {topical_id}")
        labeled.append(case)

    return labeled


def _label_fact(
    case: dict[str, Any],
    spec: dict[str, Any],
    fact_index: dict[str, dict[str, Any]],
    section_index: dict[tuple[str, str], dict[str, Any]],
) -> None:
    target = spec["expected_target"]
    scheme_id = spec["gold_scheme_id"]
    if target not in FACT_FIELD:
        raise LabelError(f"{case['id']}: no fact field for target {target}")
    try:
        row = fact_index[scheme_id]
    except KeyError as exc:
        raise LabelError(f"{case['id']}: unknown scheme {scheme_id}") from exc
    section = SECTION_FOR_TARGET.get(target, target)
    try:
        chunk = section_index[(scheme_id, section)]
    except KeyError as exc:
        raise LabelError(f"{case['id']}: no chunk for {(scheme_id, section)}") from exc
    tokens = _fact_tokens(row, target)
    chunk_text = _text(chunk.get("text"))
    missing = [token for token in tokens if not _contains(chunk_text, token)]
    if missing:
        raise LabelError(
            f"{case['id']}: chunk {chunk['chunk_id']} text does not contain {missing}"
        )
    case["relevant_chunk_ids"] = [chunk["chunk_id"]]
    case["expected_contains"] = tokens
    case["expected_passage"] = chunk_text
    case["answer_supported"] = True
    case["retrieval_expected"] = True
    case["provenance"] = (
        f"facts.parquet {scheme_id}.{FACT_FIELD[target]} "
        f"cross-checked against chunks.parquet {chunk['chunk_id']}"
    )


def _label_section(
    case: dict[str, Any],
    spec: dict[str, Any],
    section_index: dict[tuple[str, str], dict[str, Any]],
) -> None:
    scheme_id = spec["gold_scheme_id"]
    section = spec["gold_section"]
    try:
        chunk = section_index[(scheme_id, section)]
    except KeyError as exc:
        raise LabelError(f"{case['id']}: no chunk for {(scheme_id, section)}") from exc
    chunk_text = _text(chunk.get("text"))
    if not chunk_text:
        raise LabelError(f"{case['id']}: empty chunk {chunk['chunk_id']}")
    case["relevant_chunk_ids"] = [chunk["chunk_id"]]
    case["expected_contains"] = [chunk_text[:80]]
    case["expected_passage"] = chunk_text
    case["answer_supported"] = True
    case["retrieval_expected"] = True
    case["provenance"] = f"chunks.parquet {chunk['chunk_id']} section={section}"


def _label_general(
    case: dict[str, Any],
    spec: dict[str, Any],
    chunk_index: dict[str, dict[str, Any]],
) -> None:
    doc_id = spec["doc_id"]
    texts: list[str] = []
    for chunk_id in spec.get("relevant_chunk_ids") or []:
        try:
            chunk = chunk_index[chunk_id]
        except KeyError as exc:
            raise LabelError(f"{case['id']}: unknown chunk {chunk_id}") from exc
        if _text(chunk.get("doc_id")) != doc_id:
            raise LabelError(
                f"{case['id']}: {chunk_id} doc_id is {chunk.get('doc_id')!r}, expected {doc_id!r}"
            )
        texts.append(_text(chunk.get("text")))
    case["relevant_chunk_ids"] = list(spec.get("relevant_chunk_ids") or [])
    case["expected_passage"] = "\n".join(texts)
    # Heading-only general chunks do not contain a substantive answer.
    # Ranking gold is the section id list; expected_contains stays empty so a
    # heading echo is not treated as an answer.
    case["expected_contains"] = []
    case["answer_supported"] = False
    case["retrieval_expected"] = bool(case["relevant_chunk_ids"])
    case["provenance"] = (
        f"chunks.parquet doc_id={doc_id} section labels read from stored heading text; "
        "answer_supported is false because those chunks are headings only"
    )
