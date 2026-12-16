"""Phase 5: sentence / number / URL guards and fact-row templates."""

from __future__ import annotations

from datetime import date

import pytest

from app.answer.guard import (
    ATTRIBUTE_LABELS,
    extract_numbers,
    guard_sentences,
    number_guard,
    sentence_guard,
    template_sentence,
    url_guard,
)
from app.corpus.schema import FactRow


def _fact(**overrides: object) -> FactRow:
    base: dict[str, object] = {
        "scheme_id": "hdfc-mid-cap",
        "display_name": "HDFC Mid Cap Fund Direct Growth",
        "groww_url": "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
        "source_url": (
            "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
        ),
        "plan": "direct",
        "option": "growth",
        "category": "An open ended equity scheme predominantly investing in mid cap stocks.",
        "expense_ratio": "0.73%",
        "exit_load": (
            "1% if units are redeemed within 1 year from allotment. "
            "No exit load after 1 year."
        ),
        "min_sip_inr": 100,
        "min_lumpsum_inr": 100,
        "riskometer": "Very High",
        "benchmark": "NIFTY Midcap 150 Index (Total Returns Index)",
        "lock_in": "None",
        "objective": "The Scheme shall follow a predominantly mid-cap strategy.",

        "nav": "₹234.19",
        "nav_as_of": "14-Dec-2026",
        "aum": "₹109,847.79 Cr",
        "aum_as_of": None,
        "fund_managers": "Chirag Setalvad",
        "inception_date": "01-Jan-2013",
        "as_of": date(2026, 11, 30),
        "fetched_on": date(2026, 12, 15),
    }
    base.update(overrides)
    return FactRow.model_validate(base)


def test_extract_numbers_handles_percent_and_decimals():
    assert extract_numbers("TER is 0.73% and SIP is 100") == [0.73, 100]
    assert extract_numbers("1% equals 1.00%") == [1.0, 1.0]


def test_sentence_guard_keeps_up_to_three_and_drops_fourth():
    result = sentence_guard(
        [
            "One.",
            "Two.",
            "Three.",
            "Four should be dropped.",
        ]
    )
    assert result.ok
    assert result.sentences == ["One.", "Two.", "Three."]


def test_sentence_guard_splits_multi_sentence_item():
    result = sentence_guard(["First. Second still here."])
    assert result.ok
    assert result.sentences == ["First.", "Second still here."]


def test_sentence_guard_allows_decimal_in_single_sentence():
    result = sentence_guard(["The total expense ratio is 0.73%."])
    assert result.ok
    assert result.sentences == ["The total expense ratio is 0.73%."]


def test_sentence_guard_empty():
    assert not sentence_guard([]).ok
    assert not sentence_guard(["", "  "]).ok


def test_sentence_guard_rejects_empty_array_sentinel():
    """Models sometimes echo the empty-array instruction as the literal '[]'."""
    assert not sentence_guard(["[]"]).ok
    assert not sentence_guard(["[]", "  "]).ok
    assert sentence_guard(["[]", "The sector allocation is 23.72% Consumer Discretionary."]).ok


def test_url_guard_rejects_body_tokens_and_mismatched_citation():
    source = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
    assert not url_guard(
        "See https://example.com for more.",
        source,
        expected_source_url=source,
    ).ok
    assert not url_guard(
        "See www.example.org.",
        source,
        expected_source_url=source,
    ).ok
    assert not url_guard(
        "Visit funds.com today.",
        source,
        expected_source_url=source,
    ).ok
    assert not url_guard(
        "Clean sentence.",
        "https://investor.sebi.gov.in/elss.html",
        expected_source_url=source,
    ).ok
    assert url_guard("Clean sentence.", source, expected_source_url=source).ok


def test_number_guard_allows_fact_and_passage_numbers():
    fact = _fact()
    passage = "In respect of each purchase an Exit Load of 1.00% is payable."
    ok = number_guard(
        "Exit load is 1% within 1 year.",
        fact=fact,
        attribute="exit_load",
        passages=[passage],
    )
    assert ok.ok


def test_number_guard_rejects_other_scheme_figure():
    fact = _fact(expense_ratio="0.73%")
    result = number_guard(
        "The total expense ratio is 0.99%.",
        fact=fact,
        attribute="expense_ratio",
        passages=["0.73%"],
    )
    assert not result.ok
    assert result.reason == "number_not_in_source"


def test_number_guard_path_b_ignores_unrelated_fact_row_numbers():
    fact = _fact(expense_ratio="0.73%")
    passage = "Top holdings — ICICI Bank Ltd: 10.36%; HDFC Bank Ltd: 8.09%."
    leaked = number_guard(
        "Expense ratio is 0.73%.",
        fact=fact,
        attribute=None,
        passages=[passage],
    )
    assert not leaked.ok
    assert number_guard(
        "ICICI Bank Ltd is 10.36%.",
        fact=fact,
        attribute=None,
        passages=[passage],
    ).ok


def test_extract_numbers_currency_commas_and_unicode():
    assert extract_numbers("₹1,09,847.79") == [109847.79]
    assert extract_numbers("１００％") == [100.0]
    assert extract_numbers("Rs. 1,000") == [1000.0]


def test_guard_sentences_rejects_advice_and_unauthorized_url():
    source = _fact().source_url
    advice = guard_sentences(
        ["You should invest in this fund today."],
        citation_url=source,
        expected_source_url=source,
        passages=["The Scheme invests predominantly in mid-cap stocks."],
    )
    assert not advice.ok
    assert advice.reason == "advice_language"

    url = guard_sentences(
        ["More detail at https://phishing.example/nav."],
        citation_url=source,
        expected_source_url=source,
        passages=["NAV is published on the scheme page."],
    )
    assert not url.ok
    assert url.reason == "url_in_body"


def test_guard_sentences_happy_path():
    fact = _fact()
    source = fact.source_url
    result = guard_sentences(
        ["HDFC Mid Cap Fund Direct Growth: the total expense ratio is 0.73%."],
        citation_url=source,
        expected_source_url=source,
        fact=fact,
        attribute="expense_ratio",
        passages=["0.73%"],
    )
    assert result.ok


def test_template_sentence_exit_load_strips_redundant_prefix():
    fact = _fact(
        exit_load="Exit load of 1% if redeemed within 1 year",
    )
    text = template_sentence(fact, "exit_load")
    assert text == (
        "HDFC Mid Cap Fund Direct Growth: the exit load is "
        "1% if redeemed within 1 year."
    )
    assert "exit load is Exit load" not in text


def test_template_sentence_expense_ratio():
    fact = _fact()
    text = template_sentence(fact, "expense_ratio")
    assert text == (
        "HDFC Mid Cap Fund Direct Growth: the total expense ratio is 0.73%."
    )
    # Template itself must pass guards.
    guarded = guard_sentences(
        [text],
        citation_url=fact.source_url,
        expected_source_url=fact.source_url,
        fact=fact,
        attribute="expense_ratio",
    )
    assert guarded.ok


def test_template_sentence_min_sip_and_lock_in():
    fact = _fact()
    assert "₹100" in template_sentence(fact, "min_sip")
    assert template_sentence(fact, "lock_in").endswith("is None.")


def test_template_sentence_min_lumpsum_is_yes_no():
    text = template_sentence(_fact(), "min_lumpsum")
    assert text == "Yes. The minimum amount is ₹100."


def test_template_unknown_attribute():
    with pytest.raises(KeyError):
        template_sentence(_fact(), "holdings")


def test_template_sentence_nav():
    text = template_sentence(_fact(), "nav")
    assert "NAV" in text
    assert "₹234.19" in text
    assert "14-Dec-2026" in text


def test_template_sentence_category():
    text = template_sentence(_fact(), "category")
    assert "scheme category" in text
    assert "mid cap" in text.lower()


def test_all_canonical_attributes_have_labels():
    expected = {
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
        "category",
    }
    assert set(ATTRIBUTE_LABELS) == expected
