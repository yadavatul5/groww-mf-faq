from datetime import date
from pathlib import Path

import pytest

from app.corpus.extract import (
    ExtractionError,
    PlanRejected,
    extract_fact_row,
    html_to_text,
    kept_sections,
    parse_as_of,
)
from app.corpus.sources import load_sources

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
SCHEMES = FIXTURES / "schemes"
DOCUMENTS = FIXTURES / "documents"
CATALOG = load_sources(ROOT / "data" / "sources.yaml")
SCHEMES_BY_ID = {scheme.id: scheme for scheme in CATALOG.schemes}

DIRECT_FIXTURES = {
    "hdfc-mid-cap": SCHEMES / "hdfc-mid-cap-direct.html",
    "hdfc-small-cap": SCHEMES / "hdfc-small-cap-direct.html",
    "hdfc-large-cap": SCHEMES / "hdfc-large-cap-direct.html",
    "hdfc-silver-etf-fof": SCHEMES / "hdfc-silver-etf-fof-direct.html",
    "hdfc-multi-cap": SCHEMES / "hdfc-multi-cap-direct.html",
}

FETCHED_ON = date(2026, 12, 15)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize("scheme_id,path", sorted(DIRECT_FIXTURES.items()))
def test_direct_fixture_extracts_required_fields(scheme_id: str, path: Path):
    row = extract_fact_row(
        _read(path),
        SCHEMES_BY_ID[scheme_id],
        fetched_on=FETCHED_ON,
    )
    assert row.scheme_id == scheme_id
    assert row.plan == "direct"
    assert row.option == "growth"
    assert row.expense_ratio
    assert row.exit_load
    assert row.min_sip_inr > 0
    assert row.riskometer
    assert row.benchmark
    assert row.lock_in == "None"
    assert row.min_lumpsum_inr is None or row.min_lumpsum_inr > 0
    assert row.category
    assert row.objective
    assert row.nav
    assert row.aum
    assert row.fund_managers
    assert "%" not in row.objective
    assert "return" not in row.objective.lower()


def test_silver_exit_load_contains_15_days():
    row = extract_fact_row(
        _read(DIRECT_FIXTURES["hdfc-silver-etf-fof"]),
        SCHEMES_BY_ID["hdfc-silver-etf-fof"],
        fetched_on=FETCHED_ON,
    )
    assert "15" in row.exit_load


def test_mid_cap_exit_load_contains_1_year():
    row = extract_fact_row(
        _read(DIRECT_FIXTURES["hdfc-mid-cap"]),
        SCHEMES_BY_ID["hdfc-mid-cap"],
        fetched_on=FETCHED_ON,
    )
    assert "1 year" in row.exit_load.lower()


def test_regular_plan_raises_plan_rejected():
    with pytest.raises(PlanRejected):
        extract_fact_row(
            _read(SCHEMES / "hdfc-mid-cap-regular.html"),
            SCHEMES_BY_ID["hdfc-mid-cap"],
            fetched_on=FETCHED_ON,
        )


def test_missing_expense_ratio_raises():
    with pytest.raises(ExtractionError, match="expense_ratio"):
        extract_fact_row(
            _read(SCHEMES / "hdfc-mid-cap-missing-expense.html"),
            SCHEMES_BY_ID["hdfc-mid-cap"],
            fetched_on=FETCHED_ON,
        )


def test_objective_strips_percent_and_return_sentences():
    row = extract_fact_row(
        _read(SCHEMES / "hdfc-mid-cap-noisy-direct.html"),
        SCHEMES_BY_ID["hdfc-mid-cap"],
        fetched_on=FETCHED_ON,
    )
    assert "19.88" not in row.objective
    assert "%" not in row.objective
    assert "return" not in row.objective.lower()
    assert "Mid cap strategy" in row.objective


def test_as_of_uses_nav_date_from_groww_payload():
    row = extract_fact_row(
        _read(DIRECT_FIXTURES["hdfc-mid-cap"]),
        SCHEMES_BY_ID["hdfc-mid-cap"],
        fetched_on=FETCHED_ON,
    )
    assert row.as_of == date(2026, 12, 14)
    assert row.nav_as_of == "14-Dec-2026"
    assert row.fetched_on == FETCHED_ON


def test_parse_as_of_accepts_supported_formats_and_picks_latest():
    text = "Published 25/11/2026 and updated 30 Nov 2026; ISO 2026-11-28."
    assert parse_as_of(text, FETCHED_ON) == date(2026, 11, 30)
    assert parse_as_of("As on 30 November 2026", FETCHED_ON) == date(2026, 11, 30)
    assert parse_as_of("no dates here", FETCHED_ON) == FETCHED_ON


def test_html_to_text_reads_scheme_and_document_fixtures():
    mid = html_to_text(_read(DIRECT_FIXTURES["hdfc-mid-cap"]))
    assert "Direct" in mid
    assert "HDFC Mid Cap" in mid

    elss = html_to_text(_read(DOCUMENTS / "elss-lock-in.html"))
    assert "three years" in elss.lower()

    amfi = html_to_text(_read(DOCUMENTS / "capital-gains-statement.html"))
    assert "capital gains" in amfi.lower()


def test_kept_sections_order_and_names_on_direct_fixture():
    sections = kept_sections(_read(DIRECT_FIXTURES["hdfc-mid-cap"]))
    names = [section.name for section in sections]
    assert names == [
        "expense_ratio",
        "exit_load",
        "min_sip",
        "riskometer",
        "benchmark",
        "lock_in",
        "nav",
        "aum",
        "fund_managers",
        "inception_date",
        "holdings",
        "sector_allocation",
        "category",
        "objective",
    ]
    by_name = {section.name: section for section in sections}
    assert by_name["expense_ratio"].text
    assert "1 year" in by_name["exit_load"].text.lower()
    assert by_name["lock_in"].text == "None"
    assert "₹" in by_name["nav"].text
    assert "Top holdings" in by_name["holdings"].text
    assert "Sector allocation" in by_name["sector_allocation"].text


def test_noisy_direct_fixture_keeps_facts_and_strips_return_from_objective():
    html = _read(SCHEMES / "hdfc-mid-cap-noisy-direct.html")
    sections = kept_sections(html)
    by_name = {section.name: section for section in sections}
    assert "nav" in by_name
    assert "holdings" in by_name
    assert "fund_managers" in by_name
    assert "19.88" not in by_name["objective"].text
    assert "%" not in by_name["objective"].text
    assert "return" not in by_name["objective"].text.lower()
