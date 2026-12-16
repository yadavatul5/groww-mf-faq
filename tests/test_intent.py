"""Phase 4: ordered intent classification (architecture §6.6)."""

from __future__ import annotations

from pathlib import Path

from app.corpus.sources import load_sources
from app.gate.intent import classify
from app.gate.schemes import match_schemes

ROOT = Path(__file__).resolve().parents[1]
CATALOG = load_sources(ROOT / "data" / "sources.yaml")


def _classify(question: str):
    scheme_ids = match_schemes(question, CATALOG)
    return classify(question, scheme_ids), scheme_ids


def test_advisory_beats_performance_words():
    intent, _ = _classify("Should I invest in HDFC Mid Cap for the returns?")
    assert intent.name == "advisory"
    assert intent.target is None


def test_comparative():
    intent, _ = _classify("Which fund is better?")
    assert intent.name == "comparative"


def test_performance():
    intent, _ = _classify("What is the 3 year return of HDFC Mid Cap?")
    assert intent.name == "performance"


def test_out_of_scope_other_amc():
    intent, schemes = _classify("What is the expense ratio of SBI Small Cap?")
    assert intent.name == "out_of_scope"
    # Alias may still match small cap; out_of_scope wins first.
    assert "hdfc-small-cap" in schemes or schemes == []


def test_ambiguous_two_schemes():
    intent, schemes = _classify(
        "What is the expense ratio of HDFC Mid Cap and HDFC Small Cap?"
    )
    assert intent.name == "ambiguous"
    assert set(schemes) == {"hdfc-mid-cap", "hdfc-small-cap"}


def test_ambiguous_attribute_without_scheme():
    intent, schemes = _classify("What is the expense ratio?")
    assert intent.name == "ambiguous"
    assert schemes == []


def test_factual_elss_lock_in():
    intent, schemes = _classify("What is the ELSS lock-in period?")
    assert intent.name == "factual"
    assert intent.target == "elss_lock_in"
    assert intent.scheme_id is None
    assert schemes == []


def test_factual_scheme_lock_in_not_elss():
    intent, schemes = _classify("What is the lock-in of HDFC Mid Cap Fund?")
    assert intent.name == "factual"
    assert intent.target == "lock_in"
    assert intent.scheme_id == "hdfc-mid-cap"
    assert schemes == ["hdfc-mid-cap"]


def test_factual_expense_ratio():
    intent, _ = _classify(
        "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?"
    )
    assert intent.name == "factual"
    assert intent.target == "expense_ratio"
    assert intent.scheme_id == "hdfc-mid-cap"


def test_factual_statements():
    intent, _ = _classify("How do I download a capital gains statement?")
    assert intent.name == "factual"
    assert intent.target == "statements"


def test_fund_manager_without_scheme_is_ambiguous():
    intent, _ = _classify("Who is the fund manager?")
    assert intent.name == "ambiguous"


def test_factual_nav_and_fund_manager():
    intent, _ = _classify("What is the NAV of HDFC Mid Cap Fund?")
    assert intent.name == "factual"
    assert intent.target == "nav"
    assert intent.scheme_id == "hdfc-mid-cap"

    intent, _ = _classify("Who is the fund manager of HDFC Mid Cap?")
    assert intent.name == "factual"
    assert intent.target == "fund_managers"
    assert intent.scheme_id == "hdfc-mid-cap"


def test_factual_holdings():
    intent, _ = _classify("What are the top holdings of HDFC Large Cap?")
    assert intent.name == "factual"
    assert intent.target == "holdings"
    assert intent.scheme_id == "hdfc-large-cap"


def test_factual_min_amount_to_invest_small_cap():
    intent, schemes = _classify("Minimum amount to invest in small cap?")
    assert intent.name == "factual"
    assert intent.target == "min_sip"
    assert intent.scheme_id == "hdfc-small-cap"
    assert schemes == ["hdfc-small-cap"]


def test_factual_one_time_investment_small_cap():
    intent, schemes = _classify("is one time investement allowed in small cap?")
    assert intent.name == "factual"
    assert intent.target == "min_lumpsum"
    assert intent.scheme_id == "hdfc-small-cap"
    assert schemes == ["hdfc-small-cap"]


def test_sector_breakdown_of_holdings_prefers_sector():
    intent, _ = _classify(
        "can you give me a sector wise breakdown of top holdings of small cap?"
    )
    assert intent.name == "factual"
    assert intent.target == "sector_allocation"
    assert intent.scheme_id == "hdfc-small-cap"


def test_factual_stock_holdings_not_out_of_scope():
    """Bare 'stock' must not refuse scheme portfolio / holdings questions."""
    intent, schemes = _classify("Give me top 10 stock holdings for multi cap")
    assert intent.name == "factual"
    assert intent.target == "holdings"
    assert intent.scheme_id == "hdfc-multi-cap"
    assert schemes == ["hdfc-multi-cap"]


def test_out_of_scope_stock_price():
    intent, _ = _classify("What is the stock price of Reliance?")
    assert intent.name == "out_of_scope"
