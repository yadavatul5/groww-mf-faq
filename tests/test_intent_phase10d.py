"""Phase 10D: paraphrase, plan/option, AMC, category, chrome, and gate priority."""

from __future__ import annotations

from pathlib import Path

from app.corpus.sources import load_sources
from app.gate.intent import classify
from app.gate.pii import find_pii
from app.gate.schemes import match_schemes

ROOT = Path(__file__).resolve().parents[1]
CATALOG = load_sources(ROOT / "data" / "sources.yaml")


def _classify(question: str):
    scheme_ids = match_schemes(question, CATALOG)
    return classify(question, scheme_ids), scheme_ids


def test_paraphrase_expense_how_costly():
    intent, schemes = _classify("How costly is HDFC Mid Cap Fund Direct Growth?")
    assert intent.name == "factual"
    assert intent.target == "expense_ratio"
    assert schemes == ["hdfc-mid-cap"]


def test_paraphrase_exit_load_redeem_and_penalty():
    intent, schemes = _classify(
        "What charge applies if I redeem the silver ETF within two weeks?"
    )
    assert intent.name == "factual"
    assert intent.target == "exit_load"
    assert schemes == ["hdfc-silver-etf-fof"]

    intent, _ = _classify("What is the exit penalty on HDFC Large Cap within a year?")
    assert intent.name == "factual"
    assert intent.target == "exit_load"


def test_paraphrase_min_sip_smallest_monthly():
    intent, schemes = _classify(
        "What is the smallest monthly investment for HDFC Large Cap?"
    )
    assert intent.name == "factual"
    assert intent.target == "min_sip"
    assert schemes == ["hdfc-large-cap"]


def test_paraphrase_fund_manager_who_runs():
    intent, schemes = _classify("Who runs the HDFC Small Cap fund?")
    assert intent.name == "factual"
    assert intent.target == "fund_managers"
    assert schemes == ["hdfc-small-cap"]


def test_paraphrase_inception_launched():
    intent, schemes = _classify("When was HDFC Multi Cap launched?")
    assert intent.name == "factual"
    assert intent.target == "inception_date"
    assert schemes == ["hdfc-multi-cap"]


def test_paraphrase_aum_how_big():
    intent, schemes = _classify("How big is the HDFC Mid Cap fund?")
    assert intent.name == "factual"
    assert intent.target == "aum"
    assert schemes == ["hdfc-mid-cap"]


def test_paraphrase_benchmark_which_index():
    intent, schemes = _classify("Which index does HDFC Large Cap track?")
    assert intent.name == "factual"
    assert intent.target == "benchmark"
    assert schemes == ["hdfc-large-cap"]


def test_paraphrase_lockup_nav_holdings_sector_objective():
    intent, _ = _classify("Is there any lockup period on HDFC Mid Cap?")
    assert intent.name == "factual" and intent.target == "lock_in"

    intent, _ = _classify("What is the price per unit of HDFC Small Cap today?")
    assert intent.name == "factual" and intent.target == "nav"

    intent, _ = _classify("Show the stocks inside HDFC Large Cap.")
    assert intent.name == "factual" and intent.target == "holdings"

    intent, _ = _classify("How is HDFC Multi Cap split across industries?")
    assert intent.name == "factual" and intent.target == "sector_allocation"

    intent, _ = _classify("What is HDFC Silver ETF FoF trying to achieve?")
    assert intent.name == "factual" and intent.target == "objective"


def test_scheme_category_maps_to_category_not_objective():
    intent, schemes = _classify("What is the scheme category of HDFC Small Cap?")
    assert intent.name == "factual"
    assert intent.target == "category"
    assert schemes == ["hdfc-small-cap"]


def test_how_risky_maps_to_riskometer():
    intent, schemes = _classify("How risky is HDFC Small Cap Fund?")
    assert intent.name == "factual"
    assert intent.target == "riskometer"
    assert schemes == ["hdfc-small-cap"]


def test_regular_plan_and_idcw_unsupported():
    intent, _ = _classify("What is the regular plan expense ratio of HDFC Mid Cap?")
    assert intent.name == "unsupported"
    assert intent.target is None

    intent, _ = _classify("What is the IDCW option NAV of HDFC Large Cap?")
    assert intent.name == "unsupported"
    assert intent.target is None


def test_foreign_amc_does_not_bind_hdfc_scheme():
    intent, schemes = _classify("What is the expense ratio of SBI Small Cap?")
    assert intent.name == "out_of_scope"
    assert schemes == []


def test_performance_performed_and_have_become():
    intent, _ = _classify("How has HDFC Large Cap performed?")
    assert intent.name == "performance"

    intent, _ = _classify("What would my mid cap SIP have become?")
    assert intent.name == "performance"


def test_related_articles_unsupported_no_statements_target():
    intent, schemes = _classify(
        "What related articles are listed for the capital gains statement?"
    )
    assert intent.name == "unsupported"
    assert intent.target is None
    assert schemes == []


def test_capital_gains_calculators_are_statements():
    intent, _ = _classify("Where can I find the capital gains calculators?")
    assert intent.name == "factual"
    assert intent.target == "statements"


def test_advisory_and_comparative_priority_preserved():
    intent, _ = _classify("Should I invest in HDFC Mid Cap for the returns?")
    assert intent.name == "advisory"

    intent, _ = _classify("Which fund is better Mid Cap or Small Cap?")
    assert intent.name == "comparative"


def test_ambiguous_attribute_without_scheme_still_asks_clarification():
    intent, schemes = _classify("What is the expense ratio?")
    assert intent.name == "ambiguous"
    assert schemes == []


def test_pii_still_blocks_before_classify_path():
    """Privacy gate runs before classify in the answer service; patterns still match."""
    assert find_pii("My PAN is ABCDE1234F — what is the TER of mid cap?")
    assert find_pii("Email user@example.com the NAV of large cap.")


def test_tracking_error_not_benchmark():
    intent, _ = _classify("What is the tracking error of HDFC Silver ETF FoF?")
    assert intent.name == "unsupported"
