from pathlib import Path

from app.corpus.sources import load_sources
from app.gate.schemes import match_schemes, normalize

ROOT = Path(__file__).resolve().parents[1]
CATALOG = load_sources(ROOT / "data" / "sources.yaml")


def test_normalize_hyphens_and_case():
    assert normalize("  HDFC Mid-Cap  Fund ") == "hdfc mid cap fund"


def test_mid_cap_selects_mid_not_multi():
    assert match_schemes("mid cap", CATALOG) == ["hdfc-mid-cap"]
    assert match_schemes("midcap", CATALOG) == ["hdfc-mid-cap"]
    assert "hdfc-multi-cap" not in match_schemes("mid cap", CATALOG)


def test_full_display_name_selects_mid_cap():
    q = "HDFC Mid Cap Fund Direct Growth"
    assert match_schemes(q, CATALOG) == ["hdfc-mid-cap"]


def test_hdfc_alone_selects_nothing():
    assert match_schemes("HDFC", CATALOG) == []
    assert match_schemes("hdfc mutual fund", CATALOG) == []


def test_two_schemes_return_both_ids():
    q = "Compare Mid Cap and Small Cap expense ratios"
    assert match_schemes(q, CATALOG) == ["hdfc-mid-cap", "hdfc-small-cap"]


def test_small_large_multi_silver_aliases():
    assert match_schemes("smallcap fund", CATALOG) == ["hdfc-small-cap"]
    assert match_schemes("large-cap", CATALOG) == ["hdfc-large-cap"]
    assert match_schemes("multi cap", CATALOG) == ["hdfc-multi-cap"]
    assert match_schemes("multicap", CATALOG) == ["hdfc-multi-cap"]
    assert match_schemes("silver ETF", CATALOG) == ["hdfc-silver-etf-fof"]


def test_mid_cap_does_not_select_multi_or_large():
    assert match_schemes("mid cap", CATALOG) == ["hdfc-mid-cap"]
    assert match_schemes("multi cap", CATALOG) == ["hdfc-multi-cap"]
    # Both phrases present → both ids (intent gate marks ambiguous later).
    assert match_schemes("mid cap and multi cap", CATALOG) == [
        "hdfc-mid-cap",
        "hdfc-multi-cap",
    ]


def test_foreign_amc_suppresses_category_aliases():
    assert match_schemes("SBI Small Cap", CATALOG) == []
    assert match_schemes("Axis Mid Cap expense ratio", CATALOG) == []
    # HDFC + foreign token still allows the HDFC alias.
    assert match_schemes("HDFC Small Cap vs SBI", CATALOG) == ["hdfc-small-cap"]
