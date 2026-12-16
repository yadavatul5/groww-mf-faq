from pathlib import Path

import pytest
import yaml

from app.corpus.sources import SourcesError, load_sources

ROOT = Path(__file__).resolve().parents[1]
SOURCES_PATH = ROOT / "data" / "sources.yaml"


def test_committed_yaml_loads():
    catalog = load_sources(SOURCES_PATH)
    assert len(catalog.schemes) == 5
    assert {s.id for s in catalog.schemes} == {
        "hdfc-mid-cap",
        "hdfc-small-cap",
        "hdfc-large-cap",
        "hdfc-silver-etf-fof",
        "hdfc-multi-cap",
    }
    assert len(catalog.documents) + len(catalog.fixed_links) == 3
    assert {d.id for d in catalog.documents} == {
        "elss-lock-in",
        "capital-gains-statement",
    }
    assert {f.id for f in catalog.fixed_links} == {"refusal-education"}

    urls = catalog.citation_urls()
    # five Groww scheme pages + two docs + one fixed link
    assert len(urls) == 8
    for scheme in catalog.schemes:
        assert "groww.in" in scheme.groww_url
        assert scheme.source_url == scheme.groww_url
        assert scheme.source_url in urls


def _write_sources(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "sources.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _base_payload() -> dict:
    return yaml.safe_load(SOURCES_PATH.read_text(encoding="utf-8"))


def test_amc_source_url_fails(tmp_path):
    data = _base_payload()
    data["schemes"][0]["source_url"] = (
        "https://www.hdfcfund.com/explore/mutual-funds/hdfc-mid-cap-fund/direct"
    )
    path = _write_sources(tmp_path, data)
    with pytest.raises(SourcesError, match="groww.in"):
        load_sources(path)


def test_source_url_must_match_groww_url(tmp_path):
    data = _base_payload()
    data["schemes"][0]["source_url"] = (
        "https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth"
    )
    path = _write_sources(tmp_path, data)
    with pytest.raises(SourcesError, match="must match groww_url"):
        load_sources(path)


def test_missing_source_url_fails(tmp_path):
    data = _base_payload()
    data["schemes"][0]["source_url"] = ""
    path = _write_sources(tmp_path, data)
    with pytest.raises(SourcesError):
        load_sources(path)


def test_valueresearch_host_fails(tmp_path):
    data = _base_payload()
    data["schemes"][0]["source_url"] = (
        "https://www.valueresearchonline.com/funds/example/"
    )
    data["schemes"][0]["groww_url"] = (
        "https://www.valueresearchonline.com/funds/example/"
    )
    path = _write_sources(tmp_path, data)
    with pytest.raises(SourcesError, match="groww.in"):
        load_sources(path)


def test_groww_document_url_fails(tmp_path):
    data = _base_payload()
    data["documents"][0]["url"] = "https://groww.in/mutual-funds/elss"
    path = _write_sources(tmp_path, data)
    with pytest.raises(SourcesError, match="groww.in"):
        load_sources(path)
