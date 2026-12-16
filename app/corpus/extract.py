"""Parse Groww scheme HTML into fact rows and kept sections.

Primary path: ``__NEXT_DATA__`` → ``mfServerSideData``.
Fallback: labeled plain text (fixtures / thin pages).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import trafilatura
from bs4 import BeautifulSoup

from app.corpus.schema import FactRow, SchemeRecord

OBJECTIVE_MAX_CHARS = 600
HOLDINGS_TOP_N = 15

# Drop promotional / return chrome when splitting heading sections.
_SECTION_DENYLIST: tuple[str, ...] = (
    "return calculator",
    "return",
    "rank",
    "calculator",
    "tax",
    "peer comparison",
    "compare",
)

_KEEP_SECTION_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("expense_ratio", ("Expense ratio", "TER", "Total Expense Ratio")),
    ("exit_load", ("Exit Load", "Exit load")),
    ("min_sip", ("Min. for SIP", "Min SIP", "Minimum SIP")),
    ("riskometer", ("Riskometer", "Risk")),
    ("benchmark", ("Fund benchmark", "Benchmark")),
    ("lock_in", ("Lock-in", "Lock in")),
    ("nav", ("NAV", "Net Asset Value")),
    ("aum", ("Fund size (AUM)", "Fund size", "AUM")),
    ("fund_managers", ("Fund Manager", "Fund Managers")),
    ("inception_date", ("Launch date", "Inception", "Allotment date")),
    ("holdings", ("Holdings", "Top holdings", "Portfolio")),
    ("sector_allocation", ("Sector allocation", "Sector", "Sectors")),
    ("category", ()),
    ("objective", ("Investment Objective", "Objective")),
)

_REQUIRED_LABEL_GROUPS: tuple[tuple[str, ...], ...] = (
    ("expense ratio", "ter", "total expense ratio"),
    ("exit load",),
    ("min. for sip", "min sip", "minimum sip"),
    ("nav",),
    ("fund size", "aum"),
)

_SECTION_STOPS = frozenset(
    {
        "riskometer",
        "min sip",
        "minimum sip",
        "min. for sip",
        "ter",
        "total expense ratio",
        "expense ratio",
        "lock in",
        "lock-in",
        "nav",
        "aum",
        "fund size (aum)",
        "fund size",
        "benchmark",
        "fund benchmark",
        "exit load",
        "investment objective",
        "return calculator",
        "returns",
        "fund managers",
        "fund manager",
        "holdings",
        "downloads",
        "invest now",
    }
)

_MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_DATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"),
    re.compile(
        r"\b(\d{1,2})\s+(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
        r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
        r"Nov(?:ember)?|Dec(?:ember)?)\s+(\d{4})\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"),
    re.compile(
        r"\b(\d{1,2})-(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
        r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
        r"Nov(?:ember)?|Dec(?:ember)?)-(\d{4})\b",
        re.IGNORECASE,
    ),
)

_RUPEE_AMOUNT = re.compile(
    r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)
_NEXT_DATA_RE = re.compile(
    r'<script[^>]+id=["\']__NEXT_DATA__["\'][^>]*>(.*?)</script>',
    re.DOTALL | re.IGNORECASE,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


class PlanRejected(ValueError):
    """Raised when the page is not a Direct plan."""


class ExtractionError(ValueError):
    """Raised when a required fact label or value is missing."""


@dataclass(frozen=True)
class Section:
    """One kept scheme section after denylist filtering."""

    name: str
    heading: str
    text: str


def parse_groww_payload(html: str) -> dict[str, Any] | None:
    """Return ``mfServerSideData`` from Groww ``__NEXT_DATA__``, if present."""
    match = _NEXT_DATA_RE.search(html)
    if not match:
        return None
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    try:
        data = payload["props"]["pageProps"]["mfServerSideData"]
    except (KeyError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def html_to_text(html: str) -> str:
    """Extract main text via Trafilatura; fall back to BeautifulSoup."""
    extracted = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,
        favor_recall=True,
    )
    text = (extracted or "").strip()
    if text and _has_required_labels(text):
        return text

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return soup.get_text("\n", strip=True).strip()


def parse_as_of(text: str, fetched_on: date) -> date:
    """Return the latest parsed date in text, or fetched_on when none are present."""
    found = list(_iter_dates(text))
    return max(found) if found else fetched_on


def extract_fact_row(
    html: str,
    scheme: SchemeRecord,
    *,
    fetched_on: date | None = None,
) -> FactRow:
    """Parse a Direct-plan Groww scheme page into a FactRow."""
    fetched = fetched_on or date.today()
    payload = parse_groww_payload(html)
    if payload is not None:
        return _fact_row_from_groww(payload, scheme, fetched_on=fetched)

    text = html_to_text(html)
    _require_direct_plan(html, text)
    return _fact_row_from_text(text, scheme, fetched_on=fetched)


def kept_sections(html: str) -> list[Section]:
    """Return allowlisted scheme sections in canonical order."""
    payload = parse_groww_payload(html)
    if payload is not None:
        return _sections_from_groww(payload)

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    raw_sections = _split_heading_sections(soup)
    allowed = [
        section
        for section in raw_sections
        if not _is_denylisted_section(section["heading"], section["text"])
    ]
    by_heading = {_normalize_label(section["heading"]): section for section in allowed}

    kept: list[Section] = []
    for name, aliases in _KEEP_SECTION_SPECS:
        if name == "category":
            category = _extract_category_from_sections(allowed, html)
            if category:
                kept.append(Section(name=name, heading="Category", text=category))
            continue

        matched = _match_keep_section(by_heading, aliases)
        if matched is None:
            matched_text = _fallback_keep_text(name, html)
            if not matched_text:
                continue
            heading = aliases[0] if aliases else name
            kept.append(Section(name=name, heading=heading, text=matched_text))
            continue

        text = matched["text"].strip()
        if name == "objective":
            cleaned = _clean_objective(text)
            if not cleaned:
                continue
            text = cleaned
        elif name == "lock_in":
            text = _normalize_lock_in(_first_value_line(text) or text)
        elif name == "expense_ratio":
            ter = _extract_expense_ratio(f"{matched['heading']}\n{text}")
            if ter:
                text = ter
        elif name == "min_sip":
            amount = _extract_min_sip(f"{matched['heading']}\n{text}")
            text = f"₹{amount}" if amount is not None else text
        elif name in {"riskometer", "benchmark", "nav", "aum", "fund_managers", "inception_date"}:
            text = _first_value_line(text) or text
        elif name == "exit_load":
            text = " ".join(_lines(text))

        if text:
            kept.append(
                Section(name=name, heading=matched["heading"], text=text.strip())
            )
    return kept


def _fact_row_from_groww(
    data: dict[str, Any],
    scheme: SchemeRecord,
    *,
    fetched_on: date,
) -> FactRow:
    plan = str(data.get("plan_type") or "")
    if not re.search(r"\bdirect\b", plan, re.IGNORECASE):
        raise PlanRejected(f"scheme page is not a Direct plan (plan_type={plan!r})")

    expense = data.get("expense_ratio")
    if expense is not None and "%" not in str(expense):
        expense_ratio = f"{expense}%"
    else:
        expense_ratio = str(expense or "")
    exit_load = str(data.get("exit_load") or "").strip()
    min_sip = data.get("min_sip_investment")
    min_lumpsum = data.get("min_investment_amount")
    risk = None
    for row in data.get("return_stats") or []:
        if isinstance(row, dict) and row.get("risk"):
            risk = str(row["risk"]).strip()
            break
    risk = risk or str(data.get("nfo_risk") or "").strip()
    benchmark = str(data.get("benchmark_name") or data.get("benchmark") or "").strip()
    lock_in = _lock_in_from_payload(data.get("lock_in"))
    category = _category_from_payload(data)
    objective = _clean_objective(str(data.get("description") or ""))
    nav_value = data.get("nav")
    nav = _format_rupee(nav_value) if nav_value is not None else ""
    nav_as_of = str(data.get("nav_date") or "").strip() or None
    aum_value = data.get("aum")
    aum = _format_aum_cr(aum_value) if aum_value is not None else ""
    aum_as_of = None
    fund_managers = _managers_from_payload(data)
    inception = str(data.get("launch_date") or data.get("allotment_date") or "").strip() or None
    as_of = _parse_groww_date(nav_as_of) or _parse_groww_date(inception) or fetched_on

    missing = [
        name
        for name, value in (
            ("expense_ratio", expense_ratio),
            ("exit_load", exit_load),
            ("min_sip_inr", min_sip),
            ("riskometer", risk),
            ("benchmark", benchmark),
            ("lock_in", lock_in),
            ("category", category),
            ("objective", objective),
            ("nav", nav),
            ("aum", aum),
            ("fund_managers", fund_managers),
        )
        if value in (None, "")
    ]
    if missing:
        raise ExtractionError(
            f"missing required fact fields for {scheme.id}: {', '.join(missing)}"
        )

    return FactRow(
        scheme_id=scheme.id,
        display_name=scheme.display_name,
        groww_url=scheme.groww_url,
        source_url=scheme.source_url,
        plan="direct",
        option="growth",
        category=category,
        expense_ratio=expense_ratio,
        exit_load=exit_load,
        min_sip_inr=int(min_sip),
        min_lumpsum_inr=int(min_lumpsum) if min_lumpsum is not None else None,
        riskometer=risk,
        benchmark=benchmark,
        lock_in=lock_in,
        objective=objective,
        nav=nav,
        nav_as_of=nav_as_of,
        aum=aum,
        aum_as_of=aum_as_of,
        fund_managers=fund_managers,
        inception_date=inception,
        as_of=as_of,
        fetched_on=fetched_on,
    )


def _sections_from_groww(data: dict[str, Any]) -> list[Section]:
    fact_like = {
        "expense_ratio": (
            "Expense ratio",
            f"{data.get('expense_ratio')}%"
            if data.get("expense_ratio") is not None
            and "%" not in str(data.get("expense_ratio"))
            else str(data.get("expense_ratio") or ""),
        ),
        "exit_load": ("Exit load", str(data.get("exit_load") or "")),
        "min_sip": (
            "Min. for SIP",
            f"₹{int(data['min_sip_investment'])}"
            if data.get("min_sip_investment") is not None
            else "",
        ),
        "riskometer": (
            "Riskometer",
            next(
                (
                    str(row["risk"])
                    for row in (data.get("return_stats") or [])
                    if isinstance(row, dict) and row.get("risk")
                ),
                str(data.get("nfo_risk") or ""),
            ),
        ),
        "benchmark": (
            "Fund benchmark",
            str(data.get("benchmark_name") or data.get("benchmark") or ""),
        ),
        "lock_in": ("Lock-in", _lock_in_from_payload(data.get("lock_in"))),
        "nav": (
            "NAV",
            (
                f"{_format_rupee(data['nav'])}"
                + (f" as of {data.get('nav_date')}" if data.get("nav_date") else "")
            )
            if data.get("nav") is not None
            else "",
        ),
        "aum": (
            "Fund size (AUM)",
            _format_aum_cr(data["aum"]) if data.get("aum") is not None else "",
        ),
        "fund_managers": ("Fund managers", _managers_from_payload(data)),
        "inception_date": (
            "Launch date",
            str(data.get("launch_date") or data.get("allotment_date") or ""),
        ),
        "category": ("Category", _category_from_payload(data)),
        "objective": (
            "Investment objective",
            _clean_objective(str(data.get("description") or "")),
        ),
    }
    holdings_text = _holdings_text(data.get("holdings") or [])
    sectors_text = _sector_allocation_text(data.get("holdings") or [])

    sections: list[Section] = []
    for name, _aliases in _KEEP_SECTION_SPECS:
        if name == "holdings":
            if holdings_text:
                sections.append(Section(name=name, heading="Holdings", text=holdings_text))
            continue
        if name == "sector_allocation":
            if sectors_text:
                sections.append(
                    Section(name=name, heading="Sector allocation", text=sectors_text)
                )
            continue
        heading, text = fact_like.get(name, ("", ""))
        if text:
            sections.append(Section(name=name, heading=heading, text=text))
    return sections


def _fact_row_from_text(
    text: str,
    scheme: SchemeRecord,
    *,
    fetched_on: date,
) -> FactRow:
    expense_ratio = _extract_expense_ratio(text)
    exit_load = _extract_exit_load(text)
    min_sip_inr = _extract_min_sip(text)
    riskometer = _extract_riskometer(text)
    benchmark = _extract_benchmark(text)
    lock_in = _extract_lock_in(text)
    category = _extract_category(text)
    objective = _clean_objective(_extract_objective(text, category))
    min_lumpsum_inr = _extract_min_lumpsum(text)
    nav, nav_as_of = _extract_nav(text)
    aum, aum_as_of = _extract_aum(text)
    fund_managers = _extract_fund_managers(text)
    inception_date = _extract_inception(text)
    as_of = parse_as_of(text, fetched_on)

    missing = [
        name
        for name, value in (
            ("expense_ratio", expense_ratio),
            ("exit_load", exit_load),
            ("min_sip_inr", min_sip_inr),
            ("riskometer", riskometer),
            ("benchmark", benchmark),
            ("lock_in", lock_in),
            ("category", category),
            ("objective", objective),
            ("nav", nav),
            ("aum", aum),
            ("fund_managers", fund_managers),
        )
        if value in (None, "")
    ]
    if missing:
        raise ExtractionError(
            f"missing required fact fields for {scheme.id}: {', '.join(missing)}"
        )

    assert expense_ratio is not None
    assert exit_load is not None
    assert min_sip_inr is not None
    assert riskometer is not None
    assert benchmark is not None
    assert lock_in is not None
    assert category is not None
    assert objective is not None
    assert nav is not None
    assert aum is not None
    assert fund_managers is not None

    return FactRow(
        scheme_id=scheme.id,
        display_name=scheme.display_name,
        groww_url=scheme.groww_url,
        source_url=scheme.source_url,
        plan="direct",
        option="growth",
        category=category,
        expense_ratio=expense_ratio,
        exit_load=exit_load,
        min_sip_inr=min_sip_inr,
        min_lumpsum_inr=min_lumpsum_inr,
        riskometer=riskometer,
        benchmark=benchmark,
        lock_in=lock_in,
        objective=objective,
        nav=nav,
        nav_as_of=nav_as_of,
        aum=aum,
        aum_as_of=aum_as_of,
        fund_managers=fund_managers,
        inception_date=inception_date,
        as_of=as_of,
        fetched_on=fetched_on,
    )


def _has_required_labels(text: str) -> bool:
    lowered = text.lower()
    for aliases in _REQUIRED_LABEL_GROUPS:
        if not any(alias in lowered for alias in aliases):
            return False
    return True


def _require_direct_plan(html: str, text: str) -> None:
    plan_text = _plan_text(html, text)
    if not re.search(r"\bdirect\b", plan_text, re.IGNORECASE):
        raise PlanRejected("scheme page is not a Direct plan")


def _plan_text(html: str, text: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    parts: list[str] = []
    if soup.title and soup.title.string:
        parts.append(soup.title.string)
    meta = trafilatura.extract_metadata(html)
    if meta and meta.title:
        parts.append(meta.title)
    if meta and meta.description:
        parts.append(meta.description)
    for line in text.splitlines()[:80]:
        stripped = line.strip()
        if not stripped:
            continue
        lower = stripped.lower()
        if "direct" in lower or lower.startswith("plan"):
            parts.append(stripped)
    return "\n".join(parts)


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _normalize_label(line: str) -> str:
    return re.sub(r"\s+", " ", line.strip().lower().rstrip(":"))


def _is_section_stop(line: str) -> bool:
    return _normalize_label(line) in _SECTION_STOPS


def _find_label_index(lines: list[str], aliases: Iterable[str]) -> int | None:
    alias_set = {_normalize_label(a) for a in aliases}
    for idx, line in enumerate(lines):
        if _normalize_label(line) in alias_set:
            return idx
    for idx, line in enumerate(lines):
        for alias in alias_set:
            if _normalize_label(line).startswith(alias + ":"):
                return idx
    return None


def _value_after_label(
    lines: list[str],
    aliases: Iterable[str],
    *,
    skip_prefixes: tuple[str, ...] = (),
    max_lines: int = 12,
) -> str | None:
    idx = _find_label_index(lines, aliases)
    if idx is None:
        return None

    label_line = lines[idx]
    for alias in aliases:
        prefix = alias.lower().rstrip(":") + ":"
        if label_line.lower().startswith(prefix):
            inline = label_line.split(":", 1)[1].strip()
            if inline:
                return inline

    collected: list[str] = []
    for line in lines[idx + 1 : idx + 1 + max_lines]:
        norm = _normalize_label(line)
        if collected and _is_section_stop(line):
            break
        if any(norm.startswith(prefix) for prefix in skip_prefixes):
            continue
        if norm in {_normalize_label(a) for a in aliases}:
            continue
        collected.append(line)
        break
    return collected[0] if collected else None


def _section_after_label(
    lines: list[str],
    aliases: Iterable[str],
    *,
    skip_prefixes: tuple[str, ...] = (),
    max_lines: int = 20,
) -> str | None:
    idx = _find_label_index(lines, aliases)
    if idx is None:
        return None

    chunks: list[str] = []
    label_line = lines[idx]
    for alias in aliases:
        prefix = alias.lower().rstrip(":") + ":"
        if label_line.lower().startswith(prefix):
            inline = label_line.split(":", 1)[1].strip()
            if inline:
                chunks.append(inline)

    for line in lines[idx + 1 : idx + 1 + max_lines]:
        norm = _normalize_label(line)
        if chunks and _is_section_stop(line):
            break
        if any(norm.startswith(prefix) for prefix in skip_prefixes):
            continue
        if norm in {_normalize_label(a) for a in aliases}:
            continue
        chunks.append(line)
    text = " ".join(chunks).strip()
    return text or None


def _extract_expense_ratio(text: str) -> str | None:
    lines = _lines(text)
    aliases = ("Expense ratio", "TER", "Total Expense Ratio")
    value = _value_after_label(lines, aliases)
    if value:
        m = re.search(r"(\d+(?:\.\d+)?%?)", value)
        if m:
            raw = m.group(1)
            return raw if raw.endswith("%") else f"{raw}%"
    m = re.search(r"expense ratio\s+(\d+(?:\.\d+)?%?)", text, re.I)
    if m:
        raw = m.group(1)
        return raw if raw.endswith("%") else f"{raw}%"
    return None


def _extract_exit_load(text: str) -> str | None:
    m = re.search(r"(Exit load of[^.\n]+)", text, re.I)
    if m:
        return m.group(1).strip().rstrip(".")
    return _section_after_label(_lines(text), ("Exit Load", "Exit load"))


def _extract_min_sip(text: str) -> int | None:
    lines = _lines(text)
    value = _value_after_label(
        lines,
        ("Min. for SIP", "Min SIP", "Minimum SIP", "Minimum SIP Investment"),
    )
    if value:
        m = _RUPEE_AMOUNT.search(value) or re.search(r"(\d[\d,]*)", value)
        if m:
            return int(m.group(1).replace(",", ""))
    m = re.search(r"Minimum SIP Investment is set to\s*₹?\s*([\d,]+)", text, re.I)
    if m:
        return int(m.group(1).replace(",", ""))
    return None


def _extract_min_lumpsum(text: str) -> int | None:
    m = re.search(r"Minimum Lumpsum Investment is\s*₹?\s*([\d,]+)", text, re.I)
    if m:
        return int(m.group(1).replace(",", ""))
    value = _value_after_label(
        _lines(text),
        ("Min Lumpsum", "Minimum Lumpsum", "Minimum first investment"),
    )
    if value:
        m = _RUPEE_AMOUNT.search(value) or re.search(r"(\d[\d,]*)", value)
        if m:
            return int(m.group(1).replace(",", ""))
    return None


def _extract_riskometer(text: str) -> str | None:
    m = re.search(r"rated\s+([A-Za-z ]+?)\s+risk", text, re.I)
    if m:
        return m.group(1).strip()
    return _value_after_label(_lines(text), ("Riskometer", "Risk"))


def _extract_benchmark(text: str) -> str | None:
    value = _value_after_label(_lines(text), ("Fund benchmark", "Benchmark"))
    if value and "riskometer" not in value.lower():
        return value
    m = re.search(r"Fund benchmark\s+([^\n|]+)", text, re.I)
    return m.group(1).strip() if m else None


def _extract_lock_in(text: str) -> str | None:
    value = _value_after_label(_lines(text), ("Lock-in", "Lock in"))
    if value:
        return _normalize_lock_in(value)
    return "None"


def _extract_category(text: str) -> str | None:
    m = re.search(
        r"(An open[- ]ended[^.]+)",
        text,
        re.I,
    )
    if m:
        return m.group(1).strip()
    m = re.search(r"is a\s+([^.]+Mutual Fund Scheme)", text, re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"Category:\s*([^\n]+)", text, re.I)
    return m.group(1).strip() if m else "Equity scheme"


def _extract_objective(text: str, category: str | None) -> str | None:
    value = _section_after_label(_lines(text), ("Investment Objective", "Objective"))
    if value:
        return value
    m = re.search(r"The scheme seeks[^.]*\.", text, re.I)
    if m:
        return m.group(0).strip()
    return category


def _extract_nav(text: str) -> tuple[str | None, str | None]:
    m = re.search(
        r"NAV:\s*([^\n]+)\n\s*(₹\s*[\d,]+(?:\.\d+)?)",
        text,
    )
    if m:
        return m.group(2).replace(" ", ""), m.group(1).strip()
    m = re.search(
        r"Latest NAV as of\s+([^is]+?)\s+is\s*(₹\s*[\d,]+(?:\.\d+)?)",
        text,
        re.I,
    )
    if m:
        return m.group(2).replace(" ", ""), m.group(1).strip()
    m = re.search(r"\bNAV\b[^\n₹]*(₹\s*[\d,]+(?:\.\d+)?)", text, re.I)
    if m:
        return m.group(1).replace(" ", ""), None
    return None, None


def _extract_aum(text: str) -> tuple[str | None, str | None]:
    m = re.search(
        r"Fund size \(AUM\)\s*(₹\s*[\d,]+(?:\.\d+)?\s*Cr)",
        text,
        re.I,
    )
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip(), None
    m = re.search(
        r"Asset Under Management\(AUM\) of\s*(₹\s*[\d,]+(?:\.\d+)?\s*Cr)",
        text,
        re.I,
    )
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip(), None
    return None, None


def _extract_fund_managers(text: str) -> str | None:
    m = re.search(
        r"([A-Z][a-zA-Z .]+?)\s+is the Current Fund Manager",
        text,
    )
    if m:
        return m.group(1).strip()
    value = _value_after_label(_lines(text), ("Fund Manager", "Fund Managers"))
    return value


def _extract_inception(text: str) -> str | None:
    m = re.search(
        r"made available to investors on\s+(\d{1,2}\s+\w+\s+\d{4})",
        text,
        re.I,
    )
    if m:
        return m.group(1).strip()
    value = _value_after_label(
        _lines(text),
        ("Launch date", "Inception", "Inception date", "Allotment date"),
    )
    return value


def _clean_objective(text: str) -> str:
    sentences = [
        s.strip()
        for s in _SENTENCE_SPLIT.split(text)
        if s.strip() and "%" not in s and not re.search(r"\breturn", s, re.I)
    ]
    joined = " ".join(sentences).strip()
    if len(joined) > OBJECTIVE_MAX_CHARS:
        joined = joined[: OBJECTIVE_MAX_CHARS - 1].rstrip() + "…"
    return joined


def _normalize_lock_in(value: str) -> str:
    lowered = value.strip().lower()
    if lowered in {"na", "n/a", "none", "not applicable", "nil", "-"}:
        return "None"
    if "null" in lowered and "year" not in lowered:
        return "None"
    return value.strip()


def _first_value_line(text: str) -> str | None:
    for line in _lines(text):
        return line
    return None


def _first_benchmark_line(text: str) -> str | None:
    for line in _lines(text):
        if "riskometer" in line.lower():
            continue
        return line
    return None


def _iter_dates(text: str):
    for pattern in _DATE_PATTERNS:
        for match in pattern.finditer(text):
            groups = match.groups()
            try:
                if pattern.pattern.startswith(r"\b(\d{4})"):
                    yield date(int(groups[0]), int(groups[1]), int(groups[2]))
                elif "-" in match.group(0) and groups[1][:3].lower() in _MONTHS:
                    yield date(
                        int(groups[2]),
                        _MONTHS[groups[1][:3].lower()],
                        int(groups[0]),
                    )
                elif groups[1].isdigit():
                    yield date(int(groups[2]), int(groups[1]), int(groups[0]))
                else:
                    month = _MONTHS[groups[1][:3].lower()]
                    yield date(int(groups[2]), month, int(groups[0]))
            except (ValueError, KeyError):
                continue


def _parse_groww_date(value: str | None) -> date | None:
    if not value:
        return None
    for parsed in _iter_dates(value):
        return parsed
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def _format_rupee(value: object) -> str:
    number = float(value)
    return f"₹{number:.2f}"


def _format_aum_cr(value: object) -> str:
    number = float(value)
    # Groww stores AUM in crores already for scheme aum field.
    formatted = f"{number:,.2f}".rstrip("0").rstrip(".")
    return f"₹{formatted} Cr"


def _lock_in_from_payload(raw: object) -> str:
    if raw is None:
        return "None"
    if isinstance(raw, str):
        return _normalize_lock_in(raw)
    if isinstance(raw, dict):
        years = raw.get("years")
        months = raw.get("months")
        days = raw.get("days")
        if years in (None, 0) and months in (None, 0) and days in (None, 0):
            return "None"
        parts: list[str] = []
        if years:
            parts.append(f"{years} year" + ("s" if years != 1 else ""))
        if months:
            parts.append(f"{months} month" + ("s" if months != 1 else ""))
        if days:
            parts.append(f"{days} day" + ("s" if days != 1 else ""))
        return ", ".join(parts) if parts else "None"
    return "None"


def _category_from_payload(data: dict[str, Any]) -> str:
    category = str(data.get("category") or "").strip()
    sub = str(data.get("sub_category") or "").strip()
    if category and sub:
        return f"{category} — {sub}"
    return category or sub or "Mutual fund scheme"


def _managers_from_payload(data: dict[str, Any]) -> str:
    details = data.get("fund_manager_details") or []
    names: list[str] = []
    for row in details:
        if not isinstance(row, dict):
            continue
        name = str(row.get("person_name") or "").strip()
        if name and name not in names:
            names.append(name)
    if names:
        return ", ".join(names)
    return str(data.get("fund_manager") or "").strip()


def _holdings_text(holdings: list[Any]) -> str:
    rows: list[tuple[str, float]] = []
    for item in holdings:
        if not isinstance(item, dict):
            continue
        name = str(item.get("company_name") or "").strip()
        pct = item.get("corpus_per")
        if not name or pct is None:
            continue
        try:
            rows.append((name, float(pct)))
        except (TypeError, ValueError):
            continue
    rows.sort(key=lambda pair: pair[1], reverse=True)
    if not rows:
        return ""
    lines = [
        f"{name}: {pct:.2f}%"
        for name, pct in rows[:HOLDINGS_TOP_N]
    ]
    return "Top holdings — " + "; ".join(lines) + "."


def _sector_allocation_text(holdings: list[Any]) -> str:
    totals: dict[str, float] = defaultdict(float)
    for item in holdings:
        if not isinstance(item, dict):
            continue
        sector = str(item.get("sector_name") or "").strip() or "Unspecified"
        pct = item.get("corpus_per")
        if pct is None:
            continue
        try:
            totals[sector] += float(pct)
        except (TypeError, ValueError):
            continue
    if not totals:
        return ""
    ordered = sorted(totals.items(), key=lambda pair: pair[1], reverse=True)
    lines = [f"{sector}: {pct:.2f}%" for sector, pct in ordered[:12]]
    return "Sector allocation — " + "; ".join(lines) + "."


def _is_denylisted_section(heading: str, text: str) -> bool:
    first_line = next(iter(_lines(text)), "")
    return _matches_denylist(heading) or _matches_denylist(first_line)


def _matches_denylist(line: str) -> bool:
    norm = _normalize_label(line)
    for token in _SECTION_DENYLIST:
        if norm == token or norm.startswith(token + " "):
            return True
    return False


def _match_keep_section(
    by_heading: dict[str, dict[str, str]],
    aliases: tuple[str, ...],
) -> dict[str, str] | None:
    for alias in aliases:
        key = _normalize_label(alias)
        if key in by_heading:
            return by_heading[key]
    return None


def _fallback_keep_text(name: str, html: str) -> str | None:
    text = html_to_text(html)
    if name == "expense_ratio":
        return _extract_expense_ratio(text)
    if name == "exit_load":
        return _extract_exit_load(text)
    if name == "min_sip":
        amount = _extract_min_sip(text)
        return f"₹{amount}" if amount is not None else None
    if name == "riskometer":
        return _extract_riskometer(text)
    if name == "benchmark":
        return _extract_benchmark(text)
    if name == "lock_in":
        return _extract_lock_in(text)
    if name == "nav":
        nav, as_of = _extract_nav(text)
        if not nav:
            return None
        return f"{nav} as of {as_of}" if as_of else nav
    if name == "aum":
        aum, _ = _extract_aum(text)
        return aum
    if name == "fund_managers":
        return _extract_fund_managers(text)
    if name == "inception_date":
        return _extract_inception(text)
    if name == "objective":
        return _clean_objective(_extract_objective(text, None) or "")
    return None


def _extract_category_from_sections(
    sections: list[dict[str, str]],
    html: str,
) -> str | None:
    for section in sections:
        if "open ended" in section["text"].lower() or "open-ended" in section["text"].lower():
            return _extract_category(section["text"])
    return _extract_category(html_to_text(html))


def _split_heading_sections(soup: BeautifulSoup) -> list[dict[str, str]]:
    sections: list[dict[str, str]] = []
    headings = soup.find_all(["h1", "h2", "h3", "h4"])
    for heading in headings:
        title = heading.get_text(" ", strip=True)
        if not title:
            continue
        parts: list[str] = []
        for sibling in heading.next_siblings:
            if getattr(sibling, "name", None) in {"h1", "h2", "h3", "h4"}:
                break
            if hasattr(sibling, "get_text"):
                chunk = sibling.get_text("\n", strip=True)
                if chunk:
                    parts.append(chunk)
        sections.append({"heading": title, "text": "\n".join(parts)})
    return sections
