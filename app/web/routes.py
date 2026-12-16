"""Server-rendered FAQ page (architecture §11) — threaded conversation UI."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.api.meta import build_meta_payload
from app.config import Settings
from app.corpus.store import CorpusStore

WEB_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(WEB_DIR / "templates"))

router = APIRouter(tags=["web"])

# Short labels for compact “Try an example” chips (aligned with EXAMPLES order).
_EXAMPLE_SHORT_LABELS: tuple[str, ...] = (
    "Mid Cap expense ratio",
    "Small Cap NAV",
    "Large Cap holdings",
    "Multi Cap exit load",
    "Large Cap min SIP",
)
_EXAMPLE_TITLES: tuple[str, ...] = (
    "Expense ratio",
    "Latest NAV",
    "Top holdings",
    "Exit load",
    "Minimum SIP",
)
_EXAMPLE_HINTS: tuple[str, ...] = (
    "Mid Cap Direct",
    "Small Cap Direct",
    "Large Cap Direct",
    "Multi Cap Direct",
    "Large Cap Direct",
)
_EXAMPLE_ICONS: tuple[str, ...] = (
    "percent",
    "payments",
    "inventory_2",
    "lock_clock",
    "savings",
)


def _store(request: Request) -> CorpusStore:
    store = getattr(request.app.state, "store", None)
    if store is None:
        raise RuntimeError("corpus store is not loaded")
    return store


def _settings(request: Request) -> Settings:
    settings = getattr(request.app.state, "settings", None)
    if settings is None:
        return Settings()
    return settings


def _format_refresh_date(iso_date: str) -> str:
    """ISO ``YYYY-MM-DD`` → ``30 Nov 2026`` for the header refresh line."""
    try:
        parsed = date.fromisoformat(iso_date[:10])
    except ValueError:
        return iso_date
    return f"{parsed.day} {parsed.strftime('%b %Y')}"


@router.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    """Threaded FAQ page; copy seeded from the loaded corpus via /api/meta fields."""
    meta = build_meta_payload(_store(request))
    settings = _settings(request)
    examples = list(meta["examples"])
    example_cards = [
        {
            "question": question,
            "icon": _EXAMPLE_ICONS[i] if i < len(_EXAMPLE_ICONS) else "help",
            "title": _EXAMPLE_TITLES[i] if i < len(_EXAMPLE_TITLES) else question,
            "hint": _EXAMPLE_HINTS[i] if i < len(_EXAMPLE_HINTS) else "",
            "short": (
                _EXAMPLE_SHORT_LABELS[i]
                if i < len(_EXAMPLE_SHORT_LABELS)
                else question
            ),
        }
        for i, question in enumerate(examples)
    ]
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "amc": meta["amc"],
            "disclaimer": meta["disclaimer"],
            "welcome": meta["welcome"],
            "examples": examples,
            "example_cards": example_cards,
            "corpus_as_of": meta["corpus_as_of"],
            "corpus_as_of_label": _format_refresh_date(meta["corpus_as_of"]),
            "question_max_chars": settings.question_max_chars,
        },
    )
