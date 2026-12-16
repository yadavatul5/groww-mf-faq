"""FastAPI entrypoint: load facts + Chroma at startup; refuse to serve if missing."""

from __future__ import annotations

import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.staticfiles import StaticFiles

from app.answer.llm import LLMClient
from app.api import ask as ask_api
from app.api import meta as meta_api
from app.api.meta import HealthResponse
from app.api.rate_limit import InMemoryRateLimiter
from app.config import Settings
from app.corpus.embed import Embedder
from app.corpus.store import CorpusInvalidError, CorpusMissingError, CorpusStore
from app.web import routes as web_routes

_STATIC_DIR = Path(__file__).resolve().parent / "web" / "static"


def create_app(
    *,
    settings: Settings | None = None,
    store: CorpusStore | None = None,
    embedder: Embedder | None = None,
    llm: LLMClient | None = None,
) -> FastAPI:
    """Build the app.

    Production: omit ``store`` so lifespan loads from ``settings`` (or env).
    Tests: pass a pre-built ``store`` (and usually a ``FakeEmbedder`` / ``FakeLLMClient``)
    to skip FastEmbed download and network LLM calls.
    """
    resolved_settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = resolved_settings
        app.state.llm = llm
        app.state.ask_rate_limiter = InMemoryRateLimiter(
            max_requests=resolved_settings.rate_limit_ask_max_requests,
            window_seconds=resolved_settings.rate_limit_ask_window_seconds,
        )
        if store is not None:
            app.state.store = store
        else:
            try:
                app.state.store = CorpusStore.load(
                    resolved_settings,
                    embedder=embedder,
                )
            except (CorpusMissingError, CorpusInvalidError) as exc:
                print(str(exc), file=sys.stderr)
                raise
        yield

    app = FastAPI(
        title="Groww MF FAQ",
        version="0.1.0",
        lifespan=lifespan,
    )

    api = APIRouter(prefix="/api")
    api.include_router(meta_api.router)
    api.include_router(ask_api.router)
    app.include_router(api)
    app.include_router(web_routes.router)
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        loaded = getattr(request.app.state, "store", None) is not None
        return HealthResponse(status="ok", corpus_loaded=loaded)

    return app


# Uvicorn target: ``uvicorn app.main:app``
app = create_app()


def get_store(request: Request) -> CorpusStore:
    """Helper for routers to read the loaded store."""
    store_obj: Any = getattr(request.app.state, "store", None)
    if store_obj is None:
        raise RuntimeError("corpus store is not loaded")
    return store_obj
