"""GET /api/meta — page copy sourced from the loaded corpus (no API key)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from app.answer.compose import AMC_NAME, DISCLAIMER, EXAMPLES, WELCOME
from app.corpus.store import CorpusStore

router = APIRouter(tags=["meta"])


class SchemeMeta(BaseModel):
    id: str
    name: str


class MetaResponse(BaseModel):
    amc: str
    disclaimer: str
    welcome: str
    examples: list[str]
    schemes: list[SchemeMeta]
    corpus_as_of: str = Field(description="ISO date of the latest fact-row as_of")


class HealthResponse(BaseModel):
    status: str
    corpus_loaded: bool


def _store(request: Request) -> CorpusStore:
    store = getattr(request.app.state, "store", None)
    if store is None:
        raise RuntimeError("corpus store is not loaded")
    return store


def build_meta_payload(store: CorpusStore) -> dict[str, Any]:
    return {
        "amc": AMC_NAME,
        "disclaimer": DISCLAIMER,
        "welcome": WELCOME,
        "examples": list(EXAMPLES),
        "schemes": [
            {"id": scheme.id, "name": scheme.display_name} for scheme in store.schemes
        ],
        "corpus_as_of": store.corpus_as_of.isoformat(),
    }


@router.get("/meta", response_model=MetaResponse)
def get_meta(request: Request) -> MetaResponse:
    return MetaResponse.model_validate(build_meta_payload(_store(request)))
