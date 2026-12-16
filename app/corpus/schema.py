"""Pydantic models for the scheme registry, facts, chunks, and corpus meta."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class SchemeRecord(BaseModel):
    id: str
    display_name: str
    groww_url: str
    source_url: str
    citation_label: str


class DocumentRecord(BaseModel):
    id: str
    url: str
    title: str


class FixedLink(BaseModel):
    id: str
    url: str
    title: str


class FactRow(BaseModel):
    scheme_id: str
    display_name: str
    groww_url: str
    source_url: str
    plan: Literal["direct"]
    option: Literal["growth"]
    category: str
    expense_ratio: str
    exit_load: str
    min_sip_inr: int
    min_lumpsum_inr: int | None
    riskometer: str
    benchmark: str
    # Stored as the string "None" when the page says NA / N/A / Not applicable.
    lock_in: str
    objective: str
    # Snapshot fields from the Groww scheme page (last ingest).
    nav: str
    nav_as_of: str | None = None
    aum: str
    aum_as_of: str | None = None
    fund_managers: str
    inception_date: str | None = None
    as_of: date
    fetched_on: date


class ChunkRecord(BaseModel):
    chunk_id: str
    scheme_id: str | None = None
    doc_id: str | None = None
    section: str
    source_url: str
    title: str
    text: str
    as_of: date
    embedding: list[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def _exactly_one_owner(self) -> ChunkRecord:
        has_scheme = self.scheme_id is not None
        has_doc = self.doc_id is not None
        if has_scheme == has_doc:
            raise ValueError("chunk must have exactly one of scheme_id or doc_id")
        return self


class CorpusMeta(BaseModel):
    built_at: datetime
    embedding_model: str | None = None
    fact_count: int
    chunk_count: int
    chroma_path: str | None = None
    chroma_collection: str | None = None
    # Optional audit fields written by `python -m app.corpus.refresh`.
    last_facts_refresh_at: datetime | None = None
    last_chunks_reindex_at: datetime | None = None
    last_refresh_mode: Literal["daily", "weekly"] | None = None
    refresh_skipped_embed: bool | None = None
