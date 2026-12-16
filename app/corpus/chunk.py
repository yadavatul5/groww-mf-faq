"""Phase 2D: turn kept scheme sections and general articles into chunk drafts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from bs4 import BeautifulSoup, Tag

from app.corpus.extract import Section
from app.corpus.schema import DocumentRecord, SchemeRecord

CHUNK_MIN_CHARS = 400
CHUNK_MAX_CHARS = 1_200

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_NON_SLUG = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class ChunkDraft:
    """Chunk ready for Parquet; embeddings stay empty until Phase 6."""

    chunk_id: str
    scheme_id: str | None
    doc_id: str | None
    section: str
    source_url: str
    title: str
    text: str
    as_of: date
    embedding: list[float] = field(default_factory=list)


def scheme_chunks_from_sections(
    sections: list[Section],
    scheme: SchemeRecord,
    *,
    as_of: date,
) -> list[ChunkDraft]:
    """One kept scheme section becomes one chunk on the scheme AMC URL."""
    chunks: list[ChunkDraft] = []
    for section in sections:
        text = section.text.strip()
        if not text:
            continue
        chunks.append(
            ChunkDraft(
                chunk_id=f"{scheme.id}:{section.name}",
                scheme_id=scheme.id,
                doc_id=None,
                section=section.name,
                source_url=scheme.source_url,
                title=scheme.citation_label,
                text=text,
                as_of=as_of,
            )
        )
    return chunks


def chunk_article(
    text: str,
    doc_id: str,
    *,
    source_url: str,
    title: str,
    as_of: date,
) -> list[ChunkDraft]:
    """Split a general document into heading-aware chunks (400–1,200 chars when possible)."""
    sections = _article_sections_from_text(text)
    return _chunks_from_article_sections(
        sections,
        doc_id=doc_id,
        source_url=source_url,
        title=title,
        as_of=as_of,
    )


def chunk_article_html(
    html: str,
    document: DocumentRecord,
    *,
    as_of: date,
) -> list[ChunkDraft]:
    """Split a general document HTML page on h2/h3 headings."""
    sections = _article_sections_from_html(html)
    if not sections:
        plain = BeautifulSoup(html, "html.parser").get_text("\n", strip=True)
        sections = _article_sections_from_text(plain)
    return _chunks_from_article_sections(
        sections,
        doc_id=document.id,
        source_url=document.url,
        title=document.title,
        as_of=as_of,
    )


def _chunks_from_article_sections(
    sections: list[tuple[str, str]],
    *,
    doc_id: str,
    source_url: str,
    title: str,
    as_of: date,
) -> list[ChunkDraft]:
    drafts: list[ChunkDraft] = []
    for heading, body in sections:
        body = body.strip()
        if not body and not heading:
            continue
        section_slug = _slugify(heading) or "body"
        pieces = _split_section_text(heading, body)
        for index, piece in enumerate(pieces):
            suffix = "" if len(pieces) == 1 else f":{index}"
            drafts.append(
                ChunkDraft(
                    chunk_id=f"{doc_id}:{section_slug}{suffix}",
                    scheme_id=None,
                    doc_id=doc_id,
                    section=section_slug,
                    source_url=source_url,
                    title=title,
                    text=piece,
                    as_of=as_of,
                )
            )
    return drafts


def _split_section_text(heading: str, body: str) -> list[str]:
    """Keep heading with the first paragraph; split oversized bodies on sentences."""
    heading = heading.strip()
    body = body.strip()
    if not body:
        return [heading] if heading else []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    if not paragraphs:
        paragraphs = [body]

    first = f"{heading}\n\n{paragraphs[0]}".strip() if heading else paragraphs[0]
    units: list[str] = [first, *paragraphs[1:]]

    merged: list[str] = []
    for unit in units:
        if (
            merged
            and len(merged[-1]) < CHUNK_MIN_CHARS
            and len(merged[-1]) + 2 + len(unit) <= CHUNK_MAX_CHARS
        ):
            merged[-1] = f"{merged[-1]}\n\n{unit}"
        else:
            merged.append(unit)

    final: list[str] = []
    for unit in merged:
        if len(unit) <= CHUNK_MAX_CHARS:
            final.append(unit)
        else:
            final.extend(_split_long_unit(heading, unit))
    return final


def _split_long_unit(heading: str, text: str) -> list[str]:
    """Split text over the max size on sentence boundaries; repeat the heading."""
    body = text
    if heading and body.startswith(heading):
        body = body[len(heading) :].lstrip("\n").strip()

    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(body) if s.strip()]
    if not sentences:
        return [text[:CHUNK_MAX_CHARS]]

    chunks: list[str] = []
    current: list[str] = []
    heading_prefix = f"{heading}\n\n" if heading else ""

    def flush() -> None:
        nonlocal current
        if not current:
            return
        chunks.append((heading_prefix + " ".join(current)).strip())
        current = []

    for sentence in sentences:
        candidate = " ".join([*current, sentence])
        projected = len(heading_prefix) + len(candidate)
        if current and projected > CHUNK_MAX_CHARS:
            flush()
        current.append(sentence)
        if len(heading_prefix) + len(" ".join(current)) >= CHUNK_MAX_CHARS:
            flush()
    flush()
    return chunks or [text[:CHUNK_MAX_CHARS]]


def _article_sections_from_html(html: str) -> list[tuple[str, str]]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    headings = soup.find_all(["h2", "h3"])
    if not headings:
        return []

    sections: list[tuple[str, str]] = []
    for heading in headings:
        if not isinstance(heading, Tag):
            continue
        title = heading.get_text(" ", strip=True)
        parts: list[str] = []
        for sibling in heading.next_siblings:
            if isinstance(sibling, Tag) and sibling.name in {"h1", "h2", "h3"}:
                break
            if isinstance(sibling, Tag):
                text = sibling.get_text(" ", strip=True)
            else:
                text = str(sibling).strip()
            if text:
                parts.append(text)
        sections.append((title, "\n\n".join(parts).strip()))
    return sections


def _article_sections_from_text(text: str) -> list[tuple[str, str]]:
    """Heuristic split for plain text: short title-like lines become headings."""
    lines = [line.rstrip() for line in text.splitlines()]
    sections: list[tuple[str, str]] = []
    heading = "introduction"
    body: list[str] = []

    def flush() -> None:
        nonlocal body
        joined = "\n".join(body).strip()
        if heading.strip() or joined:
            sections.append((heading.strip() or "body", joined))
        body = []

    i = 0
    # Skip a long leading title line (page h1 / <title>).
    stripped = [ln.strip() for ln in lines if ln.strip()]
    if len(stripped) >= 2 and len(stripped[0]) > 60 and _looks_like_heading(stripped[1]):
        while i < len(lines) and not lines[i].strip():
            i += 1
        i += 1

    while i < len(lines):
        raw = lines[i]
        line = raw.strip()
        if not line:
            body.append("")
            i += 1
            continue

        next_nonempty = None
        for j in range(i + 1, len(lines)):
            if lines[j].strip():
                next_nonempty = lines[j].strip()
                break

        is_heading = _looks_like_heading(line, next_nonempty)
        has_body = any(part.strip() for part in body)
        if is_heading and (has_body or heading != "introduction"):
            flush()
            heading = line
            i += 1
            continue
        if is_heading and not has_body:
            heading = line
            i += 1
            continue

        body.append(raw)
        i += 1

    flush()
    if (
        len(sections) > 1
        and sections[0][0] == "introduction"
        and not sections[0][1].strip()
    ):
        return sections[1:]
    return sections


def _looks_like_heading(line: str, next_line: str | None = None) -> bool:
    text = line.strip()
    if not text or len(text) > 100:
        return False
    if text.endswith("."):
        return False
    words = text.split()
    if not (1 <= len(words) <= 14):
        return False
    if text.endswith("?"):
        return True
    if next_line and len(next_line) > len(text) and text[0].isupper():
        return True
    return False


def _slugify(value: str) -> str:
    slug = _NON_SLUG.sub("-", value.strip().lower()).strip("-")
    return slug[:80]
