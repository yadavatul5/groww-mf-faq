"""Phase 2D: turn kept scheme sections and general articles into chunk drafts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

import trafilatura
from bs4 import BeautifulSoup, Tag

from app.corpus.extract import Section
from app.corpus.schema import DocumentRecord, SchemeRecord

CHUNK_MIN_CHARS = 400
CHUNK_MAX_CHARS = 1_200

# When HTML sections capture less than this share of Trafilatura body text,
# fall back to plain-text sectioning so nested / strong-tag layouts still work.
_FALLBACK_BODY_RATIO = 0.40
_MIN_SUBSTANTIAL_BODY_CHARS = 200

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_NON_SLUG = re.compile(r"[^a-z0-9]+")

_CHROME_HEADINGS = frozenset(
    {
        "related articles",
        "calculators",
        "share",
        "follow us",
        "newsletter",
        "popular posts",
        "tags",
        "categories",
        "you may also like",
        "recommended",
        "advertisement",
    }
)

_STRIP_TAGS = (
    "script",
    "style",
    "noscript",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "iframe",
)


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
    """Split a general document HTML page into heading-aware chunks.

    Prefers document-order extraction inside ``article`` / ``main``, including
    ``<strong>`` section labels. Falls back to Trafilatura plain text when the
    HTML pass yields empty or thin (non-answer-bearing) bodies.
    """
    sections = _article_sections_from_html(html)
    if _needs_trafilatura_fallback(sections, html):
        plain = _extract_article_plain_text(html)
        if plain:
            sections = _article_sections_from_text(plain)
    if not sections:
        plain = BeautifulSoup(html, "html.parser").get_text("\n", strip=True)
        sections = _article_sections_from_text(plain)
    sections = _filter_chrome_sections(sections)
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
    """Split article HTML in document order; bodies need not be heading siblings."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(_STRIP_TAGS):
        tag.decompose()

    root = _main_content_root(soup)
    if root is None:
        return []

    heading_tags = _iter_section_heading_tags(root)
    if not heading_tags:
        # Single h1 + body paragraphs (no h2/h3/strong sections).
        h1 = root.find("h1")
        if h1 is None:
            return []
        title = h1.get_text(" ", strip=True)
        body = _collect_body_after(h1, stop=None, root=root)
        return [(title, body)] if title or body else []

    sections: list[tuple[str, str]] = []
    lead_heading = ""
    h1 = root.find("h1")
    if h1 is not None:
        lead_heading = h1.get_text(" ", strip=True)
        lead_body = _collect_body_after(h1, stop=heading_tags[0], root=root)
        if lead_body.strip():
            sections.append((lead_heading or "introduction", lead_body))

    for index, heading in enumerate(heading_tags):
        title = _heading_title(heading)
        if _is_chrome_heading(title):
            break
        stop = heading_tags[index + 1] if index + 1 < len(heading_tags) else None
        if stop is not None and _is_chrome_heading(_heading_title(stop)):
            body = _collect_body_after(heading, stop=stop, root=root)
            sections.append((title, body))
            break
        body = _collect_body_after(heading, stop=stop, root=root)
        sections.append((title, body))
    return sections


def _main_content_root(soup: BeautifulSoup) -> Tag | None:
    """Prefer the article / main node so sidebars are not sectioned."""
    for selector in ("article", "main", '[role="main"]'):
        node = soup.select_one(selector)
        if isinstance(node, Tag):
            return node
    return soup.body if isinstance(soup.body, Tag) else soup


def _iter_section_heading_tags(root: Tag) -> list[Tag]:
    """Return h2/h3 and standalone strong/b labels that act as section titles."""
    headings: list[Tag] = []
    for tag in root.find_all(["h2", "h3", "strong", "b"]):
        if not isinstance(tag, Tag):
            continue
        if tag.name in {"strong", "b"} and not _is_strong_section_heading(tag):
            continue
        title = _heading_title(tag)
        if not title or _is_chrome_heading(title):
            # Keep chrome h2/h3 in the list so collection can stop at the boundary,
            # but only for true heading tags — not every strong in a sidebar.
            if tag.name in {"h2", "h3"}:
                headings.append(tag)
            continue
        headings.append(tag)
    return headings


def _is_strong_section_heading(tag: Tag) -> bool:
    """True for ``<p><strong>Title</strong></p>`` section labels, not list labels."""
    if tag.find_parent("li") is not None:
        return False
    if tag.find_parent(["h1", "h2", "h3", "h4"]) is not None:
        return False
    title = tag.get_text(" ", strip=True)
    parent = tag.parent
    if not isinstance(parent, Tag):
        return False
    # Standalone label: parent text is essentially the strong text.
    parent_text = parent.get_text(" ", strip=True)
    if parent_text != title:
        return False
    if parent.name not in {"p", "div", "dt", "h4", "h5", "h6"}:
        return False
    # Strong labels do not need a following-line heuristic; they are already
    # isolated in their own block.
    return _looks_like_section_label(title)


def _looks_like_section_label(title: str) -> bool:
    """Short standalone labels used as HTML section titles (including ``<strong>``)."""
    text = title.strip()
    if not text or len(text) > 100:
        return False
    if text.endswith("."):
        return False
    words = text.split()
    if not (1 <= len(words) <= 14):
        return False
    if not text[0].isupper():
        return False
    # Reject sentence-like labels that continue mid-thought.
    if text.endswith(",") or text.endswith(";"):
        return False
    return True


def _heading_title(tag: Tag) -> str:
    return tag.get_text(" ", strip=True)


def _is_chrome_heading(title: str) -> bool:
    return title.strip().lower() in _CHROME_HEADINGS


def _collect_body_after(
    heading: Tag,
    *,
    stop: Tag | None,
    root: Tag,
) -> str:
    """Collect paragraph / list text after ``heading`` until ``stop`` or chrome."""
    parts: list[str] = []
    seen_blocks: set[int] = set()
    seen_text: set[str] = set()

    def _add(text: str, block_id: int) -> None:
        normalized = _normalize_ws(text)
        if not normalized or normalized in seen_text or block_id in seen_blocks:
            return
        parts.append(text.strip())
        seen_text.add(normalized)
        seen_blocks.add(block_id)

    for element in heading.next_elements:
        if stop is not None and element is stop:
            break
        if not isinstance(element, Tag):
            continue
        if element is heading:
            continue
        # Do not walk outside the chosen content root.
        if root not in element.parents and element is not root:
            break
        if element.name in {"h1", "h2", "h3"}:
            break
        if element.name in {"strong", "b"} and _is_strong_section_heading(element):
            break
        if element.name in {"p", "li"}:
            if element.find_parent(["h1", "h2", "h3"]) is not None:
                continue
            # Skip the wrapper paragraph that only contains the strong heading.
            if element.find(["strong", "b"]) and _normalize_ws(
                element.get_text(" ", strip=True)
            ) == _normalize_ws(_heading_title(heading)):
                continue
            _add(element.get_text(" ", strip=True), id(element))
            continue
        # Leaf text containers used by nested Bootstrap layouts (SEBI).
        if element.name in {"div", "span", "td"}:
            if element.find(["p", "li", "h1", "h2", "h3", "div", "strong", "b"]):
                continue
            text = element.get_text(" ", strip=True)
            if text and len(text) > 20:
                _add(text, id(element))

    return "\n\n".join(parts).strip()


def _normalize_ws(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip())


def _extract_article_plain_text(html: str) -> str:
    """Trafilatura main-text extract for general documents (no scheme-label gate)."""
    extracted = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,
        favor_recall=True,
    )
    return (extracted or "").strip()


def _section_body_chars(sections: list[tuple[str, str]]) -> int:
    return sum(len(body.strip()) for _, body in sections)


def _needs_trafilatura_fallback(
    sections: list[tuple[str, str]],
    html: str,
) -> bool:
    """True when HTML sections are empty/thin relative to the recoverable article."""
    body_chars = _section_body_chars(sections)
    if not sections:
        return True
    if all(not body.strip() for _, body in sections):
        return True
    if body_chars < _MIN_SUBSTANTIAL_BODY_CHARS:
        return True

    plain = _extract_article_plain_text(html)
    if not plain:
        return False
    # Substantial answer-bearing prose exists in the page but was not captured.
    if body_chars < int(len(plain) * _FALLBACK_BODY_RATIO):
        return True
    return False


def _filter_chrome_sections(
    sections: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Drop sidebar / promo headings and empty chrome leftovers."""
    kept: list[tuple[str, str]] = []
    for heading, body in sections:
        if _is_chrome_heading(heading):
            continue
        if not body.strip() and not heading.strip():
            continue
        kept.append((heading, body))
    return kept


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
