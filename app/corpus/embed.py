"""Local embeddings via FastEmbed (BAAI/bge-small-en-v1.5 by default)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

# bge-small-en-v1.5 output width; FakeEmbedder matches this for tests.
BGE_SMALL_DIM = 384


@runtime_checkable
class Embedder(Protocol):
    """Embed document passages and queries with the same model family."""

    @property
    def model_id(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FakeEmbedder:
    """Deterministic unit-ish vectors for tests. Does not download a model."""

    def __init__(self, model_id: str = "fake/bge-small", dimension: int = BGE_SMALL_DIM) -> None:
        if dimension < 1:
            raise ValueError("dimension must be >= 1")
        self._model_id = model_id
        self._dimension = dimension

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        # Stable pseudo-embedding from character codes; L2-normalize lightly.
        dim = self._dimension
        raw = [0.0] * dim
        if not text:
            raw[0] = 1.0
            return raw
        for i, ch in enumerate(text.encode("utf-8")):
            raw[i % dim] += (ch % 31) + 1.0
        norm = sum(v * v for v in raw) ** 0.5
        if norm == 0:
            raw[0] = 1.0
            return raw
        return [v / norm for v in raw]


class FastEmbedEmbedder:
    """Thin wrapper around fastembed.TextEmbedding."""

    def __init__(self, model_id: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        self._model_id = model_id
        self._model = TextEmbedding(model_name=model_id)
        self._dimension = int(self._model.embedding_size)

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # passage_embed matches BGE's document-side encoding.
        vectors = self._model.passage_embed(texts)
        return [list(map(float, vec)) for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        vectors = list(self._model.query_embed(text))
        if not vectors:
            raise RuntimeError(f"embedder returned no vector for query ({self._model_id})")
        return list(map(float, vectors[0]))


def get_embedder(model_id: str, *, fake: bool = False) -> Embedder:
    """Factory used by CLI and later retrieval. Tests inject FakeEmbedder directly."""
    if fake:
        return FakeEmbedder(model_id=model_id)
    return FastEmbedEmbedder(model_id=model_id)
