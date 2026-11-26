"""Embedding backends. The default needs no network, no API key and no model download."""

from __future__ import annotations

import zlib
from typing import Protocol

import numpy as np

from .text import tokenize


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, d) float32 array of L2-normalised vectors."""
        ...


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    out: np.ndarray = (m / np.maximum(norms, 1e-12)).astype(np.float32)
    return out


class HashingEmbedder:
    """Signed feature-hashing of unigrams and bigrams (sublinear tf). Deterministic and lexical.

    It is a fallback so the pipeline runs offline; it does not capture synonyms. Use
    `EMBEDDINGS=sbert` for a real semantic model.
    """

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = tokenize(text)
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
            counts: dict[str, int] = {}
            for f in feats:
                counts[f] = counts.get(f, 0) + 1
            for f, c in counts.items():
                h = zlib.crc32(f.encode())
                sign = 1.0 if (h >> 31) & 1 else -1.0
                out[i, h % self.dim] += sign * (1.0 + np.log(c))
        return _normalise(out)


class SentenceTransformerEmbedder:
    """Optional local semantic model (`pip install -e .[sbert]`); downloads ~90 MB on first use."""

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model)
        self.name = f"sbert-{model.split('/')[-1]}"

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.asarray(self._model.encode(texts), dtype=np.float32))


class OpenAIEmbedder:
    """Optional hosted embeddings (`pip install -e .[openai]`, needs OPENAI_API_KEY)."""

    def __init__(self, model: str = "text-embedding-3-small") -> None:
        from langchain_openai import OpenAIEmbeddings

        self._emb = OpenAIEmbeddings(model=model)
        self.name = f"openai-{model}"

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.asarray(self._emb.embed_documents(texts), dtype=np.float32))


def make_embedder(kind: str) -> Embedder:
    if kind == "hash":
        return HashingEmbedder()
    if kind == "sbert":
        return SentenceTransformerEmbedder()
    if kind == "openai":
        return OpenAIEmbedder()
    raise ValueError(f"unknown embeddings backend: {kind!r}")
