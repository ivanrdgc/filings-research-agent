"""Hybrid retrieval: BM25 (lexical) + dense cosine (numpy), fused with reciprocal rank fusion."""

from __future__ import annotations

import json
from typing import Literal

import numpy as np
from rank_bm25 import BM25Okapi

from .config import Settings
from .embeddings import Embedder, make_embedder
from .ingest import build_index, load_corpus
from .models import Chunk, Retrieved
from .text import tokenize

Mode = Literal["hybrid", "bm25", "dense"]
RRF_K = 60


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder) -> None:
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder
        self.by_id = {c.id: c for c in chunks}
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    @classmethod
    def from_chunks(cls, chunks: list[Chunk], embedder: Embedder) -> HybridRetriever:
        return cls(chunks, embedder.embed([c.text for c in chunks]), embedder)

    @classmethod
    def load(cls, settings: Settings) -> HybridRetriever:
        """Load the persisted index, building it first if `ingest` has not been run."""
        embedder = make_embedder(settings.embeddings)
        meta_path = settings.index_dir / "meta.json"
        if not meta_path.exists() or json.loads(meta_path.read_text())["embedder"] != embedder.name:
            build_index(settings)
        lines = (settings.index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        chunks = [Chunk.model_validate_json(line) for line in lines if line]
        return cls(chunks, np.load(settings.index_dir / "vectors.npy"), embedder)

    @classmethod
    def from_dir(cls, settings: Settings) -> HybridRetriever:
        """Build fully in memory (no disk index); used by tests and one-off scripts."""
        return cls.from_chunks(load_corpus(settings.data_dir), make_embedder(settings.embeddings))

    def companies(self) -> dict[str, str]:
        return {c.ticker: c.company for c in self.chunks}

    def search(
        self,
        query: str,
        k: int = 5,
        tickers: list[str] | None = None,
        mode: Mode = "hybrid",
    ) -> list[Retrieved]:
        allowed = np.array([not tickers or c.ticker in tickers for c in self.chunks])
        rankings: list[np.ndarray] = []
        if mode in ("hybrid", "bm25"):
            scores = np.asarray(self._bm25.get_scores(tokenize(query)))
            rankings.append(self._rank(scores, allowed))
        if mode in ("hybrid", "dense"):
            scores = self.vectors @ self.embedder.embed([query])[0]
            rankings.append(self._rank(scores, allowed))
        fused: dict[int, float] = {}
        for ranking in rankings:
            for pos, idx in enumerate(ranking):
                fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (RRF_K + pos + 1)
        top = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [Retrieved(chunk=self.chunks[i], score=round(s, 5)) for i, s in top]

    @staticmethod
    def _rank(scores: np.ndarray, allowed: np.ndarray) -> np.ndarray:
        """Indices of allowed chunks with a positive score, best first."""
        order = np.argsort(-scores, kind="stable")
        return np.array([i for i in order if allowed[i] and scores[i] > 0], dtype=int)
