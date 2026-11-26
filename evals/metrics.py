"""Deterministic metrics. Everything here is pure and unit-testable."""

from __future__ import annotations

import re

from filings_agent.models import Chunk
from filings_agent.text import numbers

_CITE = re.compile(r"\s*\[[A-Z]+-[A-Z]+-\d+\]")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().replace(",", "")).strip()


def recall_at_k(retrieved_ids: list[str], expected: list[str], k: int) -> float:
    return len(set(retrieved_ids[:k]) & set(expected)) / len(expected)


def reciprocal_rank(retrieved_ids: list[str], expected: list[str]) -> float:
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in expected:
            return 1.0 / rank
    return 0.0


def fact_match(answer: str, facts: list[str]) -> float:
    """Fraction of expected facts found verbatim (case/comma-insensitive) in the answer."""
    a = _norm(answer)
    return sum(_norm(f) in a for f in facts) / len(facts)


def citation_precision(cited: list[str], expected: list[str]) -> float | None:
    return None if not cited else len(set(cited) & set(expected)) / len(set(cited))


def citation_recall(cited: list[str], expected: list[str]) -> float:
    return len(set(cited) & set(expected)) / len(expected)


def numbers_grounded(answer: str, cited_chunks: list[Chunk]) -> bool:
    """Deterministic groundedness: every number in the answer occurs in a cited chunk."""
    evidence = " ".join(c.text for c in cited_chunks)
    return numbers(_CITE.sub("", answer)) <= numbers(evidence)


def percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, round(q * (len(s) - 1)))] if s else 0.0
