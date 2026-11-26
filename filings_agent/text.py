"""Tokenisation helpers shared by BM25, the hashing embedder and the offline mock LLM."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    "a an the of in on at to for from by with and or is are was were be been did do does "
    "what which who whom how much many that this these those it its as than their there "
    "has have had per".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_SENT = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z])")


def stem(tok: str) -> str:
    """Very light suffix stripper so 'repurchased', 'repurchase' and 'repurchases' match."""
    if len(tok) > 4 and tok.endswith("ed"):
        tok = tok[:-2]
    elif len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        tok = tok[:-1]
    return tok[:-1] if len(tok) > 3 and tok.endswith("e") else tok


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    toks = [stem(t) for t in _TOKEN.findall(text.lower())]
    return [t for t in toks if not (drop_stopwords and t in STOPWORDS)]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s.strip()]


def numbers(text: str) -> set[str]:
    """Numeric tokens such as 412.6, 62, 2024 (used for deterministic fact checks)."""
    return set(re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")))
