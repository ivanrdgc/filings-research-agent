"""Runtime settings, read from environment variables only (never from files committed to git)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    provider: str = "auto"  # auto | anthropic | openai | mock
    anthropic_model: str = "claude-sonnet-5-5"
    openai_model: str = "gpt-4o"
    temperature: float | None = None  # only sent to the provider when set
    embeddings: str = "hash"  # hash | sbert | openai
    top_k: int = 5
    max_attempts: int = 2  # first retrieval + one retry
    hitl: bool = False
    hitl_threshold: float = 0.6
    data_dir: Path = ROOT / "data" / "filings"
    index_dir: Path = ROOT / "data" / "index"

    @classmethod
    def from_env(cls) -> Settings:
        temp = os.environ.get("LLM_TEMPERATURE")
        return cls(
            provider=os.environ.get("LLM_PROVIDER", "auto").lower(),
            anthropic_model=os.environ.get("ANTHROPIC_MODEL", cls.anthropic_model),
            openai_model=os.environ.get("OPENAI_MODEL", cls.openai_model),
            temperature=float(temp) if temp else None,
            embeddings=os.environ.get("EMBEDDINGS", "hash").lower(),
            top_k=int(os.environ.get("TOP_K", cls.top_k)),
            hitl=os.environ.get("HITL", "0") == "1",
            hitl_threshold=_float("HITL_THRESHOLD", cls.hitl_threshold),
            data_dir=Path(os.environ.get("DATA_DIR", ROOT / "data" / "filings")),
            index_dir=Path(os.environ.get("INDEX_DIR", ROOT / "data" / "index")),
        )

    def resolved_provider(self) -> str:
        """`auto` picks a real provider only when its key is present, otherwise the offline mock."""
        if self.provider != "auto":
            return self.provider
        if os.environ.get("ANTHROPIC_API_KEY"):
            return "anthropic"
        if os.environ.get("OPENAI_API_KEY"):
            return "openai"
        return "mock"
