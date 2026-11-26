from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import pytest

from filings_agent.config import Settings
from filings_agent.graph import Deps
from filings_agent.llm import Usage
from filings_agent.models import (
    ChunkGrade,
    DraftAnswer,
    GradeResult,
    GroundednessResult,
    Plan,
)
from filings_agent.prompts import Task
from filings_agent.retrieval import HybridRetriever


class FakeLLM:
    """Scripted LLM: each task maps to a list of responses (the last one repeats) or a callable."""

    def __init__(self, script: dict[Task, Any]) -> None:
        self.script = script
        self.calls: list[Task] = []
        self.usage = Usage()

    def run(self, task: Task, schema: type, payload: dict[str, Any]) -> Any:
        self.calls.append(task)
        entry = self.script[task]
        if callable(entry):
            return entry(payload)
        n = self.calls.count(task) - 1
        return entry[min(n, len(entry) - 1)]


@pytest.fixture(scope="session")
def retriever() -> HybridRetriever:
    return HybridRetriever.from_dir(Settings())


@pytest.fixture
def make_deps(retriever: HybridRetriever) -> Callable[..., Deps]:
    def _make(script: dict[Task, Any], **cfg: Any) -> Deps:
        return Deps(FakeLLM(script), retriever, dataclasses.replace(Settings(), **cfg))

    return _make


def grade_all(relevant: bool) -> Callable[[dict[str, Any]], GradeResult]:
    return lambda p: GradeResult(
        grades=[ChunkGrade(chunk_id=c["id"], relevant=relevant) for c in p["chunks"]]
    )


def grade_ids(*ids: str) -> Callable[[dict[str, Any]], GradeResult]:
    return lambda p: GradeResult(
        grades=[ChunkGrade(chunk_id=c["id"], relevant=c["id"] in ids) for c in p["chunks"]]
    )


PLAN_HALC = Plan(route="answer", companies=["HALC"], search_query="Kestrel Drives servo motor share")
ANSWER_OK = DraftAnswer(
    answer="Kestrel Drives supplied approximately 62% of servo motors [HALC-RF-01].",
    cited_chunk_ids=["HALC-RF-01"],
)
GROUNDED = GroundednessResult(supported=True, unsupported_claims=[], confidence=0.9)
UNGROUNDED = GroundednessResult(supported=False, unsupported_claims=["62%"], confidence=0.3)
