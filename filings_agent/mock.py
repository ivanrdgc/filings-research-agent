"""Deterministic, offline stand-in for an LLM.

It implements each task with simple lexical heuristics so the whole graph and the eval harness run
in CI without network access. It is NOT a quality proxy for a real model: mock-mode eval numbers
only show the pipeline works, not how well Claude or GPT would perform.
"""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from pydantic import BaseModel

from .llm import Usage
from .models import (
    ChunkGrade,
    DraftAnswer,
    GradeResult,
    GroundednessResult,
    JudgeResult,
    Plan,
)
from .prompts import Task, render
from .text import numbers, sentences, tokenize

T = TypeVar("T", bound=BaseModel)

# Question words that carry no topical signal for filing search.
_GENERIC = frozenset(
    "company fiscal year percent percentage share amount total high higher large how when "
    "who which where would could should will".split()
)
_REFUSE = re.compile(r"\b(should i (buy|sell)|will the stock|price target|predict)\b", re.I)
_CITE = re.compile(r"\s*\[[A-Z]+-[A-Z]+-\d+\]")
_YEAR = re.compile(r"\b(?:19|20)\d\d\b")


def _topic_terms(question: str, names: set[str]) -> set[str]:
    return {t for t in tokenize(question) if t not in _GENERIC and t not in names}


def _coverage(terms: set[str], text: str) -> float:
    if not terms:
        return 0.0
    return len(terms & set(tokenize(text))) / len(terms)


class MockLLM:
    def __init__(self) -> None:
        self.usage = Usage()

    def run(self, task: Task, schema: type[T], payload: dict[str, Any]) -> T:
        out: BaseModel = getattr(self, f"_{task.value}")(payload)
        self.usage.calls += 1
        self.usage.input_tokens += len(render(task, payload)) // 4  # rough estimate
        self.usage.output_tokens += len(json.dumps(out.model_dump())) // 4
        assert isinstance(out, schema)
        return out

    # -- tasks --------------------------------------------------------------------------

    def _plan(self, p: dict[str, Any]) -> Plan:
        q = p["question"]
        tickers = [
            t
            for t, name in p["companies"].items()
            if name.split()[0].lower() in q.lower() or re.search(rf"\b{t}\b", q)
        ]
        refuse = _REFUSE.search(q) is not None
        return Plan(route="refuse" if refuse else "answer", companies=tickers, search_query=q)

    def _grade(self, p: dict[str, Any]) -> GradeResult:
        q, chunks = p["question"], p["chunks"]
        names = {w for c in chunks for w in tokenize(c["company"])}
        terms = _topic_terms(q, names)
        years = set(_YEAR.findall(q))
        grades = []
        for c in chunks:
            ok = _coverage(terms, c["text"]) >= 0.4 and years <= set(_YEAR.findall(c["text"]))
            grades.append(ChunkGrade(chunk_id=c["id"], relevant=ok))
        return GradeResult(grades=grades)

    def _answer(self, p: dict[str, Any]) -> DraftAnswer:
        q, chunks = p["question"], p["chunks"]
        names = {w for c in chunks for w in tokenize(c["company"])}
        terms = _topic_terms(q, names)
        q_words = set(tokenize(q))
        mentioned = {c["id"].split("-")[0] for c in chunks if set(tokenize(c["company"])) & q_words}
        picked: list[tuple[float, str, str]] = []  # (score, chunk id, sentence)
        for c in chunks:
            is_owner = c["id"].split("-")[0] in mentioned
            best = max(
                ((_coverage(terms, s) + (0.1 if numbers(s) else 0.0), s) for s in sentences(c["text"])),
                default=(0.0, ""),
            )
            picked.append((best[0] + (0.2 if is_owner else 0.0), c["id"], best[1]))
        picked.sort(key=lambda t: -t[0])
        multi = len(mentioned) > 1  # comparison question: cite one sentence per company
        keep: list[tuple[float, str, str]] = []
        seen: set[str] = set()
        for score, cid, sent in picked:
            owner = cid.split("-")[0]
            if keep and not multi:
                break
            if owner in seen:
                continue
            seen.add(owner)
            keep.append((score, cid, sent))
            if len(keep) == 2:
                break
        if not keep:
            return DraftAnswer(answer="The provided chunks do not contain the answer.", cited_chunk_ids=[])
        return DraftAnswer(
            answer=" ".join(f"{s} [{cid}]" for _, cid, s in keep),
            cited_chunk_ids=[cid for _, cid, _ in keep],
        )

    def _groundedness(self, p: dict[str, Any]) -> GroundednessResult:
        by_id = {c["id"]: c["text"] for c in p["chunks"]}
        bad: list[str] = []
        covs: list[float] = []
        for sent in sentences(p["answer"]):
            ids = re.findall(r"\[([A-Z]+-[A-Z]+-\d+)\]", sent)
            claim = _CITE.sub("", sent)
            evidence = " ".join(by_id.get(i, "") for i in ids)
            cov = _coverage(set(tokenize(claim)), evidence) if evidence else 0.0
            covs.append(cov)
            if not ids or not numbers(claim) <= numbers(evidence) or cov < 0.6:
                bad.append(claim)
        conf = round(0.5 + 0.45 * (sum(covs) / len(covs)), 3) if covs and not bad else 0.2
        return GroundednessResult(supported=not bad, unsupported_claims=bad, confidence=conf)

    def _judge(self, p: dict[str, Any]) -> JudgeResult:
        """Deterministic proxy for an LLM judge: fraction of reference facts present."""
        answer = p["answer"].lower()
        if not p["answerable"]:
            declined = "insufficient evidence" in answer
            return JudgeResult(score=5 if declined else 0, reasoning="declined" if declined else "answered")
        facts = p["expected_facts"]
        hit = sum(1 for f in facts if f.lower() in answer)
        return JudgeResult(score=round(5 * hit / len(facts)), reasoning=f"{hit}/{len(facts)} facts")
