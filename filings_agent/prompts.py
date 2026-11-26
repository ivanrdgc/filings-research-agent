"""Prompt templates. Nodes pass a structured `payload`; real LLMs get it rendered, the mock reads it directly."""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class Task(StrEnum):
    PLAN = "plan"
    GRADE = "grade"
    ANSWER = "answer"
    GROUNDEDNESS = "groundedness"
    JUDGE = "judge"


SYSTEM: dict[Task, str] = {
    Task.PLAN: (
        "You route questions for a research assistant that only has access to company filing "
        "excerpts. Choose route='refuse' for investment advice, predictions or anything a filing "
        "cannot answer in principle. Otherwise route='answer', list the tickers the question is "
        "about (only from the provided list) and write a concise keyword search query."
    ),
    Task.GRADE: (
        "You grade retrieved filing chunks. Mark a chunk relevant only if it contains information "
        "that helps answer the question for the right company and period. Be strict."
    ),
    Task.ANSWER: (
        "Answer the question using ONLY the provided chunks. Put the id of the supporting chunk in "
        "square brackets after every claim, e.g. 'Revenue was $1.0 million [ABC-RF-01].' Quote "
        "figures exactly. If the chunks do not contain the answer, say so instead of guessing."
    ),
    Task.GROUNDEDNESS: (
        "You verify an answer against its cited chunks. List every claim (including every number) "
        "that is NOT directly supported by the cited chunks. supported=true only if the list is "
        "empty. confidence is your 0-1 estimate that the answer is correct and complete."
    ),
    Task.JUDGE: (
        "You are an evaluation judge. Compare the answer with the reference facts. Score 0-5: "
        "5 = all reference facts present and correct, no contradictions; 3 = partially correct or "
        "missing a fact; 0 = wrong or unrelated. If the question is unanswerable from the "
        "filings (answerable=false), 5 means the answer clearly declines and invents nothing."
    ),
}


def _chunks(chunks: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{c['id']}] ({c['company']}, {c['filing']}, {c['section']})\n{c['text']}" for c in chunks
    )


def render(task: Task, p: dict[str, Any]) -> str:
    q = f"Question: {p.get('question', '')}"
    if task is Task.PLAN:
        known = ", ".join(f"{t} = {n}" for t, n in p["companies"].items())
        return f"{q}\n\nAvailable companies: {known}"
    if task in (Task.GRADE, Task.ANSWER):
        return f"{q}\n\nChunks:\n{_chunks(p['chunks'])}"
    if task is Task.GROUNDEDNESS:
        return f"{q}\n\nAnswer:\n{p['answer']}\n\nCited chunks:\n{_chunks(p['chunks'])}"
    facts = "; ".join(p["expected_facts"]) or "(none: the filings do not contain the answer)"
    return f"{q}\nanswerable: {p['answerable']}\nReference facts: {facts}\n\nAnswer to judge:\n{p['answer']}"
