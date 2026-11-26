"""Command line demo: `python -m filings_agent.cli ask "question" [--hitl]`."""

from __future__ import annotations

import argparse
import dataclasses
import uuid

from langgraph.types import Command

from .config import Settings
from .graph import build_graph, default_deps, memory_checkpointer
from .models import FinalAnswer
from .observability import configure_logging

DEMO_QUESTIONS = [
    "What share of its servo motor requirements did Kestrel Drives supply to Halcyon Robotics in fiscal 2024?",
    "Which had higher net income in fiscal 2024, Halcyon Robotics or Verdant Grid, and what were the amounts?",
    "Who is the chief executive officer of Halcyon Robotics?",
]


def ask(question: str, hitl: bool = False, settings: Settings | None = None) -> FinalAnswer:
    settings = dataclasses.replace(
        settings or Settings.from_env(), hitl=hitl or (settings or Settings.from_env()).hitl
    )
    graph = build_graph(default_deps(settings), memory_checkpointer())
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke({"question": question, "trace": []}, cfg)
    while "__interrupt__" in result:  # human-in-the-loop: ask on the terminal, then resume
        info = result["__interrupt__"][0].value
        print(f"\n[review needed] confidence={info['confidence']}\nproposed: {info['proposed_answer']}")
        decision = input("approve / reject? ").strip().lower()
        result = graph.invoke(Command(resume=decision), cfg)
    final: FinalAnswer = result["final"]
    total = sum(t["ms"] for t in result["trace"])
    print(f"\nQ: {final.question}\nA: {final.answer}")
    print(
        f"status={final.status} confidence={final.confidence} retries={final.retries} ({total:.0f} ms in nodes)"
    )
    for c in final.citations:
        print(f"  - [{c.chunk_id}] {c.company} / {c.filing} / {c.section}")
    return final


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(prog="filings-agent")
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="ask one question")
    a.add_argument("question")
    a.add_argument("--hitl", action="store_true", help="pause for human review on low confidence")
    sub.add_parser("demo", help="run a few sample questions")
    args = parser.parse_args()
    provider = Settings.from_env().resolved_provider()
    print(f"provider: {provider}")
    if args.cmd == "ask":
        ask(args.question, args.hitl)
    else:
        for q in DEMO_QUESTIONS:
            ask(q)


if __name__ == "__main__":
    main()
