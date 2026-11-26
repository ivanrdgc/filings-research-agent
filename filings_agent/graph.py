"""The LangGraph workflow.

plan -> retrieve -> grade -> answer -> groundedness -> review (HITL) -> finalize

Conditional edges implement the two safety loops: if grading finds nothing relevant, or the
groundedness check fails, retrieval is retried once (with a wider search); after that the agent
answers "insufficient evidence" instead of guessing.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .config import Settings
from .llm import LLM
from .models import (
    Chunk,
    Citation,
    DraftAnswer,
    FinalAnswer,
    GradeResult,
    GroundednessResult,
    Plan,
    Retrieved,
)
from .observability import timed_node
from .prompts import Task
from .retrieval import HybridRetriever

INSUFFICIENT = "Insufficient evidence in the indexed filings to answer this question."


class AgentState(TypedDict, total=False):
    question: str
    plan: Plan
    attempt: int  # number of retrievals performed so far
    retrieved: list[Retrieved]
    relevant: list[Chunk]
    draft: DraftAnswer
    grounding: GroundednessResult
    confidence: float
    review: Literal["skipped", "approved", "rejected"]
    final: FinalAnswer
    trace: Annotated[list[dict[str, Any]], operator.add]


@dataclass
class Deps:
    llm: LLM
    retriever: HybridRetriever
    settings: Settings


def _dump(chunks: list[Chunk]) -> list[dict[str, Any]]:
    return [c.model_dump() for c in chunks]


def build_graph(deps: Deps, checkpointer: BaseCheckpointSaver[Any] | None = None) -> Any:
    llm, retriever, cfg = deps.llm, deps.retriever, deps.settings

    def plan(state: AgentState) -> dict[str, Any]:
        result = llm.run(
            Task.PLAN,
            Plan,
            {"question": state["question"], "companies": retriever.companies()},
        )
        known = retriever.companies()
        result.companies = [t for t in result.companies if t in known]  # drop hallucinated tickers
        return {"plan": result, "attempt": 0}

    def retrieve(state: AgentState) -> dict[str, Any]:
        attempt = state.get("attempt", 0)
        if attempt == 0:  # first pass: honour the planner's company filter and query
            plan_ = state["plan"]
            hits = retriever.search(plan_.search_query, cfg.top_k, plan_.companies or None)
        else:  # retry: drop the filter, use the raw question, search wider
            hits = retriever.search(state["question"], cfg.top_k * 2)
        return {"retrieved": hits, "attempt": attempt + 1}

    def grade(state: AgentState) -> dict[str, Any]:
        chunks = [h.chunk for h in state["retrieved"]]
        if not chunks:
            return {"relevant": []}
        result = llm.run(Task.GRADE, GradeResult, {"question": state["question"], "chunks": _dump(chunks)})
        ok = {g.chunk_id for g in result.grades if g.relevant}
        return {"relevant": [c for c in chunks if c.id in ok]}

    def answer(state: AgentState) -> dict[str, Any]:
        relevant = state["relevant"]
        draft = llm.run(Task.ANSWER, DraftAnswer, {"question": state["question"], "chunks": _dump(relevant)})
        valid = {c.id for c in relevant}
        draft.cited_chunk_ids = [i for i in dict.fromkeys(draft.cited_chunk_ids) if i in valid]
        return {"draft": draft}

    def groundedness(state: AgentState) -> dict[str, Any]:
        draft = state["draft"]
        cited = [c for c in state["relevant"] if c.id in draft.cited_chunk_ids]
        if not cited:  # deterministic guard: an uncited answer is never grounded
            return {
                "grounding": GroundednessResult(
                    supported=False, unsupported_claims=["no citations"], confidence=0.0
                )
            }
        result = llm.run(
            Task.GROUNDEDNESS,
            GroundednessResult,
            {"question": state["question"], "answer": draft.answer, "chunks": _dump(cited)},
        )
        return {"grounding": result}

    def review(state: AgentState) -> dict[str, Any]:
        confidence = state["grounding"].confidence
        if state.get("attempt", 1) > 1:
            confidence = max(0.0, confidence - 0.1)  # needed a retry: less certain
        confidence = round(confidence, 3)
        if cfg.hitl and confidence < cfg.hitl_threshold:
            decision = interrupt(
                {
                    "question": state["question"],
                    "proposed_answer": state["draft"].answer,
                    "confidence": confidence,
                    "prompt": "Low confidence. Resume with 'approve' or 'reject'.",
                }
            )
            verdict: Literal["approved", "rejected"] = "approved" if decision == "approve" else "rejected"
            return {"confidence": confidence, "review": verdict}
        return {"confidence": confidence, "review": "skipped"}

    def finalize(state: AgentState) -> dict[str, Any]:
        q = state["question"]
        retries = max(0, state.get("attempt", 1) - 1)
        grounding = state.get("grounding")
        if (
            state["plan"].route == "refuse"
            or not state.get("relevant")
            or not (grounding and grounding.supported)
        ):
            final = FinalAnswer(
                question=q,
                answer=INSUFFICIENT,
                citations=[],
                confidence=0.0,
                status="insufficient_evidence",
                retries=retries,
            )
        elif state["review"] == "rejected":
            final = FinalAnswer(
                question=q,
                answer=INSUFFICIENT,
                citations=[],
                confidence=state["confidence"],
                status="rejected_by_reviewer",
                retries=retries,
            )
        else:
            by_id = {c.id: c for c in state["relevant"]}
            cites = [
                Citation(
                    chunk_id=i,
                    company=by_id[i].company,
                    filing=by_id[i].filing,
                    section=by_id[i].section,
                    snippet=by_id[i].text[:160],
                )
                for i in state["draft"].cited_chunk_ids
            ]
            final = FinalAnswer(
                question=q,
                answer=state["draft"].answer,
                citations=cites,
                confidence=state["confidence"],
                status="answered",
                retries=retries,
            )
        return {"final": final}

    # -- routing --------------------------------------------------------------------------

    def after_plan(state: AgentState) -> str:
        return "finalize" if state["plan"].route == "refuse" else "retrieve"

    def after_grade(state: AgentState) -> str:
        if state["relevant"]:
            return "answer"
        return "retrieve" if state["attempt"] < cfg.max_attempts else "finalize"

    def after_grounding(state: AgentState) -> str:
        if state["grounding"].supported:
            return "review"
        return "retrieve" if state["attempt"] < cfg.max_attempts else "finalize"

    g = StateGraph(AgentState)
    for name, fn in [
        ("plan", plan),
        ("retrieve", retrieve),
        ("grade", grade),
        ("answer", answer),
        ("groundedness", groundedness),
        ("review", review),
        ("finalize", finalize),
    ]:
        g.add_node(name, timed_node(name, fn))
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", after_plan, ["retrieve", "finalize"])
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade, ["answer", "retrieve", "finalize"])
    g.add_edge("answer", "groundedness")
    g.add_conditional_edges("groundedness", after_grounding, ["review", "retrieve", "finalize"])
    g.add_edge("review", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


def memory_checkpointer() -> MemorySaver:
    """In-memory checkpointer that explicitly allow-lists our models for (de)serialisation."""
    allowed = [
        ("filings_agent.models", n)
        for n in (
            "Chunk",
            "Retrieved",
            "Plan",
            "DraftAnswer",
            "GroundednessResult",
            "FinalAnswer",
            "Citation",
        )
    ]
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))


def default_deps(settings: Settings | None = None) -> Deps:
    from .llm import make_llm

    settings = settings or Settings.from_env()
    return Deps(make_llm(settings), HybridRetriever.load(settings), settings)
