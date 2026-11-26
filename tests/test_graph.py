from collections.abc import Callable
from typing import Any

from langgraph.types import Command

from filings_agent.graph import INSUFFICIENT, Deps, build_graph, memory_checkpointer
from filings_agent.models import GroundednessResult, Plan
from filings_agent.prompts import Task

from .conftest import ANSWER_OK, GROUNDED, PLAN_HALC, UNGROUNDED, FakeLLM, grade_all, grade_ids

Q = "What share of servo motors did Kestrel Drives supply to Halcyon?"
MakeDeps = Callable[..., Deps]


def run(deps: Deps) -> dict[str, Any]:
    return build_graph(deps).invoke({"question": Q, "trace": []})  # type: ignore[no-any-return]


def test_happy_path_runs_every_node_once(make_deps: MakeDeps) -> None:
    deps = make_deps(
        {
            Task.PLAN: [PLAN_HALC],
            Task.GRADE: grade_ids("HALC-RF-01"),
            Task.ANSWER: [ANSWER_OK],
            Task.GROUNDEDNESS: [GROUNDED],
        }
    )
    out = run(deps)
    final = out["final"]
    assert final.status == "answered" and final.retries == 0
    assert [c.chunk_id for c in final.citations] == ["HALC-RF-01"]
    assert [t["node"] for t in out["trace"]] == [
        "plan",
        "retrieve",
        "grade",
        "answer",
        "groundedness",
        "review",
        "finalize",
    ]


def test_refusal_route_skips_retrieval(make_deps: MakeDeps) -> None:
    refuse = Plan(route="refuse", companies=[], search_query=Q)
    deps = make_deps({Task.PLAN: [refuse]})
    out = run(deps)
    assert out["final"].answer == INSUFFICIENT
    assert [t["node"] for t in out["trace"]] == ["plan", "finalize"]


def test_irrelevant_chunks_trigger_one_retry_then_decline(make_deps: MakeDeps) -> None:
    deps = make_deps({Task.PLAN: [PLAN_HALC], Task.GRADE: grade_all(False)})
    out = run(deps)
    assert out["final"].status == "insufficient_evidence"
    assert out["final"].retries == 1
    assert deps.llm.calls.count(Task.GRADE) == 2  # type: ignore[attr-defined]
    assert Task.ANSWER not in deps.llm.calls  # type: ignore[attr-defined]


def test_retry_recovers_when_second_grading_finds_evidence(make_deps: MakeDeps) -> None:
    first, second = grade_all(False), grade_ids("HALC-RF-01")
    deps = make_deps(
        {
            Task.PLAN: [PLAN_HALC],
            Task.GRADE: lambda p: (second if deps.llm.calls.count(Task.GRADE) > 1 else first)(p),  # type: ignore[attr-defined]
            Task.ANSWER: [ANSWER_OK],
            Task.GROUNDEDNESS: [GROUNDED],
        }
    )
    final = run(deps)["final"]
    assert final.status == "answered" and final.retries == 1
    assert final.confidence < GROUNDED.confidence  # penalised for needing a retry


def test_ungrounded_answer_retries_once_then_declines(make_deps: MakeDeps) -> None:
    deps = make_deps(
        {
            Task.PLAN: [PLAN_HALC],
            Task.GRADE: grade_ids("HALC-RF-01"),
            Task.ANSWER: [ANSWER_OK],
            Task.GROUNDEDNESS: [UNGROUNDED],
        }
    )
    final = run(deps)["final"]
    assert final.status == "insufficient_evidence" and final.citations == []
    assert deps.llm.calls.count(Task.ANSWER) == 2  # type: ignore[attr-defined]


def test_uncited_answer_is_never_grounded(make_deps: MakeDeps) -> None:
    no_cite = ANSWER_OK.model_copy(update={"cited_chunk_ids": ["NOT-REAL-99"]})
    deps = make_deps(
        {
            Task.PLAN: [PLAN_HALC],
            Task.GRADE: grade_ids("HALC-RF-01"),
            Task.ANSWER: [no_cite],
            Task.GROUNDEDNESS: [GROUNDED],
        }
    )
    assert run(deps)["final"].status == "insufficient_evidence"
    assert Task.GROUNDEDNESS not in deps.llm.calls  # type: ignore[attr-defined]


def test_hallucinated_tickers_are_dropped(make_deps: MakeDeps) -> None:
    plan = Plan(route="answer", companies=["HALC", "FAKE"], search_query=Q)
    deps = make_deps({Task.PLAN: [plan], Task.GRADE: grade_all(False)})
    assert run(deps)["plan"].companies == ["HALC"]


def _hitl_graph(make_deps: MakeDeps, confidence: float) -> Any:
    low = GroundednessResult(supported=True, unsupported_claims=[], confidence=confidence)
    deps = make_deps(
        {
            Task.PLAN: [PLAN_HALC],
            Task.GRADE: grade_ids("HALC-RF-01"),
            Task.ANSWER: [ANSWER_OK],
            Task.GROUNDEDNESS: [low],
        },
        hitl=True,
        hitl_threshold=0.6,
    )
    return build_graph(deps, memory_checkpointer())


def test_hitl_interrupts_on_low_confidence_and_resumes(make_deps: MakeDeps) -> None:
    cfg = {"configurable": {"thread_id": "t1"}}
    graph = _hitl_graph(make_deps, 0.3)
    paused = graph.invoke({"question": Q, "trace": []}, cfg)
    assert paused["__interrupt__"][0].value["confidence"] == 0.3
    assert "final" not in paused
    assert graph.invoke(Command(resume="approve"), cfg)["final"].status == "answered"


def test_hitl_reject_declines(make_deps: MakeDeps) -> None:
    cfg = {"configurable": {"thread_id": "t2"}}
    graph = _hitl_graph(make_deps, 0.3)
    graph.invoke({"question": Q, "trace": []}, cfg)
    assert graph.invoke(Command(resume="reject"), cfg)["final"].status == "rejected_by_reviewer"


def test_hitl_does_not_interrupt_when_confident(make_deps: MakeDeps) -> None:
    cfg = {"configurable": {"thread_id": "t3"}}
    out = _hitl_graph(make_deps, 0.9).invoke({"question": Q, "trace": []}, cfg)
    assert "__interrupt__" not in out and out["final"].status == "answered"


def test_fake_llm_is_a_valid_llm() -> None:
    assert FakeLLM({}).usage.calls == 0
