from evals.run import load_dataset, retrieval_eval, run_item, summarise
from filings_agent.config import Settings
from filings_agent.graph import Deps, build_graph
from filings_agent.mock import MockLLM


def test_mock_pipeline_end_to_end(retriever) -> None:  # type: ignore[no-untyped-def]
    deps = Deps(MockLLM(), retriever, Settings())
    graph = build_graph(deps)
    items = load_dataset()
    rows = [run_item(graph, deps, i) for i in items[:3] + items[-3:]]
    assert rows[0]["status"] == "answered" and rows[0]["correct"]
    assert all(r["status"] == "insufficient_evidence" for r in rows[-3:])
    s = summarise(rows)
    assert s["correct_refusal_rate"] == 1.0 and s["llm_calls_per_q"] > 1


def test_retrieval_eval_reports_all_modes(retriever) -> None:  # type: ignore[no-untyped-def]
    out = retrieval_eval(retriever, load_dataset(), 5)
    assert set(out) == {"bm25", "dense", "hybrid"}
    assert out["hybrid"]["recall@5"] > 0.8
