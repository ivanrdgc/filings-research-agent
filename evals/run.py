"""Evaluation harness: `python -m evals.run [--provider mock|anthropic|openai] [--out reports/x.md]`.

Reports (1) retrieval ablation (bm25 vs dense vs hybrid), (2) end-to-end answer quality via a
deterministic fact match AND an LLM judge, (3) citation precision and groundedness, (4) latency
and token usage.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

from filings_agent.config import ROOT, Settings
from filings_agent.graph import Deps, build_graph
from filings_agent.llm import make_llm
from filings_agent.models import JudgeResult
from filings_agent.observability import configure_logging
from filings_agent.prompts import Task
from filings_agent.retrieval import HybridRetriever, Mode

from . import metrics as m

DATASET = Path(__file__).parent / "dataset.jsonl"
MODES: list[Mode] = ["bm25", "dense", "hybrid"]


def load_dataset(path: Path = DATASET) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def avg(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else float("nan")


def retrieval_eval(
    retriever: HybridRetriever, items: list[dict[str, Any]], k: int
) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    scored = [i for i in items if i["expected_chunks"]]
    for mode in MODES:
        ranked = [[h.chunk.id for h in retriever.search(i["question"], 10, mode=mode)] for i in scored]
        rows[mode] = {
            "recall@1": avg(
                [m.recall_at_k(r, i["expected_chunks"], 1) for r, i in zip(ranked, scored, strict=True)]
            ),
            f"recall@{k}": avg(
                [m.recall_at_k(r, i["expected_chunks"], k) for r, i in zip(ranked, scored, strict=True)]
            ),
            "mrr": avg(
                [m.reciprocal_rank(r, i["expected_chunks"]) for r, i in zip(ranked, scored, strict=True)]
            ),
        }
    return rows


def run_item(graph: Any, deps: Deps, item: dict[str, Any]) -> dict[str, Any]:
    before = deps.llm.usage.snapshot()
    t0 = time.perf_counter()
    state = graph.invoke({"question": item["question"], "trace": []})
    latency = time.perf_counter() - t0
    used = deps.llm.usage.since(before)
    final = state["final"]
    cited = [c.chunk_id for c in final.citations]
    by_id = {h.chunk.id: h.chunk for h in state.get("retrieved", [])}
    judge = deps.llm.run(
        Task.JUDGE,
        JudgeResult,
        {
            "question": item["question"],
            "answerable": item["answerable"],
            "expected_facts": item["expected_facts"],
            "answer": final.answer,
        },
    )
    declined = final.status != "answered"
    row: dict[str, Any] = {
        "id": item["id"],
        "answerable": item["answerable"],
        "status": final.status,
        "confidence": final.confidence,
        "retries": final.retries,
        "latency_s": latency,
        "llm_calls": used.calls,
        "input_tokens": used.input_tokens,
        "output_tokens": used.output_tokens,
        "judge": judge.score,
        "cited": cited,
    }
    if item["answerable"]:
        row["fact_match"] = m.fact_match(final.answer, item["expected_facts"]) if not declined else 0.0
        row["correct"] = row["fact_match"] == 1.0
        row["cite_precision"] = m.citation_precision(cited, item["expected_chunks"])
        row["cite_recall"] = m.citation_recall(cited, item["expected_chunks"])
    else:
        row["correct"] = declined  # the right behaviour is to decline
    if not declined:
        row["numbers_grounded"] = m.numbers_grounded(final.answer, [by_id[c] for c in cited if c in by_id])
    return row


def summarise(rows: list[dict[str, Any]]) -> dict[str, float]:
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    answered = [r for r in rows if r["status"] == "answered"]
    prec = [r["cite_precision"] for r in ans if r.get("cite_precision") is not None]
    lat = [r["latency_s"] for r in rows]
    return {
        "answerable_correct": avg([float(r["correct"]) for r in ans]),
        "fact_match": avg([r["fact_match"] for r in ans]),
        "judge_score_0_5": avg([float(r["judge"]) for r in rows]),
        "correct_refusal_rate": avg([float(r["correct"]) for r in una]),
        "citation_precision": avg(prec),
        "citation_recall": avg([r["cite_recall"] for r in ans]),
        "numbers_grounded": avg([float(r["numbers_grounded"]) for r in answered]),
        "retry_rate": avg([float(r["retries"] > 0) for r in rows]),
        "latency_p50_s": m.percentile(lat, 0.5),
        "latency_p95_s": m.percentile(lat, 0.95),
        "tokens_per_q": avg([float(r["input_tokens"] + r["output_tokens"]) for r in rows]),
        "llm_calls_per_q": avg([float(r["llm_calls"]) for r in rows]),
    }


def render_report(
    provider: str,
    settings: Settings,
    retr: dict[str, dict[str, float]],
    summ: dict[str, float],
    rows: list[dict[str, Any]],
    k: int,
) -> str:
    mock = provider == "mock"
    out = ["# Evaluation report", ""]
    if mock:
        out += [
            "> **Mock mode.** The LLM is a deterministic lexical heuristic (`filings_agent/mock.py`), "
            "so the end-to-end and judge numbers verify the pipeline and metrics, not model quality. "
            "Retrieval numbers are real for the local hashing embedder. Token counts are estimates "
            "(chars/4). Run with a real provider for meaningful answer-quality results.",
            "",
        ]
    model = {"anthropic": settings.anthropic_model, "openai": settings.openai_model}.get(provider, "mock")
    out += [
        f"- Provider/model: `{provider}` / `{model}`",
        f"- Embeddings: `{settings.embeddings}`",
        f"- Questions: {len(rows)} ({sum(r['answerable'] for r in rows)} answerable, "
        f"{sum(not r['answerable'] for r in rows)} unanswerable), top_k={k}",
        "",
        "## Retrieval (answerable questions, retriever only)",
        "",
        f"| mode | recall@1 | recall@{k} | MRR |",
        "|---|---|---|---|",
    ]
    for mode, v in retr.items():
        out.append(f"| {mode} | {v['recall@1']:.2f} | {v[f'recall@{k}']:.2f} | {v['mrr']:.2f} |")

    def pct(x: float) -> str:
        return f"{x:.0%}"

    out += [
        "",
        "## End-to-end",
        "",
        "| metric | value |",
        "|---|---|",
        f"| answerable questions answered correctly (all facts match) | {pct(summ['answerable_correct'])} |",
        f"| mean fact match | {summ['fact_match']:.2f} |",
        f"| mean LLM-judge score (0-5){' (mock proxy)' if mock else ''} | {summ['judge_score_0_5']:.2f} |",
        f"| unanswerable questions correctly declined | {pct(summ['correct_refusal_rate'])} |",
        f"| citation precision | {pct(summ['citation_precision'])} |",
        f"| citation recall | {pct(summ['citation_recall'])} |",
        f"| answers whose numbers all appear in cited chunks | {pct(summ['numbers_grounded'])} |",
        f"| questions needing a retrieval retry | {pct(summ['retry_rate'])} |",
        f"| latency p50 / p95 | {summ['latency_p50_s'] * 1000:.0f} ms / {summ['latency_p95_s'] * 1000:.0f} ms |",
        f"| LLM calls per question | {summ['llm_calls_per_q']:.1f} |",
        f"| tokens per question{' (estimated)' if mock else ''} | {summ['tokens_per_q']:.0f} |",
    ]
    price_in, price_out = os.environ.get("PRICE_IN_PER_MTOK"), os.environ.get("PRICE_OUT_PER_MTOK")
    if price_in and price_out and not mock:
        cost = avg(
            [
                (r["input_tokens"] * float(price_in) + r["output_tokens"] * float(price_out)) / 1e6
                for r in rows
            ]
        )
        out.append(f"| cost per question (USD, from PRICE_*_PER_MTOK env) | {cost:.4f} |")
    out += [
        "",
        "## Per-question results",
        "",
        "| id | status | correct | judge | cited | retries | latency |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        out.append(
            f"| {r['id']} | {r['status']} | {'yes' if r['correct'] else '**no**'} | {r['judge']} | "
            f"{', '.join(r['cited']) or '-'} | {r['retries']} | {r['latency_s'] * 1000:.0f} ms |"
        )
    return "\n".join(out) + "\n"


def main() -> None:
    configure_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default=None, help="mock (default) | anthropic | openai")
    ap.add_argument("--out", default=str(ROOT / "reports" / "eval_report.md"))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    # Evals default to the offline mock unless a provider is requested explicitly.
    settings = dataclasses.replace(Settings.from_env(), provider=args.provider or "mock", hitl=False)
    provider = settings.resolved_provider()
    items = load_dataset()[: args.limit]
    deps = Deps(make_llm(settings), HybridRetriever.load(settings), settings)
    graph = build_graph(deps)
    retr = retrieval_eval(deps.retriever, items, settings.top_k)
    rows = [run_item(graph, deps, i) for i in items]
    summ = summarise(rows)
    report = render_report(provider, settings, retr, summ, rows, settings.top_k)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    out.with_suffix(".json").write_text(
        json.dumps({"retrieval": retr, "summary": summ, "rows": rows}, indent=2)
    )
    print(report)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
