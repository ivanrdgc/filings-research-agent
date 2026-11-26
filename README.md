# Filings Research Agent

A small LangGraph agent that answers questions about company financial filings **with citations**, plus an evaluation suite that measures retrieval, answer correctness, citation quality and groundedness. It is a portfolio-sized project: ~1,400 lines of Python, fully runnable offline.

> **Data note.** SEC EDGAR rejected unauthenticated automated requests when this repo was built, so the bundled corpus (`data/filings/`) is **synthetic**: three fictional companies with 10-K-style *Risk Factors* and *MD&A* excerpts. Nothing in it is real company data. The ingestion code is format-agnostic; to use real filings, drop `.md` files with the same front matter into `data/filings/` and run `make ingest`.

## What it does

```
$ make demo
Q: What share of its servo motor requirements did Kestrel Drives supply to Halcyon Robotics in fiscal 2024?
A: We obtain our precision servo motors from two suppliers, and one of them, Kestrel Drives, supplied approximately 62% of our servo motor requirements in fiscal 2024. [HALC-RF-01]
status=answered confidence=0.95 retries=0
  - [HALC-RF-01] Halcyon Robotics Inc. / 10-K FY2024 / Risk Factors

Q: Who is the chief executive officer of Halcyon Robotics?
A: Insufficient evidence in the indexed filings to answer this question.
status=insufficient_evidence confidence=0.0 retries=1
```

(Output above is from the offline mock LLM, which is extractive and deliberately simple. With `ANTHROPIC_API_KEY` set the same graph runs against Claude.)

## Architecture

```mermaid
flowchart TD
    S([question]) --> P[plan / route]
    P -- refuse --> F
    P -- answer --> R[retrieve: BM25 + dense, RRF]
    R --> G[grade chunks]
    G -- none relevant, attempt 1 --> R
    G -- none relevant, attempt 2 --> F
    G -- relevant --> A[answer with inline citations]
    A --> V[groundedness check]
    V -- unsupported, attempt 1 --> R
    V -- unsupported, attempt 2 --> F
    V -- supported --> H{confidence < threshold<br/>and HITL on?}
    H -- yes --> I[/interrupt: human approve or reject/]
    I --> F
    H -- no --> F[finalize: FinalAnswer]
    F --> E([answer, citations, confidence, status])
```

| Node | Responsibility |
|---|---|
| `plan` | Route (`answer` / `refuse`), pick company tickers (validated against the corpus), write a search query |
| `retrieve` | Hybrid search. First pass uses the planner's company filter; the retry drops the filter and searches twice as wide |
| `grade` | LLM marks each chunk relevant or not; only relevant chunks reach the answer step |
| `answer` | Drafts an answer with `[CHUNK_ID]` after each claim; citations to ids that were not provided are discarded |
| `groundedness` | Checks every claim against the cited chunks. An answer with no valid citation is rejected deterministically, without an LLM call |
| `review` | Computes confidence; if `HITL=1` and it is below `HITL_THRESHOLD`, calls LangGraph `interrupt()` and waits for `Command(resume="approve"\|"reject")` |
| `finalize` | Emits a Pydantic `FinalAnswer` (`answer`, `citations`, `confidence`, `status`, `retries`) |

State is a typed `TypedDict` (`AgentState` in `filings_agent/graph.py`); every node is wrapped to emit one JSON log line with its duration and to append to `state["trace"]`.

## Design decisions and trade-offs

- **Hybrid retrieval (BM25 + dense, fused with reciprocal rank fusion).** Filings are full of exact tokens (figures, names, "fiscal 2024") where BM25 is strong, while questions are often paraphrased, which is where embeddings help. RRF fuses ranks, so no score calibration between the two is needed. Honest caveat: with the offline hashing embedder (lexical, no synonyms) hybrid does not beat BM25 on this small corpus; see the results below. A semantic embedder (`EMBEDDINGS=sbert`) is the intended setup for the dense side.
- **Plain numpy cosine instead of FAISS/Chroma.** The index is a normalised matrix and a dot product. At this scale an ANN library adds a dependency and no speed. The `HybridRetriever` interface is small enough to swap one in.
- **Offline-first embeddings.** Default is a deterministic feature-hashing embedder so tests and CI need no network or model download. `sbert` (local) and `openai` backends are optional extras.
- **Grade-then-answer.** Filtering chunks before generation reduces distraction and gives a cheap early exit: if nothing relevant is retrieved the agent retries once and then declines, without generating.
- **Groundedness loop with a bounded retry.** Generation can sound confident without support. A separate verification pass checks each claim, and failure triggers one wider retrieval. After that the agent returns "insufficient evidence" rather than looping or guessing. The bound (`max_attempts=2`) keeps latency and cost predictable.
- **Deterministic checks plus an LLM judge in evals.** Fact matching and "every number in the answer appears in a cited chunk" are cheap, reproducible and cannot be talked around, but are brittle to paraphrase. The LLM judge (0-5 rubric against reference facts) handles paraphrase but is noisy and costs tokens. The report shows both so disagreement is visible.
- **Structured outputs everywhere.** Each LLM step returns a validated Pydantic model (`with_structured_output`), so graph routing never parses free text.
- **Human-in-the-loop via `interrupt()`.** Requires a checkpointer; the CLI uses an in-memory one. For production use a persistent checkpointer (e.g. SQLite/Postgres).
- **Confidence** is the groundedness check's own 0-1 estimate, minus 0.1 if a retry was needed. It is a heuristic for routing to a human, not a calibrated probability.

## Quick start

```bash
make install     # creates .venv and installs the package with dev tools
make test        # 32 unit tests, no network, no API keys
make eval        # offline mock-LLM evaluation -> reports/eval_report.md
make demo        # sample questions; real model if ANTHROPIC_API_KEY (or OPENAI_API_KEY) is set
make hitl        # human-in-the-loop demo: asks for approve/reject in the terminal
make lint typecheck
```

Real model:

```bash
export ANTHROPIC_API_KEY=...            # read from the environment only
export ANTHROPIC_MODEL=claude-sonnet-5-5   # default; override as needed
make demo
make eval PROVIDER=anthropic            # LLM-as-judge and token counts become real
```

OpenAI: `pip install -e ".[openai]"`, set `OPENAI_API_KEY` and `LLM_PROVIDER=openai`. Other settings are documented in `.env.example`. Tracing is off by default: set `LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY` for LangSmith, or install the `langfuse` extra and set `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY`. Node timings are logged as JSON at `LOG_LEVEL=INFO`.

## Evaluation

`evals/dataset.jsonl` has 24 labelled questions: 21 answerable (expected facts + expected source chunk ids, including one two-company comparison) and 3 unanswerable (the right behaviour is to decline). Metrics:

- **Retrieval:** recall@1/@k and MRR for BM25, dense and hybrid (retriever only, so retrieval is measured independently of generation).
- **Answer correctness:** deterministic fact match (all expected facts present) and an LLM-judge score from 0 to 5.
- **Citations and groundedness:** citation precision/recall against labelled chunks, and a deterministic check that every number in an answer occurs in a cited chunk.
- **Behaviour:** correct-refusal rate on unanswerable questions, retry rate.
- **Cost:** latency p50/p95, LLM calls, tokens per question (and USD if `PRICE_IN_PER_MTOK`/`PRICE_OUT_PER_MTOK` are set).

### Results: Claude (`claude-sonnet-5-5`)

Produced by `make eval PROVIDER=anthropic` on the same synthetic corpus and dataset, with the hashing embedder for the dense side. Full per-question table: [`reports/eval_report_anthropic.md`](reports/eval_report_anthropic.md).

| End-to-end (Claude) | value |
|---|---|
| answerable answered correctly (all facts match) | 100% (21/21) |
| mean LLM-judge score (0-5) | 4.96 |
| unanswerable correctly declined | 100% (3/3) |
| citation precision / recall | 100% / 100% |
| answers with all numbers in cited chunks | 95% |
| questions needing a retry | 8% |
| latency p50 / p95 | 6.2 s / 9.2 s |
| LLM calls / tokens per question | 3.8 / ~4,000 |

Read these with care: the corpus is small (22 chunks) and synthetic, the questions are mostly single-hop, and the judge is the same model family that answers. Near-perfect scores mainly show that the graph, citations and refusal path behave correctly; a harder dataset (multi-hop, tables, real filings) is the next step before claiming quality. The one answer flagged by the "numbers in cited chunks" check is worth reading in the per-question report: the deterministic check is stricter than the judge.

### Results: mock mode only

Produced by `make eval` on the bundled synthetic corpus with the **offline mock LLM** (lexical heuristics) and the hashing embedder. They show the pipeline and metrics work end to end; **they are not a measure of Claude or GPT quality**, and the mock judge is just a fact-presence proxy. Tokens are estimated (chars/4); latency is machine-dependent. Full per-question table: [`reports/eval_report.md`](reports/eval_report.md).

| Retrieval (21 answerable) | recall@1 | recall@5 | MRR |
|---|---|---|---|
| bm25 | 0.95 | 0.98 | 0.98 |
| dense (hashing) | 0.90 | 0.98 | 0.93 |
| hybrid | 0.90 | 0.98 | 0.94 |

| End-to-end (mock LLM) | value |
|---|---|
| answerable answered correctly | 86% |
| unanswerable correctly declined | 100% |
| citation precision / recall | 95% / 93% |
| answers with all numbers in cited chunks | 100% |
| questions needing a retry | 17% |
| LLM calls per question | 3.9 |

The three misses (q11, q18, q21) are limitations of the extractive mock (it quotes a single sentence, so multi-fact and comparison answers are incomplete); a real model should be run through the same harness before drawing any conclusion.

## Layout

```
filings_agent/   config, models (Pydantic), text utils, embeddings, ingest, retrieval,
                 prompts, llm (provider abstraction), mock, observability, graph, cli
evals/           dataset.jsonl, metrics.py (pure functions), run.py (harness + markdown report)
data/filings/    synthetic 10-K-style excerpts (~10 KB)
tests/           chunking, retrieval, graph routing with a scripted fake LLM, HITL, schema, metrics
reports/         committed eval reports (mock mode and Claude)
```

## Limitations

- Synthetic corpus of 22 chunks and a 24-question dataset: enough to exercise the system, far too small for statistically meaningful conclusions. Questions are mostly single-fact lookups; multi-hop and numerical-reasoning questions are under-represented.
- The default embedder is lexical. Real semantic retrieval needs `EMBEDDINGS=sbert` or `openai`; results with those are not included here.
- Groundedness is verified by an LLM (the same model family that generated the answer) plus simple deterministic guards; it can miss subtle errors. Using a different model as verifier would be better.
- No table or XBRL parsing, no cross-filing period handling beyond what the chunk text says, no streaming, no async.
- The in-memory checkpointer does not survive restarts.
- Anthropic/OpenAI code paths are covered by a stubbed-model unit test and by construction checks, but were not exercised against live APIs when this was written.

## Next steps

- Run the evaluation with a semantic embedder (`EMBEDDINGS=sbert`/`openai`) and a harder, multi-hop dataset.
- Ingest real EDGAR filings (with a proper declared User-Agent) and add table-aware chunking.
- Add a reranker stage and a larger dataset with multi-hop and comparison questions.
- Use a different model as groundedness verifier and measure judge/fact-match disagreement.
- Persistent checkpointer and a small API/UI for the review step.

## License

MIT, see `LICENSE`.
