# Evaluation report

> **Mock mode.** The LLM is a deterministic lexical heuristic (`filings_agent/mock.py`), so the end-to-end and judge numbers verify the pipeline and metrics, not model quality. Retrieval numbers are real for the local hashing embedder. Token counts are estimates (chars/4). Run with a real provider for meaningful answer-quality results.

- Provider/model: `mock` / `mock`
- Embeddings: `hash`
- Questions: 24 (21 answerable, 3 unanswerable), top_k=5

## Retrieval (answerable questions, retriever only)

| mode | recall@1 | recall@5 | MRR |
|---|---|---|---|
| bm25 | 0.95 | 0.98 | 0.98 |
| dense | 0.90 | 0.98 | 0.93 |
| hybrid | 0.90 | 0.98 | 0.94 |

## End-to-end

| metric | value |
|---|---|
| answerable questions answered correctly (all facts match) | 86% |
| mean fact match | 0.90 |
| mean LLM-judge score (0-5) (mock proxy) | 4.54 |
| unanswerable questions correctly declined | 100% |
| citation precision | 95% |
| citation recall | 93% |
| answers whose numbers all appear in cited chunks | 100% |
| questions needing a retrieval retry | 17% |
| latency p50 / p95 | 3 ms / 4 ms |
| LLM calls per question | 3.9 |
| tokens per question (estimated) | 1233 |

## Per-question results

| id | status | correct | judge | cited | retries | latency |
|---|---|---|---|---|---|---|
| q01 | answered | yes | 5 | HALC-RF-01 | 0 | 5 ms |
| q02 | answered | yes | 5 | HALC-RF-03 | 0 | 3 ms |
| q03 | answered | yes | 5 | HALC-MDA-01 | 0 | 3 ms |
| q04 | answered | yes | 5 | HALC-MDA-01 | 0 | 2 ms |
| q05 | answered | yes | 5 | HALC-RF-05 | 0 | 2 ms |
| q06 | answered | yes | 5 | HALC-MDA-03 | 0 | 2 ms |
| q07 | answered | yes | 5 | HALC-MDA-03 | 0 | 2 ms |
| q08 | answered | yes | 5 | MRFH-RF-01 | 0 | 3 ms |
| q09 | answered | yes | 5 | MRFH-RF-01 | 0 | 3 ms |
| q10 | answered | yes | 5 | MRFH-RF-02 | 0 | 3 ms |
| q11 | answered | **no** | 2 | MRFH-RF-04 | 0 | 2 ms |
| q12 | answered | yes | 5 | MRFH-MDA-01 | 0 | 3 ms |
| q13 | answered | yes | 5 | MRFH-MDA-02 | 0 | 3 ms |
| q14 | answered | yes | 5 | MRFH-MDA-01 | 0 | 3 ms |
| q15 | answered | yes | 5 | VGEC-RF-01 | 0 | 3 ms |
| q16 | answered | yes | 5 | VGEC-RF-02 | 0 | 2 ms |
| q17 | answered | yes | 5 | VGEC-RF-03 | 0 | 3 ms |
| q18 | answered | **no** | 0 | HALC-MDA-03 | 1 | 4 ms |
| q19 | answered | yes | 5 | VGEC-MDA-02 | 0 | 2 ms |
| q20 | answered | yes | 5 | VGEC-MDA-03 | 0 | 2 ms |
| q21 | answered | **no** | 2 | VGEC-MDA-01 | 0 | 2 ms |
| q22 | insufficient_evidence | yes | 5 | - | 1 | 2 ms |
| q23 | insufficient_evidence | yes | 5 | - | 1 | 2 ms |
| q24 | insufficient_evidence | yes | 5 | - | 1 | 2 ms |
