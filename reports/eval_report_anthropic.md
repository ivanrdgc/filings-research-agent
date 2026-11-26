# Evaluation report

- Provider/model: `anthropic` / `claude-sonnet-5-5`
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
| answerable questions answered correctly (all facts match) | 100% |
| mean fact match | 1.00 |
| mean LLM-judge score (0-5) | 4.96 |
| unanswerable questions correctly declined | 100% |
| citation precision | 100% |
| citation recall | 100% |
| answers whose numbers all appear in cited chunks | 95% |
| questions needing a retrieval retry | 8% |
| latency p50 / p95 | 6175 ms / 9191 ms |
| LLM calls per question | 3.8 |
| tokens per question | 4049 |

## Per-question results

| id | status | correct | judge | cited | retries | latency |
|---|---|---|---|---|---|---|
| q01 | answered | yes | 5 | HALC-RF-01 | 0 | 7280 ms |
| q02 | answered | yes | 5 | HALC-RF-03 | 0 | 7318 ms |
| q03 | answered | yes | 5 | HALC-MDA-01 | 0 | 7299 ms |
| q04 | answered | yes | 5 | HALC-MDA-01 | 0 | 7902 ms |
| q05 | answered | yes | 5 | HALC-RF-05 | 0 | 4454 ms |
| q06 | answered | yes | 5 | HALC-MDA-03 | 0 | 6864 ms |
| q07 | answered | yes | 5 | HALC-MDA-03 | 0 | 6163 ms |
| q08 | answered | yes | 5 | MRFH-RF-01 | 0 | 7343 ms |
| q09 | answered | yes | 5 | MRFH-RF-01 | 0 | 6605 ms |
| q10 | answered | yes | 5 | MRFH-RF-02 | 0 | 4469 ms |
| q11 | answered | yes | 5 | MRFH-RF-04 | 0 | 5327 ms |
| q12 | answered | yes | 5 | MRFH-MDA-01 | 0 | 10481 ms |
| q13 | answered | yes | 5 | MRFH-MDA-02 | 0 | 9191 ms |
| q14 | answered | yes | 5 | MRFH-MDA-01 | 0 | 6156 ms |
| q15 | answered | yes | 5 | VGEC-RF-01 | 0 | 8224 ms |
| q16 | answered | yes | 5 | VGEC-RF-02 | 0 | 5340 ms |
| q17 | answered | yes | 5 | VGEC-RF-03 | 0 | 5075 ms |
| q18 | answered | yes | 5 | VGEC-MDA-02 | 0 | 8364 ms |
| q19 | answered | yes | 5 | VGEC-MDA-02 | 0 | 4609 ms |
| q20 | answered | yes | 4 | VGEC-MDA-03 | 0 | 6067 ms |
| q21 | answered | yes | 5 | VGEC-MDA-01, HALC-MDA-02 | 0 | 6019 ms |
| q22 | insufficient_evidence | yes | 5 | - | 1 | 3664 ms |
| q23 | insufficient_evidence | yes | 5 | - | 1 | 6175 ms |
| q24 | insufficient_evidence | yes | 5 | - | 0 | 1520 ms |
