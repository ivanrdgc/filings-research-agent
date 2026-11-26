import numpy as np

from filings_agent.embeddings import HashingEmbedder
from filings_agent.retrieval import HybridRetriever


def ids(hits) -> list[str]:  # type: ignore[no-untyped-def]
    return [h.chunk.id for h in hits]


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    e = HashingEmbedder()
    a, b = e.embed(["fuel prices rose"]), e.embed(["fuel prices rose"])
    assert np.array_equal(a, b)
    assert abs(float(np.linalg.norm(a[0])) - 1.0) < 1e-5


def test_hybrid_finds_expected_chunk(retriever: HybridRetriever) -> None:
    assert ids(retriever.search("Kestrel Drives servo motor supplier", 3))[0] == "HALC-RF-01"
    assert "MRFH-RF-02" in ids(retriever.search("driver turnover truckload", 3))


def test_ticker_filter_restricts_results(retriever: HybridRetriever) -> None:
    hits = retriever.search("net income per diluted share", 5, tickers=["VGEC"])
    assert hits and all(h.chunk.ticker == "VGEC" for h in hits)


def test_all_modes_return_scored_results(retriever: HybridRetriever) -> None:
    for mode in ("bm25", "dense", "hybrid"):
        hits = retriever.search("dividend per share", 3, mode=mode)  # type: ignore[arg-type]
        assert len(hits) == 3 and hits[0].score >= hits[-1].score


def test_no_lexical_match_returns_nothing() -> None:
    from filings_agent.config import Settings

    r = HybridRetriever.from_dir(Settings())
    assert r.search("zzzz qqqq", 3, mode="bm25") == []
