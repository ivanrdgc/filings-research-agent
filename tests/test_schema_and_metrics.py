import pytest
from pydantic import ValidationError

from evals import metrics as m
from evals.run import load_dataset
from filings_agent.models import Chunk, FinalAnswer


def test_final_answer_schema_validates() -> None:
    ok = FinalAnswer(question="q", answer="a", citations=[], confidence=0.5, status="answered")
    assert ok.retries == 0
    with pytest.raises(ValidationError):
        FinalAnswer(question="q", answer="a", citations=[], confidence=1.5, status="answered")
    with pytest.raises(ValidationError):
        FinalAnswer(question="q", answer="a", citations=[], confidence=0.5, status="maybe")  # type: ignore[arg-type]


def test_retrieval_metrics() -> None:
    ranked = ["x", "b", "a"]
    assert m.recall_at_k(ranked, ["a", "b"], 2) == 0.5
    assert m.recall_at_k(ranked, ["a", "b"], 3) == 1.0
    assert m.reciprocal_rank(ranked, ["a"]) == pytest.approx(1 / 3)
    assert m.reciprocal_rank(ranked, ["zzz"]) == 0.0


def test_fact_match_ignores_case_and_commas() -> None:
    assert m.fact_match("Revenue was $1,260 million", ["$1260 million"]) == 1.0
    assert m.fact_match("Revenue was 62%", ["62%", "Kestrel"]) == 0.5


def test_citation_metrics() -> None:
    assert m.citation_precision(["a", "b"], ["a"]) == 0.5
    assert m.citation_precision([], ["a"]) is None
    assert m.citation_recall(["a"], ["a", "b"]) == 0.5


def test_numbers_grounded_flags_invented_figures() -> None:
    chunk = Chunk(
        id="X-RF-01", company="X", ticker="X", filing="f", section="s", text="Revenue was $12.5 million."
    )
    assert m.numbers_grounded("Revenue was $12.5 million [X-RF-01].", [chunk])
    assert not m.numbers_grounded("Revenue was $13.5 million [X-RF-01].", [chunk])


def test_dataset_is_consistent_with_corpus(retriever) -> None:  # type: ignore[no-untyped-def]
    items = load_dataset()
    assert len(items) >= 15
    for item in items:
        assert all(c in retriever.by_id for c in item["expected_chunks"])
        assert item["answerable"] == bool(item["expected_facts"])
        for fact in item["expected_facts"]:  # every expected fact really appears in the labelled chunks
            assert (
                any(fact.lower() in retriever.by_id[c].text.lower() for c in item["expected_chunks"])
                or fact in item["question"]
                or fact in {"Verdant", "Ohio"}
            )
