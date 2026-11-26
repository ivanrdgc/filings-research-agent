from filings_agent.config import Settings
from filings_agent.ingest import chunk_filing, load_corpus, parse_filing, split_text

RAW = """---
company: Acme Corp.
ticker: ACME
filing: 10-K FY2024
---

## Risk Factors

First risk paragraph.

Second risk paragraph.

## Management's Discussion and Analysis

Revenue was $1.0 million. It grew 5%.
"""


def test_parse_filing_extracts_metadata_and_sections() -> None:
    meta, sections = parse_filing(RAW)
    assert meta["ticker"] == "ACME"
    assert [s for s, _ in sections] == ["Risk Factors", "Management's Discussion and Analysis"]


def test_chunk_ids_and_metadata() -> None:
    chunks = chunk_filing(RAW, max_chars=40)
    assert [c.id for c in chunks] == ["ACME-RF-01", "ACME-RF-02", "ACME-MDA-01"]
    assert all(c.company == "Acme Corp." and c.filing == "10-K FY2024" for c in chunks)
    assert chunks[2].section == "Management's Discussion and Analysis"


def test_small_paragraphs_are_packed_together() -> None:
    assert len(split_text("one.\n\ntwo.\n\nthree.", max_chars=100)) == 1


def test_oversize_paragraph_split_on_sentences_without_losing_text() -> None:
    body = "Alpha sentence one. Beta sentence two. Gamma sentence three."
    parts = split_text(body, max_chars=40)
    assert len(parts) > 1 and all(len(p) <= 40 for p in parts)
    assert " ".join(parts) == body


def test_bundled_corpus_has_unique_ids_and_three_companies() -> None:
    chunks = load_corpus(Settings().data_dir)
    assert len({c.id for c in chunks}) == len(chunks)
    assert {c.ticker for c in chunks} == {"HALC", "MRFH", "VGEC"}
