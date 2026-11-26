"""Typed data structures shared by the graph, the LLM layer and the evals."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    id: str  # e.g. HALC-RF-02 (ticker - section code - paragraph group)
    company: str
    ticker: str
    filing: str
    section: str
    text: str


class Retrieved(BaseModel):
    chunk: Chunk
    score: float


# ---- structured outputs requested from the LLM -------------------------------------------


class Plan(BaseModel):
    """Routing decision made before any retrieval."""

    route: Literal["answer", "refuse"] = Field(
        description="'refuse' for questions that filings cannot answer (advice, predictions)."
    )
    companies: list[str] = Field(default_factory=list, description="Tickers the question is about.")
    search_query: str = Field(description="Query to use for retrieval.")


class ChunkGrade(BaseModel):
    chunk_id: str
    relevant: bool


class GradeResult(BaseModel):
    grades: list[ChunkGrade]


class DraftAnswer(BaseModel):
    answer: str = Field(description="Answer with inline [CHUNK_ID] citations after each claim.")
    cited_chunk_ids: list[str]


class GroundednessResult(BaseModel):
    supported: bool = Field(description="True only if every claim is supported by the cited chunks.")
    unsupported_claims: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class JudgeResult(BaseModel):
    score: int = Field(ge=0, le=5)
    reasoning: str


# ---- final output ------------------------------------------------------------------------


class Citation(BaseModel):
    chunk_id: str
    company: str
    filing: str
    section: str
    snippet: str


class FinalAnswer(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    confidence: float = Field(ge=0.0, le=1.0)
    status: Literal["answered", "insufficient_evidence", "rejected_by_reviewer"]
    retries: int = 0
