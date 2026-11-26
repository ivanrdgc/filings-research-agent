"""LLM abstraction. Nodes call `llm.run(task, schema, payload)` and get a validated Pydantic object."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from .config import Settings
from .observability import callbacks
from .prompts import SYSTEM, Task, render

T = TypeVar("T", bound=BaseModel)


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def snapshot(self) -> Usage:
        return Usage(self.calls, self.input_tokens, self.output_tokens)

    def since(self, earlier: Usage) -> Usage:
        return Usage(
            self.calls - earlier.calls,
            self.input_tokens - earlier.input_tokens,
            self.output_tokens - earlier.output_tokens,
        )


class LLM(Protocol):
    usage: Usage

    def run(self, task: Task, schema: type[T], payload: dict[str, Any]) -> T: ...


class LLMError(RuntimeError):
    pass


class LangChainLLM:
    """Wraps any LangChain chat model that supports `with_structured_output`."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.usage = Usage()

    def run(self, task: Task, schema: type[T], payload: dict[str, Any]) -> T:
        structured = self.model.with_structured_output(schema, include_raw=True)
        messages = [("system", SYSTEM[task]), ("human", render(task, payload))]
        out = structured.invoke(messages, config={"callbacks": callbacks(), "run_name": f"llm:{task}"})
        if out.get("parsed") is None:
            raise LLMError(f"{task}: could not parse structured output: {out.get('parsing_error')}")
        meta = getattr(out["raw"], "usage_metadata", None) or {}
        self.usage.calls += 1
        self.usage.input_tokens += int(meta.get("input_tokens", 0))
        self.usage.output_tokens += int(meta.get("output_tokens", 0))
        parsed: T = out["parsed"]
        return parsed


def make_llm(settings: Settings) -> LLM:
    provider = settings.resolved_provider()
    kwargs: dict[str, Any] = {}
    if settings.temperature is not None:
        kwargs["temperature"] = settings.temperature
    if provider == "mock":
        from .mock import MockLLM

        return MockLLM()
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise LLMError("ANTHROPIC_API_KEY is not set")
        kwargs.update(model=settings.anthropic_model, max_tokens=1024)
        return LangChainLLM(ChatAnthropic(**kwargs))
    if provider == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as e:  # pragma: no cover
            raise LLMError("install the extra: pip install -e '.[openai]'") from e
        if not os.environ.get("OPENAI_API_KEY"):
            raise LLMError("OPENAI_API_KEY is not set")
        kwargs.update(model=settings.openai_model)
        return LangChainLLM(ChatOpenAI(**kwargs))
    raise LLMError(f"unknown LLM_PROVIDER: {provider!r}")
