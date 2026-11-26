from types import SimpleNamespace
from typing import Any

import pytest

from filings_agent.config import Settings
from filings_agent.llm import LangChainLLM, LLMError, make_llm
from filings_agent.models import JudgeResult
from filings_agent.prompts import Task


class StubChatModel:
    """Mimics the part of a LangChain chat model we rely on: with_structured_output(include_raw=True)."""

    def with_structured_output(self, schema: type, include_raw: bool = False) -> Any:
        raw = SimpleNamespace(usage_metadata={"input_tokens": 11, "output_tokens": 3})
        parsed = schema(score=4, reasoning="ok")
        return SimpleNamespace(invoke=lambda messages, config=None: {"raw": raw, "parsed": parsed})


def test_langchain_wrapper_returns_parsed_object_and_tracks_usage() -> None:
    llm = LangChainLLM(StubChatModel())
    payload = {"question": "q", "answerable": True, "expected_facts": ["x"], "answer": "a"}
    out = llm.run(Task.JUDGE, JudgeResult, payload)
    assert out.score == 4
    assert (llm.usage.calls, llm.usage.input_tokens, llm.usage.output_tokens) == (1, 11, 3)


def test_auto_provider_falls_back_to_mock_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert Settings(provider="auto").resolved_provider() == "mock"


def test_anthropic_provider_requires_key_and_uses_env_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMError):
        make_llm(Settings(provider="anthropic"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setenv("ANTHROPIC_MODEL", "my-model")
    llm = make_llm(Settings(provider="anthropic", anthropic_model="my-model"))
    assert isinstance(llm, LangChainLLM) and llm.model.model == "my-model"
