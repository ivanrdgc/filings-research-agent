"""Structured per-node logging, plus optional LangSmith / Langfuse tracing (off by default)."""

from __future__ import annotations

import functools
import json
import logging
import os
import time
from collections.abc import Callable
from typing import Any

log = logging.getLogger("filings_agent")


def configure_logging(level: str | None = None) -> None:
    logging.basicConfig(
        level=(level or os.environ.get("LOG_LEVEL", "WARNING")).upper(),
        format="%(message)s",
    )


def callbacks() -> list[Any]:
    """LangSmith needs no callback: set LANGSMITH_TRACING=true and LANGSMITH_API_KEY.
    Langfuse is enabled when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set and the package is installed.
    """
    if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
        try:
            from langfuse.langchain import CallbackHandler

            return [CallbackHandler()]
        except ImportError:  # pragma: no cover
            log.warning(json.dumps({"event": "langfuse_not_installed"}))
    return []


def timed_node(name: str, fn: Callable[[Any], dict[str, Any]]) -> Any:
    """Wrap a graph node: log one JSON line with its duration and append it to state['trace']."""

    @functools.wraps(fn)
    def wrapper(state: Any) -> dict[str, Any]:
        start = time.perf_counter()
        update = fn(state)
        ms = round((time.perf_counter() - start) * 1000, 2)
        log.info(json.dumps({"event": "node", "node": name, "ms": ms, "keys": sorted(update)}))
        return {**update, "trace": [{"node": name, "ms": ms}]}

    return wrapper
