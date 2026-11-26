PY ?= .venv/bin/python

.PHONY: install ingest test lint typecheck eval demo hitl clean

install:
	python3 -m venv .venv
	$(PY) -m pip install -e ".[dev]"

ingest:
	$(PY) -m filings_agent.ingest

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

typecheck:
	$(PY) -m mypy filings_agent evals

# Offline mock LLM by default; use `make eval PROVIDER=anthropic` for a real model.
eval: ingest
	$(PY) -m evals.run --provider $(or $(PROVIDER),mock)

# Uses Anthropic/OpenAI if ANTHROPIC_API_KEY/OPENAI_API_KEY is set, else the offline mock.
demo: ingest
	$(PY) -m filings_agent.cli demo

# Low-confidence answers pause for terminal approval.
hitl: ingest
	HITL=1 HITL_THRESHOLD=0.99 $(PY) -m filings_agent.cli ask "What was Halcyon's gross margin in fiscal 2024?" --hitl

clean:
	rm -rf data/index .pytest_cache .mypy_cache .ruff_cache
