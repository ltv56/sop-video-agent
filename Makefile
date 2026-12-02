PY ?= python

.PHONY: install lint typecheck test check run

install:
	$(PY) -m pip install -e ".[dev,data]"

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

typecheck:
	$(PY) -m mypy

test:
	$(PY) -m pytest

check: lint typecheck test

run:
	$(PY) -m uvicorn sop_video_agent.api:app --reload
