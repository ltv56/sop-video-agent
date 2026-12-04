PY ?= python

.PHONY: install lint typecheck test check eval run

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

eval:
	$(PY) -m sop_video_agent eval

run:
	$(PY) -m uvicorn sop_video_agent.api:app --reload
