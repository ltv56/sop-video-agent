PY ?= python

.PHONY: install lint typecheck test check eval run api-types web-check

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

# the dashboard's TypeScript types come from the API's OpenAPI schema
api-types:
	$(PY) scripts/openapi.py dashboard/openapi.json
	cd dashboard && npx openapi-typescript openapi.json -o src/api/schema.d.ts

web-check:
	cd dashboard && npm run lint && npm run typecheck && npm test && npm run build
