.PHONY: test lint typecheck demo serve deploy clean

PYTHONPATH := src

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -p "test_*.py" -v

pytest:
	uv run pytest -v

lint:
	uv run ruff check src tests

typecheck:
	uv run mypy src

demo:
	DEMO_MODE=true PYTHONPATH=$(PYTHONPATH) python3 -m ring_summarizer.cli seed-demo --date 2026-12-02
	DEMO_MODE=true PYTHONPATH=$(PYTHONPATH) python3 -m ring_summarizer.cli generate-report --date 2026-12-02

serve:
	DEMO_MODE=true PYTHONPATH=$(PYTHONPATH) uvicorn ring_summarizer.app:create_app --factory --reload --port 8080

deploy:
	flyctl deploy --remote-only

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist src/*.egg-info
