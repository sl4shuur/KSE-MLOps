.PHONY: setup lint

setup:
	uv sync --locked --group test

lint:
	uv run --locked --group test ruff check .
	uv run --locked --group test ruff format --check .
