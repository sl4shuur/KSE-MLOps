.PHONY: setup lint infra-up infra-down data-version data-push data-pull pipeline-run

export MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD := false

setup:
	uv sync --locked --group test --group data --group airflow

lint:
	uv run --locked --group test ruff check .
	uv run --locked --group test ruff format --check .

infra-up:
	docker compose up -d --build --wait

infra-down:
	docker compose down

# DVC with an S3-compatible remote: https://doc.dvc.org/user-guide/data-management/remote-storage/amazon-s3
data-version:
	uv run --locked --group data dvc add data/raw

data-push:
	uv run --env-file .env --locked --group data dvc push

data-pull:
	uv run --env-file .env --locked --group data dvc pull

# Run the daily DAG for one UTC day (logical date = data interval start); BREAK=true breaks the batch.
# Backfill CLI: https://airflow.apache.org/docs/apache-airflow/3.3.1/core-concepts/backfill.html#example
DAY ?= 2026-10-30
BREAK ?= false
pipeline-run:
	docker compose exec airflow airflow dags unpause market_data
	docker compose exec airflow airflow backfill create --dag-id market_data \
		--from-date $(DAY) --to-date $(DAY) --reprocess-behavior completed \
		--dag-run-conf '{"break_batch": $(BREAK)}'
