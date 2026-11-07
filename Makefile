.PHONY: setup lint infra-up infra-down data-version data-push data-pull etl-run train reproduce news-collect news-index news-eval

export MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD := false
# MLflow 3.16 prints an AI-assistant hint on import
export MLFLOW_DISABLE_AGENT_HINT := 1

setup:
	uv sync --locked --group test --group data --group airflow --group train --group rag

lint:
	uv run --locked --group test ruff check .
	uv run --locked --group test ruff format --check .

infra-up:
	docker compose up -d --build --wait

infra-down:
	docker compose down

# DVC with an S3-compatible remote: https://doc.dvc.org/user-guide/data-management/remote-storage/amazon-s3
data-version:
	uv run --locked --group data dvc add data/raw data/news/rss

data-push:
	uv run --env-file .env --locked --group data dvc push

data-pull:
	uv run --env-file .env --locked --group data dvc pull

# Run the daily DAG for one UTC day (logical date = data interval start); BREAK=true breaks the batch.
# Backfill CLI: https://airflow.apache.org/docs/apache-airflow/3.3.1/core-concepts/backfill.html#example
DAY ?= 2026-10-30
BREAK ?= false
etl-run:
	docker compose exec airflow airflow dags unpause market_data
	docker compose exec airflow airflow backfill create --dag-id market_data \
		--from-date $(DAY) --to-date $(DAY) --reprocess-behavior completed \
		--dag-run-conf '{"break_batch": $(BREAK)}'

# Train on the DVC data version of HEAD and register the model; ALIAS=champion moves that alias to it.
train:
	uv run --env-file .env --locked --group data --group train crypto-train $(if $(ALIAS),--alias $(ALIAS))

# Retrain a logged run from its commit and data version and compare its validation macro-F1.
reproduce:
	uv run --env-file .env --locked --group data --group train crypto-train --reproduce $(RUN)

# News corpus, vector index, and LLM evaluation; TOP_K=0 runs the LLM without retrieval.
NEWS := uv run --env-file .env --locked --group data --group train --group rag crypto-news

news-collect:
	$(NEWS) collect

news-index:
	$(NEWS) index

news-eval:
	$(NEWS) evaluate $(if $(TOP_K),--top-k $(TOP_K))
