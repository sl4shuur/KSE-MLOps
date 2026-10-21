.PHONY: setup lint infra-up infra-down data-version data-push data-pull

export MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD := false

setup:
	uv sync --locked --group test --group data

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
