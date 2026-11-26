.PHONY: setup lint infra-up infra-down data-version data-push data-pull etl-run train reproduce news-collect news-index news-eval agent-ask agent-eval up down cluster images deploy smoke reference replay promote

export MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD := false
# MLflow 3.16 prints an AI-assistant hint on import
export MLFLOW_DISABLE_AGENT_HINT := 1

setup:
	uv sync --locked --group test --group data --group airflow --group train --group rag --group serve --group monitor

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

# Lab 5 agent; the ML service must be reachable at agent.predict_url, see the agent README.
AGENT := uv run --env-file .env --locked --group data --group train --group rag --group serve --group monitor crypto-agent

agent-ask:
	$(AGENT) ask "$(Q)" $(if $(AS_OF),--as-of $(AS_OF)) $(if $(UNAVAILABLE),--unavailable $(UNAVAILABLE)) $(if $(MAX_TOOL_CALLS),--max-tool-calls $(MAX_TOOL_CALLS))

agent-eval:
	$(AGENT) eval $(if $(TEMPERATURE),--temperature $(TEMPERATURE))

# Lab 4 cluster: compose stores on Minikube's Docker network, services and MLflow in Minikube.
NAMESPACE := cryptosignal
KUBE := kubectl --namespace $(NAMESPACE)
# Images are tagged with the commit; uncommitted changes are marked so a tag never lies.
TAG := $(shell git rev-parse --short HEAD)$(shell test -z "$$(git status --porcelain)" || echo -dirty)
SERVE := uv run --env-file .env --locked --group data --group train --group serve --group monitor crypto-serve
STORES := docker compose -f compose.yaml -f compose.minikube.yaml
STORE_IP = docker inspect -f '{{(index .NetworkSettings.Networks "minikube").IPAddress}}'

up:
	@start=$$(date +%s); \
	$(MAKE) --no-print-directory cluster deploy smoke && \
	echo "System up in $$(( $$(date +%s) - start )) s"

down:
	$(KUBE) delete --ignore-not-found -k infra/k8s
	minikube stop

# Minikube start flags: https://minikube.sigs.k8s.io/docs/commands/start/
cluster:
	minikube status >/dev/null 2>&1 || minikube start --driver=docker --kubernetes-version=v1.30.0 --memory=6144 --cpus=4
	$(STORES) up -d --build --wait
	$(SERVE) check

# Built by the host Docker, then loaded into Minikube, so a build never competes with running pods
# for the node's memory and the cluster needs no registry: https://minikube.sigs.k8s.io/docs/handbook/pushing/
images:
	docker build -t cryptosignal-ml:$(TAG) -f infra/serve/Dockerfile .
	docker build -t cryptosignal-news:$(TAG) -f infra/news/Dockerfile .
	docker build -t cryptosignal-mlflow:$(TAG) infra/mlflow
	minikube image load cryptosignal-ml:$(TAG) cryptosignal-news:$(TAG) cryptosignal-mlflow:$(TAG)

# The ConfigMap is the repository's config.yaml; the Secret takes its keys from .env.
deploy: images
	kubectl create namespace $(NAMESPACE) --dry-run=client -o yaml | kubectl apply -f -
	$(KUBE) create configmap cryptosignal-config --from-file=config.yaml --dry-run=client -o yaml | kubectl apply -f -
	set -a && . ./.env && set +a && $(KUBE) create secret generic cryptosignal-secrets \
		--from-literal=AWS_ACCESS_KEY_ID="$$AWS_ACCESS_KEY_ID" \
		--from-literal=AWS_SECRET_ACCESS_KEY="$$AWS_SECRET_ACCESS_KEY" \
		--from-literal=GROQ_API_KEY="$$GROQ_API_KEY" \
		--from-literal=SMTP_HOST="$${SMTP_HOST:-}" \
		--from-literal=SMTP_USER="$${SMTP_USER:-}" \
		--from-literal=SMTP_PASSWORD="$${SMTP_PASSWORD:-}" \
		--from-literal=ALERT_EMAIL="$${ALERT_EMAIL:-}" \
		--from-literal=GRAFANA_ADMIN_PASSWORD="$${GRAFANA_ADMIN_PASSWORD:-admin}" \
		--dry-run=client -o yaml | kubectl apply -f -
	kubectl kustomize infra/k8s \
		| sed -e "s/IMAGE_TAG/$(TAG)/g" \
			-e "s/POSTGRES_IP/$$($(STORE_IP) $$($(STORES) ps -q postgres))/" \
			-e "s/MINIO_IP/$$($(STORE_IP) $$($(STORES) ps -q minio))/" \
		| kubectl apply -f -
	$(KUBE) rollout status deployment --timeout=300s

smoke:
	$(KUBE) exec deploy/ml-service -- crypto-serve smoke --url http://ml-service

# Replay one ETL day through the ML service from inside the cluster; SHIFT=relative_volume doubles it in 30% of rows.
replay:
	$(KUBE) exec deploy/ml-service -- crypto-serve replay --url http://ml-service --day $(DAY) $(if $(SHIFT),--feature $(SHIFT))

# Promotion is an alias move plus a restart, never a rebuild: VERSION=3 serves version 3.
promote:
	$(SERVE) promote --version $(VERSION)
	$(MAKE) --no-print-directory reference VERSION=$(VERSION)
	$(KUBE) rollout restart deployment/ml-service
	$(KUBE) rollout status deployment/ml-service --timeout=300s

# Drift reference of a model version (default: the served alias), built from its own DVC data.
reference:
	uv run --env-file .env --locked --group data --group train --group monitor crypto-monitor reference $(if $(VERSION),--version $(VERSION))
