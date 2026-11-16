# Local services

`make infra-up` starts the stack from `compose.yaml`; this folder holds its Dockerfiles and init scripts. All ports listen on `127.0.0.1` only.

| Service | Address | Notes |
| --- | --- | --- |
| MLflow | <http://127.0.0.1:5000> | Metadata in PostgreSQL, artifacts proxied to MinIO; `mlflow/start.py` creates the `mlflow` and `dvc` buckets |
| MinIO console | <http://127.0.0.1:9001> | Sign in with the keys from `.env` |
| PostgreSQL | `127.0.0.1:5432` | User `mlflow`, no password; `postgres/create-databases.sql` adds `airflow` and `warehouse` on a new volume |
| Airflow | <http://127.0.0.1:8080> | `airflow standalone`, image from `airflow/Dockerfile` |

Clients set `MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false`; the Makefile exports it.

> [!NOTE]
> `make infra-down` keeps the volumes. `docker compose down -v` deletes the local databases and object store.

## Minikube (Lab 4)

`k8s/` holds the cluster manifests, applied by `make deploy` through Kustomize: the namespace, Services without selectors for the compose PostgreSQL and MinIO, MLflow, the ML and LLM services, and monitoring (Pushgateway, Prometheus, Grafana, and the `drift-monitor` CronJob). `k8s/monitoring/` holds the Prometheus scrape config and the Grafana data source, dashboard, and alert provisioning. `serve/` and `news/` are the service Dockerfiles.

`compose.minikube.yaml` attaches PostgreSQL and MinIO to Minikube's Docker network. Docker Desktop runs containers in a VM, so a host port on the Minikube gateway does not reach the pods; `make deploy` writes the containers' addresses on that network into the EndpointSlices.
