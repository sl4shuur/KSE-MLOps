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
