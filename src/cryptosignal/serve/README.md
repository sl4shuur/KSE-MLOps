# Serving on Minikube

Two FastAPI services run in the `cryptosignal` namespace next to an in-cluster MLflow server. Both load what they need in the background and report ready only when they can answer.

| File | Contents |
| --- | --- |
| `ml_app.py` | ML service: loads `signal-classifier@champion` from the registry by alias, refuses a model trained with another feature setup, answers `/predict`, logs every request, and handles the rollback webhook |
| `news_app.py` | LLM service: the Lab 3 news strategy behind `/decide`; retrieval runs in the pod, the model stays on the Groq API |
| `health.py` | The shared readiness contract: `/health/live`, and `/health/ready` with 503 until loaded |
| `predictions.py` | The request schema and the `predictions` table, the current window of the drift job |
| `registry.py` | Alias moves: promotion by the owner, rollback by the drift alert |
| `cli.py` | `crypto-serve check`, `smoke`, `replay`, and `promote` |

## Endpoints

| Service | Endpoint | Answer |
| --- | --- | --- |
| `ml-service` | `POST /predict` | Signal, class probabilities, and model version for one feature row |
| `ml-service` | `POST /alerts/rollback` | Grafana webhook; moves `champion` back to `previous` once per alerted version |
| `news-service` | `POST /decide` | Coin, signal, reason, and retrieved news IDs for one news item |
| both | `GET /health/live`, `GET /health/ready`, `GET /metrics` | Liveness, readiness (503 until loaded), Prometheus metrics |

Every `/predict` call is written to the warehouse table `predictions` with `received_at` (service clock), `decision_time` (the candle), symbol, strategy, feature version, the features, the prediction, and the model version. The drift job cuts its window on `received_at`, because replayed candles are old.

## Commands

Bring the system up; it starts Minikube if needed, attaches the compose stores to its network, checks the prerequisites, builds and loads the images tagged with the commit, deploys, and sends a smoke request:

```bash
make up
```

On a new machine the stores are empty, so run these first; `make up` names any that are missing:

```bash
make infra-up
make data-pull
make train ALIAS=champion
make news-index
make etl-run DAY=2026-12-10
```

Replay one ETL day through `/predict` from inside the cluster, unchanged or with `relative_volume` doubled in 30% of rows:

```bash
make replay DAY=2026-12-10
make replay DAY=2026-12-10 SHIFT=relative_volume
```

Serve another registered version without rebuilding an image; the old one becomes `previous`, and the drift reference of the new one is built:

```bash
make promote VERSION=3
```

Open a service on the host, for example Grafana on <http://127.0.0.1:3000>:

```bash
kubectl --namespace cryptosignal port-forward svc/grafana 3000:3000
```

> [!NOTE]
> Images are built by the host Docker and loaded with `minikube image load`. Building inside the node made the build compete with running pods for its memory and stalled the node.
