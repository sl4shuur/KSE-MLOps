# Crypto Signal Classification

`LONG`, `SHORT`, or `NONE` signals for BTC, ETH, and SOL USDT futures from Bybit market data, with orders on a demo account only. The goal is a repeatable MLOps process, not profit.

See the [design](docs/design.md), [glossary](GLOSSARY.md), [lab requirements](docs/labs), [source structure](src/cryptosignal/README.md), and [local services](infra/README.md).

## Quick start

Requires Python 3.13, Git, Make, [uv](https://docs.astral.sh/uv/), and Docker with Compose.

```bash
git clone https://github.com/sl4shuur/KSE-MLOps.git
cd KSE-MLOps
cp .env.example .env
make setup
make infra-up
make data-pull
```

Set a local MinIO password in `.env` before `make infra-up`.

> [!IMPORTANT]
> MinIO and MLflow run locally, and their data lives in Docker volumes on the owner's machine. The dataset hash and the registered run in this repository exist there and are shown during the defense. On another machine, a new Compose stack starts empty: `make data-pull` and `make reproduce` need a copy of those volumes, or new data from `crypto-ingest` and a new `make train` run, which give their own hash and run ID.

| Task | Command | Details |
| --- | --- | --- |
| Download candles | `uv run crypto-ingest --help` | [ingest](src/cryptosignal/ingest/README.md) |
| Run the daily pipeline | `make etl-run DAY=2026-10-30` | [etl](src/cryptosignal/etl/README.md) |
| Train and register | `make train ALIAS=champion` | [train](src/cryptosignal/train/README.md) |
| Reproduce a run | `make reproduce RUN=<run_id>` | [train](src/cryptosignal/train/README.md) |
| Rebuild the news index | `make news-index` | [news](src/cryptosignal/news/README.md) |
| Evaluate the LLM strategy | `make news-eval TOP_K=3` | [news](src/cryptosignal/news/README.md) |
| Bring the cluster up | `make up` | [serve](src/cryptosignal/serve/README.md) |
| Replay a day, optionally shifted | `make replay DAY=2026-12-10 SHIFT=relative_volume` | [serve](src/cryptosignal/serve/README.md) |
| Serve another model version | `make promote VERSION=3` | [serve](src/cryptosignal/serve/README.md) |
| Drift reference of a version | `make reference VERSION=3` | [monitor](src/cryptosignal/monitor/README.md) |
| Ask the agent | `make agent-ask Q="What does the model say about ETH?"` | [agent](src/cryptosignal/agent/README.md) |
| Evaluate the agent | `make agent-eval` | [agent](src/cryptosignal/agent/README.md#evaluation) |
| Lint and test | `make lint` and `uv run --locked --group test python -m pytest -q` | Pre-commit and CI run `make lint` |

## Cluster

`make up` needs Minikube 1.33.1 and kubectl 1.30, and the stores from the quick start filled (`make train ALIAS=champion`, `make reference`, `make news-index`, and one `make etl-run`); it names whatever is missing. On a fresh clone, after `make setup` and with those stores filled, it took 354 s from no Minikube cluster to a smoke answer, with Docker layers already cached; the first image build also downloads the Python dependencies. The cluster then looks like this:

```text
$ kubectl --namespace cryptosignal get pods,svc
NAME                                READY   STATUS      RESTARTS   AGE
pod/grafana-6c96c45f8f-pmkvp        1/1     Running     0          6m41s
pod/ml-service-55f767b66-vhjh2      1/1     Running     0          8m7s
pod/mlflow-7568fdb6fc-k6q2n         1/1     Running     0          29m
pod/news-service-6b86fbcb9f-w8zcl   1/1     Running     0          29m
pod/prometheus-7d7964497b-7tt5d     1/1     Running     0          29m
pod/pushgateway-6cff6d6df9-wpxfj    1/1     Running     0          29m

NAME                   TYPE        CLUSTER-IP       EXTERNAL-IP   PORT(S)    AGE
service/grafana        ClusterIP   10.108.187.186   <none>        3000/TCP   29m
service/minio          ClusterIP   10.102.241.125   <none>        9000/TCP   29m
service/ml-service     ClusterIP   10.103.232.64    <none>        80/TCP     29m
service/mlflow         ClusterIP   10.102.44.7      <none>        5000/TCP   29m
service/news-service   ClusterIP   10.103.26.46     <none>        80/TCP     29m
service/postgres       ClusterIP   10.108.137.107   <none>        5432/TCP   29m
service/prometheus     ClusterIP   10.102.214.145   <none>        9090/TCP   29m
service/pushgateway    ClusterIP   10.105.68.99     <none>        9091/TCP   29m
```

The drift CronJob `drift-monitor` runs every 5 minutes. Open Grafana with `kubectl --namespace cryptosignal port-forward svc/grafana 3000:3000` and sign in as `admin` with `GRAFANA_ADMIN_PASSWORD` from `.env`. Design section 7.3 has the measured latency, the missing-model test, the alias promotion, the drift replay, and the alert.

## Configuration

Public settings are in `config.yaml`; secrets are in the untracked `.env`. Environment variables override both with the `CSS_` prefix and `__` nesting, for example `CSS_LOGGING__LEVEL=DEBUG`. Print the resolved settings:

```bash
uv run src/cryptosignal/config.py
```

## Maturity scorecard

| Property | Evidence a reviewer checks | Added in | Status |
| --- | --- | --- | --- |
| Repository reproducible from a clean clone | `make setup` and `make lint` succeed on a fresh clone; CI is green | Stage 1 | Setup and lint pass in a fresh source copy; remote CI is pending |
| Design document exists and is current | [docs/design.md](docs/design.md) follows the template | Stage 1 | Updated for Stage 5 |
| Data versioned | `make data-pull` retrieves `data/raw` on a clean clone ([ingest](src/cryptosignal/ingest/README.md#versioning-with-dvc)) | Stage 2 | Done |
| Pipeline idempotent | Two runs of 2026-10-30 give 864 candles and 576 feature rows each ([etl](src/cryptosignal/etl/README.md#evidence)) | Stage 2 | Done |
| Quality gate present | `BREAK=true` fails `quality_check` ([etl](src/cryptosignal/etl/README.md#evidence)) | Stage 2 | Done |
| Experiments tracked | Every MLflow run has parameters, metrics, `dvc_data_hash`, and `git_commit` ([train](src/cryptosignal/train/README.md)) | Stage 2 | Done |
| Model registered with lineage | `signal-classifier@champion` tagged with both, reproduced by `make reproduce` ([train](src/cryptosignal/train/README.md#registered-model)) | Stage 2 | Done |
| LLM component evaluated | 100 labeled news items and 42 retrieval questions; top-k 0/1/3/5 runs with hit rate, MRR, macro-F1, and judge score, one trace per case ([news](src/cryptosignal/news/README.md#results)) | Stage 3 | Done |
| Prompts versioned | `prompts/*.md` SHA-256 on every LLM run ([news](src/cryptosignal/news/README.md)) | Stage 3 | Done |
| Cost and latency recorded | Tokens, USD cost, p50 and p95 per run; USD 0.025 and p95 0.84 s at top-k 3 ([news](src/cryptosignal/news/README.md#results)) | Stage 3 | Done |
| Services containerized | `make images` builds `cryptosignal-ml` and `cryptosignal-news` from the repository, tagged with the commit ([serve](src/cryptosignal/serve/README.md)) | Stage 4 | Done |
| Services deployed with health contracts | Both ready on Minikube; with `CSS_SERVE__MODEL_ALIAS=missing` the pod stays `0/1` and `/health/ready` returns 503 ([design 7.3](docs/design.md#73-performance-benchmarks)) | Stage 4 | Done |
| Monitoring scheduled | `drift-monitor` CronJob every 5 minutes, Pushgateway, Prometheus, Grafana dashboard ([monitor](src/cryptosignal/monitor/README.md)) | Stage 4 | Done; dashboard shown at the defense |
| Drift signal reaches a human | `relative_volume` × 2 in 30% of rows scored 0.241 > 0.2 and the Grafana alert email reached the owner's inbox ([design 6.6](docs/design.md#66-monitoring-and-alarms)) | Stage 4 | Done |
| One command brings the system up | `make up` on a fresh clone: 354 s from no cluster to all pods ready and a smoke answer | Stage 4 | Done |
| Agent traced and evaluated | One MLflow trace per run with every call, its input and output, tokens, cost, and time; 12 tasks run twice at temperature 0 (9/12 and 10/12) and once at 1.0 (10/12); a refusal and a budget stop shown ([agent](src/cryptosignal/agent/README.md#evaluation)) | Stage 5 | Done |
