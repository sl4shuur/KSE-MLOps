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
| Lint and test | `make lint` and `uv run --locked --group test python -m pytest -q` | Pre-commit and CI run `make lint` |

## Configuration

Public settings are in `config.yaml`; secrets are in the untracked `.env`. Environment variables override both with the `CSS_` prefix and `__` nesting, for example `CSS_LOGGING__LEVEL=DEBUG`. Print the resolved settings:

```bash
uv run src/cryptosignal/config.py
```

## Maturity scorecard

| Property | Evidence a reviewer checks | Added in | Status |
| --- | --- | --- | --- |
| Repository reproducible from a clean clone | `make setup` and `make lint` succeed on a fresh clone; CI is green | Stage 1 | Setup and lint pass in a fresh source copy; remote CI is pending |
| Design document exists and is current | [docs/design.md](docs/design.md) follows the template | Stage 1 | Updated for Stage 2 |
| Data versioned | `make data-pull` retrieves `data/raw` on a clean clone ([ingest](src/cryptosignal/ingest/README.md#versioning-with-dvc)) | Stage 2 | Done |
| Pipeline idempotent | Two runs of 2026-10-30 give 864 candles and 576 feature rows each ([etl](src/cryptosignal/etl/README.md#evidence)) | Stage 2 | Done |
| Quality gate present | `BREAK=true` fails `quality_check` ([etl](src/cryptosignal/etl/README.md#evidence)) | Stage 2 | Done |
| Experiments tracked | Every MLflow run has parameters, metrics, `dvc_data_hash`, and `git_commit` ([train](src/cryptosignal/train/README.md)) | Stage 2 | Done |
| Model registered with lineage | `signal-classifier@champion` tagged with both, reproduced by `make reproduce` ([train](src/cryptosignal/train/README.md#registered-model)) | Stage 2 | Done |
