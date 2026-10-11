# Crypto Signal Classification

An educational MLOps project for classifying cryptocurrency market conditions into `LONG`, `SHORT`, or `NONE` signals for Bitcoin (BTC), Ethereum (ETH), and Solana (SOL).

The goal is to demonstrate a reproducible ML lifecycle: data ingestion, feature engineering, training, experiment tracking, model registry, deployment, monitoring, drift detection, and automated workflows. Trading profitability is not the primary objective.

## Current status

Lab requirements are available in [docs/labs](docs/labs).

## Local setup

Requires Python 3.13, Git, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sl4shuur/KSE-MLOps.git
cd KSE-MLOps
uv sync --locked
cp .env.example .env
```

Run application initialization or view CLI help:

```bash
uv run crypto-signals
uv run crypto-signals --help
```

## Development checks

```bash
uv run --group test ruff check .
uv run --group test ruff format --check .
uv run --group test python -m pytest -q
```
