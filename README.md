# Crypto Signal Classification

This project will give `LONG`, `SHORT`, or `NONE` signals for BTC, ETH, and SOL futures. It will use real market data from Bybit. Orders will use a demo account, with no real money. The goal is to show a repeatable MLOps process, not to promise profit. Later stages will add news, RAG, and an LLM agent.

## Current status

See the [design](docs/design.md), [glossary](GLOSSARY.md), and [stage requirements](docs/labs).

## Stage 1 maturity scorecard

| Property | Evidence a reviewer checks | Added in | Status |
| --- | --- | --- | --- |
| Repository reproducible from a clean clone | CI is green; `make setup` and `make lint` succeed on a fresh clone | Stage 1 | Setup and lint pass in a fresh source copy; remote CI is pending |
| Design document exists and is current | `docs/design.md` follows the template; every section is filled or marked as an assumption | Stage 1 | In review |

> [!NOTE]
> Before submission, check a clean clone and default-branch CI, confirm topic approval, and apply the required submission tag.

## Local setup

Requires Python 3.13, Git, Make, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sl4shuur/KSE-MLOps.git
cd KSE-MLOps
make setup
cp .env.example .env
```

Run application initialization or view CLI help:

```bash
uv run crypto-signals
uv run crypto-signals --help
```

## Development checks

```bash
make lint
uv run --locked --group test python -m pytest -q
```

Enable checks before each commit:

```bash
uv run --locked --group test pre-commit install
uv run --locked --group test pre-commit run --all-files
```

Pre-commit and GitHub Actions run `make lint`. GitHub Actions runs on each push and pull request.
