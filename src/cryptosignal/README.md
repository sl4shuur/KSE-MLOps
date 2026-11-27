# Source code structure

Shared files stay at the top: `config.py` (typed settings), `cli_common.py` (Rich-Click settings, date parsing, and the Loguru setup that importing it applies), `core/custom_logger.py` (standard logging with a SUCCESS level), and `core/models.py` (domain types).

| Module | Contents | Entry point |
| --- | --- | --- |
| [`ingest/`](ingest/README.md) | Download and check Bybit candles; save an interval to Parquet | `crypto-ingest` |
| [`dataset/`](dataset/README.md) | Features, labels, and splits shared by ETL, training, and serving | — |
| [`etl/`](etl/README.md) | Daily Airflow ETL steps and the PostgreSQL warehouse tables | `dags/market_data.py` |
| [`train/`](train/README.md) | Model comparison, MLflow tracking, registration, and reproduction | `crypto-train` |
| [`news/`](news/README.md) | News sources, pgvector retrieval, the LLM strategy, and its evaluation | `crypto-news` |
| [`serve/`](serve/README.md) | The ML and LLM services on Minikube, the request log, and alias moves | `crypto-serve` |
| [`monitor/`](monitor/README.md) | The drift reference and the scheduled drift job | `crypto-monitor` |
| [`agent/`](agent/README.md) | The bounded agent over the news retriever and the ML service, and its evaluation | `crypto-agent` |

## Logging

Modules log with `logger = get_custom_logger(__name__)`; use `logger.success(...)` when a stage finishes well. Command-line tools print these records through Loguru, to the terminal and `logs/app.log`, with a `path:line` that editor terminals open with Ctrl+click. Airflow keeps its own log setup.
