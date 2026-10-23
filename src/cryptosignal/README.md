# Source code structure

Shared files stay at the top: `config.py` (typed settings), `core/custom_logger.py` (standard logging with a SUCCESS level; use `get_custom_logger(__name__)`), `cli_common.py` (Rich-Click settings, date parsing, and the Loguru setup that importing it applies), and `core/models.py` (domain types).

| Module | Contents | Entry point |
| --- | --- | --- |
| `ingest/` | `bybit.py` downloads and checks Bybit candles; `cli.py` saves an interval to Parquet | `crypto-ingest` -> `cryptosignal.ingest.cli:ingest` |
| `dataset/` | `features.py`, `labels.py`, and `split.py`, shared by ETL, training, and inference | — |
| `etl/` | `steps.py` with the daily Airflow ETL steps and `warehouse.py` with the PostgreSQL tables | `dags/market_data.py` |
