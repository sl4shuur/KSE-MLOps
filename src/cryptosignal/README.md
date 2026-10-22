# Source code structure

Shared files stay at the top: `config.py` (typed settings), `log.py` (Loguru setup), `cli_common.py` (Rich-Click settings and date parsing), and `core/models.py` (domain types).

| Module | Contents | Entry point |
| --- | --- | --- |
| `ingest/` | `bybit.py` downloads and checks Bybit candles; `cli.py` saves an interval to Parquet | `crypto-ingest` -> `cryptosignal.ingest.cli:ingest` |
| `dataset/` | `features.py`, `labels.py`, and `split.py`, shared by ETL, training, and inference | — |
| `etl/` | `steps.py` with the daily Airflow ETL steps and `warehouse.py` with the PostgreSQL tables | `dags/market_data.py` |
