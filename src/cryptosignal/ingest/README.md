# Ingestion and raw data

`crypto-ingest` downloads public 5-minute Bybit USDT futures candles for BTCUSDT, ETHUSDT, or SOLUSDT. No API key is needed.

```bash
uv run crypto-ingest --symbol BTCUSDT --start 2024-11-01 --end 2026-11-01
```

Dates accept ISO format or `DD.MM.YYYY`, with optional time. Missing time means midnight and a missing timezone means UTC. Bounds must fall on 5-minute boundaries; the start is included and the end is excluded. Only closed candles are allowed.

Each interval becomes one Parquet file under `data.directory` from `config.yaml` (default `data/raw`). A rerun replaces the same file. Missing bars, duplicates, or invalid prices fail before saving, and a failed download or write keeps the previous file.

## Versioning with DVC

The committed `minio` remote stores the raw data at `s3://dvc/raw` through `http://127.0.0.1:9000`. The commands read the MinIO keys from `.env`.

```bash
make data-version
```

```bash
make data-push
```

Commit the updated `data/raw.dvc` with the code; never commit the Parquet files or `.env`. On a clean clone, start the services and retrieve the data:

```bash
make data-pull
```

`data/raw.dvc` holds the dataset checksum. The Stage 2 dataset `[2024-11-01, 2026-11-01)` for three coins has `md5: a8ad6d30a579693a1d0852f9e6a20e12.dir`: 3 files, 25,028,986 bytes. It is under 200 MB, so it is not sampled. A pull on a clean clone fetched these 3 files and matched the hash.
