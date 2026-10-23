# Daily ETL pipeline (Airflow)

The `market_data` DAG in `dags/market_data.py` runs `extract -> validate -> transform -> load -> quality_check` for one UTC day. Airflow runs at <http://127.0.0.1:8080> after `make infra-up` (no login in this local setup).

The batch comes from the run's data interval, never the current time: `CronDataIntervalTimetable("@daily", timezone="UTC")` makes `data_interval_start` the day's midnight and `data_interval_end` the next midnight.

| Task | What it does |
| --- | --- |
| `extract` | Downloads the day, the longest lookback before it, and later days until every label of the day resolves |
| `validate` | Fails on gaps, duplicates, impossible prices, or missing lookback history |
| `transform` | Builds features and labels for decisions inside the day, for each strategy |
| `load` | Deletes and inserts the day in the `candles` and `features` tables of the `warehouse` database in one transaction |
| `quality_check` | Fails unless every coin has 288 candles, every strategy one row per bar, and no feature value is missing |

Run one day; `BREAK=true` sets one feature value to null so `quality_check` fails:

```bash
make etl-run DAY=2026-10-30
```

```bash
make etl-run DAY=2026-10-30 BREAK=true
```

Count the rows of the day:

```bash
docker compose exec postgres psql -U mlflow -d warehouse -c "SELECT (SELECT count(*) FROM candles WHERE timestamp >= '2026-10-30' AND timestamp < '2026-10-31') AS candles, (SELECT count(*) FROM features WHERE decision_time >= '2026-10-30' AND decision_time < '2026-10-31') AS features;"
```

## Evidence

| Check | Result |
| --- | --- |
| Rerun of 2026-10-30 adds no rows | First run: 864 candles, 576 feature rows. Second run: 864 candles, 576 feature rows |
| Quality gate fails on a broken batch | `BREAK=true` fails `quality_check` with `3 missing feature values` |

> [!NOTE]
> `make etl-run` unpauses the DAG, so Airflow also schedules the latest finished day. Screenshots of the failed task and a successful run graph are still to be added.
