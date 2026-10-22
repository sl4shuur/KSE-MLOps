from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
from pybit.unified_trading import HTTP

from cryptosignal.config import PROJECT_ROOT, DataConfig
from cryptosignal.core.models import (
    CANDLE_INTERVAL,
    CANDLE_MINUTES,
    CandleBatch,
    Exchange,
    Symbol,
)
from cryptosignal.ingest.bybit import (
    PAGE_LIMIT,
    BybitCategory,
    _KlineResponse,
    _KlineResult,
    fetch_candles,
    ingest,
)

START = datetime(2025, 1, 1, tzinfo=UTC)
START_MS = int(START.timestamp() * 1000)
CANDLE_MS = int(CANDLE_INTERVAL.total_seconds() * 1000)


class CandleClient(HTTP):
    def __init__(self, defect: str = "") -> None:
        self.defect = defect
        self.calls: list[tuple[int, int]] = []

    def get_kline(self, **kwargs: Any):
        symbol, start, end = kwargs["symbol"], kwargs["start"], kwargs["end"]
        self.calls.append((start, end))
        rows = [
            (stamp, 100.0, 102.0, 99.0, 101.0, 1.0, 100.0)
            for stamp in range(start, end + 1, CANDLE_MS)
        ]
        if self.defect == "gap":
            rows.pop()
        elif self.defect == "duplicate":
            rows[-1] = rows[0]
        elif self.defect == "price":
            rows[0] = (start, 100.0, 98.0, 99.0, 101.0, 1.0, 100.0)
        elif self.defect == "nan":
            rows[0] = (start, float("nan"), 102.0, 99.0, 101.0, 1.0, 100.0)
        response = _KlineResponse(
            retCode=1 if self.defect == "error" else 0,
            retMsg="test",
            result=_KlineResult(
                category=BybitCategory.LINEAR,
                symbol=Symbol.ETHUSDT if self.defect == "symbol" else symbol,
                list=list(reversed(rows)),
            ),
        ).model_dump(by_alias=True)
        if self.defect == "category":
            response["result"]["category"] = "spot"
        elif self.defect == "unknown_symbol":
            response["result"]["symbol"] = "DOGEUSDT"
        return response


def batch(candles: int = 2) -> CandleBatch:
    return CandleBatch(symbol=Symbol.BTCUSDT, start=START, end=START + candles * CANDLE_INTERVAL)


def test_pagination_is_bounded_sorted_and_complete() -> None:
    client = CandleClient()
    candles = fetch_candles(batch(PAGE_LIMIT + 1), client)
    assert len(candles) == PAGE_LIMIT + 1
    assert candles[0].timestamp == START
    assert candles[-1].timestamp == START + PAGE_LIMIT * CANDLE_INTERVAL
    assert client.calls == [
        (START_MS, START_MS + PAGE_LIMIT * CANDLE_MS - 1),
        (START_MS + PAGE_LIMIT * CANDLE_MS, START_MS + (PAGE_LIMIT + 1) * CANDLE_MS - 1),
    ]


@pytest.mark.parametrize(
    "defect", ["gap", "duplicate", "price", "nan", "error", "symbol", "category", "unknown_symbol"]
)
def test_bad_data_does_not_replace_good_file(tmp_path: Path, defect: str) -> None:
    saved = ingest(batch(), tmp_path, CandleClient())
    original = saved.path.read_bytes()
    with pytest.raises(ValueError):
        ingest(batch(), tmp_path, CandleClient(defect))
    assert saved.path.read_bytes() == original


def test_rerun_replaces_same_parquet_file(tmp_path: Path) -> None:
    first = ingest(batch(), tmp_path, CandleClient())
    second = ingest(batch(), tmp_path, CandleClient())
    assert first == second
    table = pq.read_table(first.path)
    assert table.num_rows == 2
    assert table.column("symbol").to_pylist() == ["BTCUSDT", "BTCUSDT"]
    assert table.column("exchange").to_pylist() == ["bybit", "bybit"]
    assert table.column("timestamp").to_pylist() == [START, START + CANDLE_INTERVAL]
    assert len(list(tmp_path.rglob("*.parquet"))) == 1


FUTURE = datetime(2099, 1, 1, tzinfo=UTC)
SECONDS_OFFSET = timezone(timedelta(seconds=30))


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (START.replace(tzinfo=None), START + CANDLE_INTERVAL),
        (START, START + CANDLE_INTERVAL / 2),
        (START + timedelta(seconds=1), START + CANDLE_INTERVAL),
        (
            START.replace(tzinfo=SECONDS_OFFSET),
            (START + CANDLE_INTERVAL).replace(tzinfo=SECONDS_OFFSET),
        ),
        (START + CANDLE_INTERVAL, START),
        (FUTURE, FUTURE + CANDLE_INTERVAL),
    ],
)
def test_invalid_interval(start: datetime, end: datetime) -> None:
    with pytest.raises(ValueError):
        CandleBatch(symbol=Symbol.BTCUSDT, start=start, end=end)


KYIV_OFFSET = timezone(timedelta(hours=2))


def test_offset_is_normalized_to_utc() -> None:
    interval = CandleBatch(
        symbol=Symbol.BTCUSDT,
        start=START.astimezone(KYIV_OFFSET),
        end=(START + 2 * CANDLE_INTERVAL).astimezone(KYIV_OFFSET),
    )
    assert interval == batch()


def test_failed_parquet_write_preserves_previous_file(tmp_path: Path, monkeypatch) -> None:
    saved = ingest(batch(), tmp_path, CandleClient())
    original = saved.path.read_bytes()

    def fail_write(*args, **kwargs):
        raise OSError("Disk write failed")

    monkeypatch.setattr(pq, "write_table", fail_write)
    with pytest.raises(OSError, match="Disk write failed"):
        ingest(batch(), tmp_path, CandleClient())
    assert saved.path.read_bytes() == original
    assert list(tmp_path.rglob("*.parquet")) == [saved.path]


def test_sdk_string_rows_are_parsed(monkeypatch) -> None:
    client = CandleClient()
    response = client.get_kline(
        category=BybitCategory.LINEAR,
        symbol="BTCUSDT",
        interval=str(CANDLE_MINUTES),
        start=START_MS,
        end=START_MS + CANDLE_MS - 1,
        limit=PAGE_LIMIT,
    )
    response["result"]["list"] = [
        [str(value) for value in row] for row in response["result"]["list"]
    ]
    monkeypatch.setattr(client, "get_kline", lambda **kwargs: response)
    candles = fetch_candles(batch(1), client)
    assert candles[0].open == 100.0
    assert candles[0].timestamp == START
    assert candles[0].symbol is Symbol.BTCUSDT
    assert candles[0].exchange is Exchange.BYBIT


def test_default_data_path_is_under_project_root() -> None:
    assert DataConfig().directory == PROJECT_ROOT / "data/raw"
