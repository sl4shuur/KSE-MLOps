"""Download and validate fixed intervals of public Bybit candles."""

from enum import StrEnum
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq
from pybit.unified_trading import HTTP
from pydantic import BaseModel, Field
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from cryptosignal.core.models import (
    CANDLE_INTERVAL,
    CANDLE_MINUTES,
    Candle,
    CandleBatch,
    IngestResult,
    Symbol,
)

PAGE_LIMIT = 1000


class BybitCategory(StrEnum):
    LINEAR = "linear"


class _KlineResult(BaseModel):
    category: BybitCategory
    symbol: Symbol
    candles: list[tuple[int, float, float, float, float, float, float]] = Field(alias="list")


class _KlineResponse(BaseModel):
    code: int = Field(alias="retCode")
    message: str = Field(alias="retMsg")
    result: _KlineResult


def fetch_candles(batch: CandleBatch, client: HTTP) -> list[Candle]:
    """Fetch bounded pages and reject incomplete or unexpected data."""
    candles: list[Candle] = []
    cursor = batch.start
    with Progress(
        TextColumn(f"[bold cyan]{batch.symbol}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("candles"),
        TimeElapsedColumn(),
        TextColumn("eta"),
        TimeRemainingColumn(),
    ) as progress:
        task = progress.add_task("download", total=(batch.end - batch.start) // CANDLE_INTERVAL)
        while cursor < batch.end:
            page_end = min(cursor + PAGE_LIMIT * CANDLE_INTERVAL, batch.end)
            response = _KlineResponse.model_validate(
                client.get_kline(
                    category=BybitCategory.LINEAR.value,
                    symbol=batch.symbol.value,
                    interval=str(CANDLE_MINUTES),
                    start=int(cursor.timestamp() * 1000),
                    end=int(page_end.timestamp() * 1000) - 1,
                    limit=PAGE_LIMIT,
                )
            )
            if response.code != 0:
                raise ValueError(f"Bybit error {response.code}: {response.message}")
            if response.result.symbol != batch.symbol:
                raise ValueError("Bybit returned a different symbol")
            page = sorted(response.result.candles, key=lambda row: row[0])
            expected_count = (page_end - cursor) // CANDLE_INTERVAL
            if len(page) != expected_count:
                raise ValueError(f"Expected {expected_count} candles, received {len(page)}")
            for offset, row in enumerate(page):
                timestamp, opening, high, low, close, volume, turnover = row
                expected_time = cursor + offset * CANDLE_INTERVAL
                if timestamp != int(expected_time.timestamp() * 1000):
                    raise ValueError(f"Missing, duplicate, or unexpected candle at {expected_time}")
                candles.append(
                    Candle(
                        symbol=batch.symbol,
                        timestamp=expected_time,
                        open=opening,
                        high=high,
                        low=low,
                        close=close,
                        volume=volume,
                        turnover=turnover,
                    )
                )
            progress.advance(task, len(page))
            cursor = page_end
    return candles


def ingest(batch: CandleBatch, directory: Path, client: HTTP | None = None) -> IngestResult:
    candles = fetch_candles(batch, client if client is not None else HTTP(timeout=10))
    path = directory / batch.symbol / f"{batch.start:%Y%m%dT%H%MZ}_{batch.end:%Y%m%dT%H%MZ}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_arrays(
        [pa.array([getattr(candle, name) for candle in candles]) for name in Candle.model_fields],
        names=list(Candle.model_fields),
    )
    with NamedTemporaryFile(dir=path.parent, suffix=".parquet", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        pq.write_table(table, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return IngestResult(path=path, row_count=len(candles))
