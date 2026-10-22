"""Domain models for market candles and ingestion."""

from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

CANDLE_MINUTES = 5
CANDLE_INTERVAL = timedelta(minutes=CANDLE_MINUTES)


class Symbol(StrEnum):
    BTCUSDT = "BTCUSDT"
    ETHUSDT = "ETHUSDT"
    SOLUSDT = "SOLUSDT"


class Exchange(StrEnum):
    BYBIT = "bybit"


class Signal(StrEnum):
    LONG = "LONG"
    SHORT = "SHORT"
    NONE = "NONE"


class CandleBatch(BaseModel):
    symbol: Symbol
    start: datetime
    end: datetime

    @model_validator(mode="after")
    def validate_interval(self) -> "CandleBatch":
        for value in (self.start, self.end):
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError("Batch bounds must include a UTC offset")
            value = value.astimezone(UTC)
            if value.timestamp() % CANDLE_INTERVAL.total_seconds():
                raise ValueError(
                    f"Batch bounds must be aligned to a {CANDLE_MINUTES}-minute candle"
                )
        self.start = self.start.astimezone(UTC)
        self.end = self.end.astimezone(UTC)
        if self.start >= self.end:
            raise ValueError("Batch start must be before end")
        if self.end > datetime.now(UTC).replace(second=0, microsecond=0):
            raise ValueError("Batch must contain only closed candles")
        return self


class Candle(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    exchange: Exchange = Exchange.BYBIT
    symbol: Symbol
    timestamp: datetime
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    volume: float = Field(ge=0)
    turnover: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_prices(self) -> "Candle":
        if not self.low <= min(self.open, self.close) <= max(self.open, self.close) <= self.high:
            raise ValueError("Invalid OHLC bounds")
        return self


class IngestResult(BaseModel):
    path: Path
    row_count: int
