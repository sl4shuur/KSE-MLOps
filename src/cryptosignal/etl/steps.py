"""Steps of the daily market-data pipeline; the Airflow DAG calls them with its data interval.

Each step reads and writes files in one staging folder per batch, so a step can be rerun alone.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from pybit.unified_trading import HTTP

from cryptosignal.config import Config
from cryptosignal.core.custom_logger import get_custom_logger
from cryptosignal.core.models import CANDLE_INTERVAL, CandleBatch, Symbol
from cryptosignal.dataset.features import FEATURE_COLUMNS, FEATURE_VERSION, build_features
from cryptosignal.dataset.labels import build_labels
from cryptosignal.etl.warehouse import read_interval, replace_interval
from cryptosignal.ingest.bybit import fetch_candles

logger = get_custom_logger(__name__)

# Later history is downloaded in these steps until every label of the batch resolves.
LABEL_FETCH_STEP = timedelta(days=1)
PRICE_COLUMNS = ("open", "high", "low", "close")


def batch_directory(config: Config, start: datetime) -> Path:
    return config.data.staging_directory / f"{start:%Y%m%dT%H%MZ}"


def history_start(config: Config, start: datetime) -> datetime:
    return start - max(strategy.lookback for strategy in config.strategies.values())


def extract(config: Config, start: datetime, end: datetime, client: HTTP | None = None) -> None:
    """Download the batch, the lookback before it, and later candles needed by its labels."""
    client = client if client is not None else HTTP(timeout=10)
    last_closed = _floor(datetime.now(UTC))
    directory = batch_directory(config, start)
    directory.mkdir(parents=True, exist_ok=True)
    for symbol in Symbol:
        candles = _download(symbol, history_start(config, start), end, client)
        loaded_until = end

        # The wall clock only limits how much later history exists; it never picks the batch.
        while loaded_until < last_closed and not _labels_resolved(config, candles, start, end):
            next_end = min(loaded_until + LABEL_FETCH_STEP, last_closed)
            later = _download(symbol, loaded_until, next_end, client)
            candles = pd.concat([candles, later], ignore_index=True)
            loaded_until = next_end
        candles.to_parquet(directory / f"{symbol}_candles.parquet")
        logger.info(f"{symbol}: extracted {len(candles)} candles up to {loaded_until}")


def validate(config: Config, start: datetime, end: datetime) -> None:
    """Fail on gaps, duplicates, impossible prices, or missing lookback history."""
    for symbol in Symbol:
        candles = pd.read_parquet(batch_directory(config, start) / f"{symbol}_candles.parquet")
        validate_candles(candles, history_start(config, start), end)
        logger.success(f"{symbol}: {len(candles)} candles passed validation")


def validate_candles(candles: pd.DataFrame, start: datetime, end: datetime) -> None:
    times = candles["timestamp"]
    if times.empty or times.iloc[0] != start or times.iloc[-1] + CANDLE_INTERVAL < end:
        raise ValueError(f"Candles must cover [{start}, {end})")
    if not times.diff().iloc[1:].eq(CANDLE_INTERVAL).all():
        raise ValueError("Candles have gaps, duplicates, or wrong order")
    opening, high, low, close = (candles[name].to_numpy(float) for name in PRICE_COLUMNS)
    prices = np.stack([opening, high, low, close])
    if not (np.isfinite(prices).all() and (prices > 0).all()):
        raise ValueError("Prices must be positive and finite")
    if not ((low <= np.minimum(opening, close)) & (np.maximum(opening, close) <= high)).all():
        raise ValueError("Invalid OHLC bounds")
    if not (candles.loc[:, ["volume", "turnover"]].to_numpy(float) >= 0).all():
        raise ValueError("Volume and turnover must be nonnegative")


def transform(config: Config, start: datetime, end: datetime, break_batch: bool = False) -> None:
    """Build features and labels for decisions inside [start, end) for every strategy."""
    directory = batch_directory(config, start)
    for symbol in Symbol:
        candles = pd.read_parquet(directory / f"{symbol}_candles.parquet")
        frames = []
        for name, strategy in config.strategies.items():
            features = build_features(candles, strategy)
            features = features.loc[
                (features["decision_time"] >= start) & (features["decision_time"] < end)
            ]
            labels = build_labels(candles, features["decision_time"], config.labels)
            frames.append(
                features.merge(labels, on="decision_time", how="left").assign(
                    symbol=symbol.value,
                    strategy=name.value,
                    feature_version=FEATURE_VERSION,
                    timeframe=strategy.timeframe,
                    lookback=strategy.lookback,
                )
            )
        rows = pd.concat(frames, ignore_index=True)
        if break_batch:
            # Deliberate defect for the quality-gate demonstration.
            rows.loc[rows.index[0], FEATURE_COLUMNS[0]] = np.nan
        rows.to_parquet(directory / f"{symbol}_features.parquet")
        logger.info(f"{symbol}: {len(rows)} feature rows, {rows['label'].notna().sum()} labeled")


def load(config: Config, start: datetime, end: datetime) -> None:
    directory = batch_directory(config, start)
    for symbol in Symbol:
        candles = pd.read_parquet(directory / f"{symbol}_candles.parquet")
        candles = candles.loc[(candles["timestamp"] >= start) & (candles["timestamp"] < end)]
        features = pd.read_parquet(directory / f"{symbol}_features.parquet")
        replace_interval(config.warehouse.url, symbol.value, start, end, candles, features)
        logger.success(f"{symbol}: loaded {len(candles)} candles and {len(features)} feature rows")


def quality_check(config: Config, start: datetime, end: datetime) -> None:
    """Check the warehouse rows of the batch: exact row counts and no missing feature values."""
    url = config.warehouse.url
    candles = read_interval(url, "candles", "timestamp", start, end)
    features = read_interval(url, "features", "decision_time", start, end)
    features = features.loc[features["feature_version"].eq(FEATURE_VERSION)]
    failures = []
    for symbol in Symbol:
        count = int(np.count_nonzero(candles["symbol"].to_numpy() == symbol.value))
        if count != (end - start) // CANDLE_INTERVAL:
            failures.append(f"{symbol}: {count} candles")
        for name, strategy in config.strategies.items():
            rows = features.loc[
                features["symbol"].eq(symbol.value) & features["strategy"].eq(name.value)
            ]
            if len(rows) != (end - start) // strategy.timeframe:
                failures.append(f"{symbol}/{name}: {len(rows)} feature rows")
    missing = int(features.loc[:, list(FEATURE_COLUMNS)].isna().to_numpy().sum())
    if missing:
        failures.append(f"{missing} missing feature values")
    if failures:
        raise ValueError(f"Quality check failed: {'; '.join(failures)}")
    logger.success(f"Quality check passed: {len(candles)} candles, {len(features)} feature rows")


def _download(symbol: Symbol, start: datetime, end: datetime, client: HTTP) -> pd.DataFrame:
    candles = fetch_candles(CandleBatch(symbol=symbol, start=start, end=end), client)
    return pd.DataFrame([candle.model_dump() for candle in candles])


def _labels_resolved(config: Config, candles: pd.DataFrame, start: datetime, end: datetime) -> bool:
    for strategy in config.strategies.values():
        decisions = pd.Series(pd.date_range(start, end, freq=strategy.timeframe, inclusive="left"))
        if len(build_labels(candles, decisions, config.labels)) < len(decisions):
            return False
    return True


def _floor(moment: datetime) -> datetime:
    return datetime.fromtimestamp(
        moment.timestamp() // CANDLE_INTERVAL.total_seconds() * CANDLE_INTERVAL.total_seconds(), UTC
    )
