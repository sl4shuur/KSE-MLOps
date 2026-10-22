from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest
from test_dataset import START, walk

from cryptosignal.config import Config, DataConfig, get_config
from cryptosignal.core.models import CANDLE_INTERVAL, Symbol
from cryptosignal.dataset.features import FEATURE_COLUMNS
from cryptosignal.etl.steps import batch_directory, history_start, transform, validate_candles


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return get_config().model_copy(update={"data": DataConfig(staging_directory=tmp_path)})


def staged_batch(config: Config) -> tuple:
    """Stage two days of candles for every symbol; the batch is the second day."""
    start = START + timedelta(days=1)
    history = walk(2 * 288)
    history["turnover"] = history["volume"] * history["close"]
    history["timestamp"] = pd.date_range(
        history_start(config, start), periods=len(history), freq=CANDLE_INTERVAL
    )
    directory = batch_directory(config, start)
    directory.mkdir(parents=True)
    for symbol in Symbol:
        history.to_parquet(directory / f"{symbol}_candles.parquet")
    return start, start + timedelta(days=1), history


def test_valid_candles_pass_and_defects_fail(config: Config) -> None:
    start, end, history = staged_batch(config)
    first = history_start(config, start)
    validate_candles(history, first, end)
    with pytest.raises(ValueError, match="gaps"):
        validate_candles(history.drop(index=5), first, end)
    with pytest.raises(ValueError, match="cover"):
        validate_candles(history.iloc[1:], first, end)
    broken = history.copy()
    broken.loc[3, "high"] = broken.loc[3, "low"] / 2
    with pytest.raises(ValueError, match="OHLC"):
        validate_candles(broken, first, end)


def test_transform_keeps_only_batch_decisions(config: Config) -> None:
    start, end, _ = staged_batch(config)
    transform(config, start, end)
    rows = pd.read_parquet(batch_directory(config, start) / f"{Symbol.BTCUSDT}_features.parquet")
    for name, strategy in config.strategies.items():
        times = rows.loc[rows["strategy"] == name, "decision_time"]
        assert len(times) == (end - start) // strategy.timeframe
        assert times.min() == start and times.max() < end
    assert rows.loc[:, list(FEATURE_COLUMNS)].notna().to_numpy().all()


def test_broken_batch_has_a_missing_value(config: Config) -> None:
    start, end, _ = staged_batch(config)
    transform(config, start, end, break_batch=True)
    rows = pd.read_parquet(batch_directory(config, start) / f"{Symbol.ETHUSDT}_features.parquet")
    assert rows[list(FEATURE_COLUMNS)].isna().sum().sum() == 1
