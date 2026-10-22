from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from cryptosignal.config import LabelConfig, SplitConfig, StrategyConfig
from cryptosignal.core.models import CANDLE_INTERVAL, Signal
from cryptosignal.dataset.features import MIN_LOOKBACK_BARS, build_features, resample_candles
from cryptosignal.dataset.labels import build_labels
from cryptosignal.dataset.split import assign_splits

START = datetime(2025, 1, 1, tzinfo=UTC)
LABELS = LabelConfig(take_profit_pct=2.0, stop_loss_pct=1.0, max_adverse_pct=0.5)
STRATEGY = StrategyConfig(
    timeframe=3 * CANDLE_INTERVAL, lookback=3 * CANDLE_INTERVAL * MIN_LOOKBACK_BARS
)


def candles(prices: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    """Base candles from (open, high, low, close) rows starting at START."""
    frame = pd.DataFrame(prices, columns=["open", "high", "low", "close"])
    frame["timestamp"] = [START + index * CANDLE_INTERVAL for index in range(len(prices))]
    frame["volume"] = 1.0 + np.arange(len(prices)) % 7
    return frame


def walk(count: int, seed: int = 0) -> pd.DataFrame:
    closes = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.001, count)))
    opens = np.concatenate([[100.0], closes[:-1]])
    return candles(
        [(o, max(o, c) * 1.0005, min(o, c) * 0.9995, c) for o, c in zip(opens, closes, strict=True)]
    )


@pytest.mark.parametrize(
    ("timeframe", "lookback"),
    [(CANDLE_INTERVAL / 5, CANDLE_INTERVAL), (CANDLE_INTERVAL * 3, CANDLE_INTERVAL * 4)],
)
def test_strategy_durations_must_fit_base_candles(timeframe, lookback) -> None:
    with pytest.raises(ValidationError):
        StrategyConfig(timeframe=timeframe, lookback=lookback)


def test_strategy_durations_parse_iso_8601() -> None:
    strategy = StrategyConfig.model_validate({"timeframe": "PT15M", "lookback": "P7D"})
    assert strategy.lookback == timedelta(days=7)


def test_resampling_aggregates_and_never_fills_partial_bars() -> None:
    bars = resample_candles(walk(6).drop(index=4), STRATEGY)
    first = walk(3)
    assert bars["open"].iloc[0] == first["open"].iloc[0]
    assert bars["high"].iloc[0] == first["high"].max()
    assert bars["close"].iloc[0] == first["close"].iloc[-1]
    assert bars["volume"].iloc[0] == first["volume"].sum()
    assert bars.iloc[1].isna().all()


def test_features_match_a_single_inference_window() -> None:
    history = walk(3 * (MIN_LOOKBACK_BARS + 30))
    batch = build_features(history, STRATEGY)
    window_start = batch["decision_time"].iloc[-1] - STRATEGY.lookback
    last_window = history.loc[history["timestamp"] >= window_start]
    inference = build_features(last_window, STRATEGY)
    assert len(inference) == 1
    pd.testing.assert_frame_equal(batch.tail(1).reset_index(drop=True), inference)


def test_feature_rows_need_a_complete_lookback() -> None:
    history = walk(3 * MIN_LOOKBACK_BARS + 3)
    assert len(build_features(history, STRATEGY)) == 2
    assert build_features(history.drop(index=10), STRATEGY).empty


def test_short_lookback_is_rejected() -> None:
    strategy = StrategyConfig(timeframe=CANDLE_INTERVAL, lookback=CANDLE_INTERVAL)
    with pytest.raises(ValueError, match=str(MIN_LOOKBACK_BARS)):
        build_features(walk(50), strategy)


FLAT = (100.0, 100.1, 99.9, 100.0)


@pytest.mark.parametrize(
    ("path", "label", "end_index"),
    [
        ([FLAT, FLAT, (100, 102.5, 99.8, 102)], Signal.LONG, 2),
        ([FLAT, (100, 100.2, 97.5, 98)], Signal.SHORT, 1),
        # Touching the adverse limit is still allowed.
        ([FLAT, (100, 102.5, 99.5, 102)], Signal.LONG, 1),
        ([FLAT, (100, 100.6, 99.4, 100)], Signal.NONE, 1),
        # TP and the adverse limit in one candle: order unknown, so the entry is rejected.
        ([FLAT, (100, 100.6, 99.8, 100), (100, 102.5, 99.4, 102)], Signal.NONE, 2),
    ],
)
def test_labels_wait_until_both_sides_resolve(path, label: Signal, end_index: int) -> None:
    result = build_labels(candles(path), pd.Series([START]), LABELS)
    assert result["label"].tolist() == [label.value]
    assert result["label_end_time"].tolist() == [START + (end_index + 1) * CANDLE_INTERVAL]


def test_long_wait_has_no_fixed_horizon() -> None:
    quiet = [FLAT] * 2000
    result = build_labels(candles([*quiet, (100, 102.5, 99.8, 102)]), pd.Series([START]), LABELS)
    assert result["label"].tolist() == [Signal.LONG.value]


@pytest.mark.parametrize("drop_index", [None, 1])
def test_unresolved_or_gapped_entries_are_left_out(drop_index: int | None) -> None:
    path = candles([FLAT, FLAT, (100, 100.3, 99.6, 100), (100, 100.6, 99.4, 100)])
    history = path.iloc[:3] if drop_index is None else path.drop(index=drop_index)
    assert build_labels(history, pd.Series([START]), LABELS).empty


def test_split_drops_rows_whose_labels_reach_the_next_split() -> None:
    split = SplitConfig(
        train_start=START,
        validation_start=START + timedelta(days=1),
        test_start=START + timedelta(days=2),
        end=START + timedelta(days=3),
    )
    rows = pd.DataFrame(
        {
            "decision_time": [START, START + timedelta(hours=20), START + timedelta(days=1)],
            "label_end_time": [
                START + timedelta(hours=1),
                START + timedelta(days=1, hours=1),
                START + timedelta(days=1, hours=2),
            ],
        }
    )
    assert assign_splits(rows, split)["split"].tolist() == ["train", "validation"]
