"""Shared candle preparation for ETL, training, and inference.

Inputs are validated base candles of one symbol: `timestamp` (candle open, UTC) and OHLCV columns.
A decision is made at the close of a strategy bar and uses only bars closed by then.
"""

from enum import StrEnum

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from cryptosignal.config import LabelConfig, SplitConfig, StrategyConfig
from cryptosignal.core.models import CANDLE_INTERVAL, Signal

FEATURE_VERSION = "1"
RETURN_BARS = (1, 4, 16)
EMA_SPANS = (12, 26)
VOLATILITY_BARS = 16
VOLUME_BARS = 16
MIN_LOOKBACK_BARS = max(*RETURN_BARS, VOLATILITY_BARS, VOLUME_BARS) + 1
FEATURE_COLUMNS = (
    *(f"return_{bars}" for bars in RETURN_BARS),
    "body",
    "range",
    *(f"ema_{span}" for span in EMA_SPANS),
    "volatility",
    "relative_volume",
)
# Label search grows in blocks so an unresolved entry does not scan the whole history at once.
LABEL_SCAN_BLOCK = 288


class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


def resample_candles(candles: pd.DataFrame, strategy: StrategyConfig) -> pd.DataFrame:
    """Build timeframe bars on a full time grid; incomplete bars become NaN, never invented."""
    frame = candles.set_index("timestamp")
    # Epoch origin keeps bars aligned across batches: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.resample.html
    resampler = frame.resample(strategy.timeframe, origin="epoch", closed="left", label="left")
    bars = resampler.agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    complete = resampler["close"].count() == strategy.timeframe // CANDLE_INTERVAL
    return bars.where(complete)


def build_features(candles: pd.DataFrame, strategy: StrategyConfig) -> pd.DataFrame:
    """Return one row per decision time whose whole lookback window is complete."""
    window = strategy.lookback // strategy.timeframe
    if window < MIN_LOOKBACK_BARS:
        raise ValueError(f"lookback must cover at least {MIN_LOOKBACK_BARS} timeframe bars")
    bars = resample_candles(candles, strategy)
    close = bars["close"]
    features = pd.DataFrame(index=bars.index + strategy.timeframe)
    features.index.name = "decision_time"
    for count in RETURN_BARS:
        features[f"return_{count}"] = close.pct_change(count).to_numpy()
    features["body"] = ((close - bars["open"]) / bars["open"]).to_numpy()
    features["range"] = ((bars["high"] - bars["low"]) / close).to_numpy()
    for span in EMA_SPANS:
        features[f"ema_{span}"] = _window_ema(close.to_numpy(), span, window) / close.to_numpy() - 1
    features["volatility"] = close.pct_change().rolling(VOLATILITY_BARS).std().to_numpy()
    mean_volume = bars["volume"].rolling(VOLUME_BARS).mean()
    relative_volume = bars["volume"] / mean_volume.where(mean_volume > 0) - 1
    features["relative_volume"] = relative_volume.to_numpy()
    # A gap anywhere in the lookback drops the row, so ETL and inference see the same windows.
    complete = (close.notna().rolling(window).sum() == window).to_numpy()
    return features[complete].dropna().reset_index()


def _window_ema(values: np.ndarray, span: int, window: int) -> np.ndarray:
    """EMA started at the first bar of each lookback window, as one window at inference time."""
    # Weights (1 - alpha)^i with adjust=True: https://pandas.pydata.org/docs/user_guide/window.html#exponentially-weighted-window
    alpha = 2 / (span + 1)
    weights = (1 - alpha) ** np.arange(window)[::-1]
    result = np.full(len(values), np.nan)
    if len(values) >= window:
        # https://numpy.org/doc/stable/reference/generated/numpy.lib.stride_tricks.sliding_window_view.html
        windows = sliding_window_view(values, window)
        result[window - 1 :] = windows @ weights / weights.sum()
    return result


def build_labels(
    candles: pd.DataFrame, decision_times: pd.Series, labels: LabelConfig
) -> pd.DataFrame:
    """Label entries until each side is resolved; unresolved entries are left out, not NONE."""
    # Missing base candles become NaN rows: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.asfreq.html
    grid = candles.set_index("timestamp").asfreq(CANDLE_INTERVAL)
    opening, high, low = (grid[name].to_numpy() for name in ("open", "high", "low"))
    take_profit, adverse = labels.take_profit_pct / 100, labels.max_adverse_pct / 100
    rows = []
    for decision_time in decision_times:
        start = (decision_time - grid.index[0]) // CANDLE_INTERVAL
        if not 0 <= start < len(grid) or np.isnan(opening[start]):
            continue
        entry = opening[start]
        long = _resolve(high, low, start, entry * (1 + take_profit), entry * (1 - adverse))
        short = _resolve(low, high, start, entry * (1 - take_profit), entry * (1 + adverse))
        if long is None or short is None:
            continue
        (long_end, long_ok), (short_end, short_ok) = long, short
        label = Signal.LONG if long_ok else Signal.SHORT if short_ok else Signal.NONE
        end_time = grid.index[max(long_end, short_end)] + CANDLE_INTERVAL
        rows.append((decision_time, label.value, end_time))
    return pd.DataFrame(rows, columns=["decision_time", "label", "label_end_time"])


def _resolve(
    favorable: np.ndarray, unfavorable: np.ndarray, start: int, target: float, limit: float
) -> tuple[int, bool] | None:
    """Return (resolving candle index, passed) for one side, or None if history ends first.

    For SHORT, pass lows as `favorable` and highs as `unfavorable`; the comparisons flip with them.
    """
    rising = target > limit
    position, size = start, LABEL_SCAN_BLOCK
    while position < len(favorable):
        end = min(position + size, len(favorable))
        best, worst = favorable[position:end], unfavorable[position:end]
        reached = best >= target if rising else best <= target
        crossed = worst < limit if rising else worst > limit
        missing = np.isnan(best)
        event = reached | crossed | missing
        if event.any():
            offset = int(event.argmax())
            if missing[offset]:
                return None
            # Price order inside a candle is unknown, so crossing the limit there rejects the entry.
            return position + offset, not crossed[offset]
        position, size = end, size * 2
    return None


def assign_splits(rows: pd.DataFrame, split: SplitConfig) -> pd.DataFrame:
    """Keep rows whose decision and label evidence both fall inside one split."""
    bounds = (
        (Split.TRAIN, split.train_start, split.validation_start),
        (Split.VALIDATION, split.validation_start, split.test_start),
        (Split.TEST, split.test_start, split.end),
    )
    result = rows.assign(split=pd.Series(pd.NA, index=rows.index, dtype="string"))
    for name, start, end in bounds:
        inside = (rows["decision_time"] >= start) & (rows["decision_time"] < end)
        result.loc[inside & (rows["label_end_time"] <= end), "split"] = name.value
    return result.dropna(subset=["split"])
