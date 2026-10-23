"""Causal features shared by ETL, training, and inference.

Inputs are validated base candles of one symbol: `timestamp` (candle open, UTC) and OHLCV columns.
A decision is made at the close of a strategy bar and uses only bars closed by then.
"""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from cryptosignal.config import StrategyConfig
from cryptosignal.core.models import CANDLE_INTERVAL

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


def resample_candles(candles: pd.DataFrame, strategy: StrategyConfig) -> pd.DataFrame:
    """Build timeframe bars on a full time grid; incomplete bars become NaN, never invented."""
    frame = candles.set_index("timestamp")

    # Epoch origin keeps bars aligned across batches: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.resample.html
    resampler = frame.resample(strategy.timeframe, origin="epoch", closed="left", label="left")
    bars = pd.DataFrame(
        {
            "open": resampler["open"].first(),
            "high": resampler["high"].max(),
            "low": resampler["low"].min(),
            "close": resampler["close"].last(),
            "volume": resampler["volume"].sum(),
        }
    )
    complete = resampler["close"].count().eq(strategy.timeframe // CANDLE_INTERVAL)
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
    mean_volume = np.asarray(bars["volume"].rolling(VOLUME_BARS).mean())

    # A zero mean volume has no relative value, so the row is dropped.
    usable_mean = np.where(mean_volume > 0, mean_volume, np.nan)
    features["relative_volume"] = bars["volume"].to_numpy() / usable_mean - 1

    # A gap anywhere in the lookback drops the row, so ETL and inference see the same windows.
    complete = np.asarray(close.notna().rolling(window).sum()) == window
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
