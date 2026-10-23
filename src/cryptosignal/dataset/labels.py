"""Research labels that wait until TP or the adverse limit resolves each side."""

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

from cryptosignal.config import LabelConfig
from cryptosignal.core.models import CANDLE_INTERVAL, Signal

# Label search grows in blocks so an unresolved entry does not scan the whole history at once.
LABEL_SCAN_BLOCK = 288


def build_labels(
    candles: pd.DataFrame, decision_times: pd.Series, labels: LabelConfig
) -> pd.DataFrame:
    """Label entries until each side is resolved; unresolved entries are left out, not NONE."""

    # Missing base candles become NaN rows: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.asfreq.html
    grid = candles.set_index("timestamp").asfreq(to_offset(CANDLE_INTERVAL))
    opening, high, low = (grid[name].to_numpy() for name in ("open", "high", "low"))
    take_profit, adverse = labels.take_profit_pct / 100, labels.max_adverse_pct / 100
    rows = []
    for decision_time in decision_times:
        start = (decision_time - grid.index[0]) // CANDLE_INTERVAL
        if not 0 <= start < len(grid) or np.isnan(opening[start]):
            continue
        entry = float(opening[start])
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
