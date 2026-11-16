import numpy as np
import pandas as pd

from cryptosignal.core.models import Signal
from cryptosignal.dataset.features import FEATURE_COLUMNS
from cryptosignal.monitor.drift import drift_scores, measure_window

SHIFTED = "volatility"


def frame(rows: int, seed: int, scale: float = 1.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(
        rng.normal(size=(rows, len(FEATURE_COLUMNS))), columns=list(FEATURE_COLUMNS)
    )
    data[SHIFTED] *= scale
    labels = [signal.value for signal in Signal]
    return data.assign(prediction=rng.choice(labels, rows), label=rng.choice(labels, rows))


def test_only_the_shifted_feature_scores_high() -> None:
    reference = frame(2000, seed=0)
    calm, _, _ = drift_scores(reference, frame(300, seed=1))
    shifted, _, _ = drift_scores(reference, frame(300, seed=2, scale=3.0))
    assert shifted[SHIFTED] > 2 * calm[SHIFTED]
    others = [name for name in FEATURE_COLUMNS if name != SHIFTED]
    assert max(shifted[name] for name in others) < shifted[SHIFTED]


def test_macro_f1_waits_for_enough_matured_labels() -> None:
    reference, current = frame(500, seed=0), frame(50, seed=1)
    current.loc[current.index[10:], "label"] = None
    window = measure_window(reference, current, "3", min_labels=20)
    assert (window.rows, window.labeled_rows, window.macro_f1) == (50, 10, None)
    assert measure_window(reference, current, "3", min_labels=5).macro_f1 is not None
