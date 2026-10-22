"""Time splits that keep label evidence inside the split of each row."""

from enum import StrEnum

import pandas as pd

from cryptosignal.config import SplitConfig


class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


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
