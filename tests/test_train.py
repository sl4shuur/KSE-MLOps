import subprocess

import numpy as np
import pandas as pd
import yaml

from cryptosignal.config import PROJECT_ROOT, get_config
from cryptosignal.core.models import Signal, Symbol
from cryptosignal.dataset.features import FEATURE_COLUMNS
from cryptosignal.train.lineage import resolve_lineage
from cryptosignal.train.run import INPUT_COLUMNS, macro_f1, make_model, rule_signals

MARGIN_PCT = 0.1


def test_rule_needs_the_ema_gap_to_exceed_the_margin() -> None:
    margin = MARGIN_PCT / 100
    rows = pd.DataFrame({"ema_12": [2 * margin, 0.0, margin / 2], "ema_26": [0.0, 2 * margin, 0.0]})
    assert rule_signals(rows, MARGIN_PCT).tolist() == [
        Signal.LONG.value,
        Signal.SHORT.value,
        Signal.NONE.value,
    ]


def test_model_learns_a_separable_signal() -> None:
    rng = np.random.default_rng(0)
    labels = np.array([signal.value for signal in Signal] * 100)
    rows = pd.DataFrame(
        rng.normal(0, 0.1, (len(labels), len(FEATURE_COLUMNS))), columns=list(FEATURE_COLUMNS)
    )
    rows["return_1"] += np.select([labels == "LONG", labels == "SHORT"], [3.0, -3.0], 0.0)
    rows["symbol"] = [symbol.value for symbol in Symbol] * 100
    model = make_model(get_config()).fit(rows[INPUT_COLUMNS], labels)
    assert macro_f1(pd.Series(labels), model.predict(rows[INPUT_COLUMNS])) > 0.95


def test_missing_class_scores_zero_instead_of_failing() -> None:
    true = pd.Series([Signal.LONG.value, Signal.NONE.value])
    predicted = np.array([Signal.LONG.value, Signal.LONG.value])
    assert macro_f1(true, predicted) == (2 / 3 + 0 + 0) / 3


def test_lineage_reads_the_committed_dvc_hash() -> None:
    committed = subprocess.run(
        ["git", "show", "HEAD:data/raw.dvc"], cwd=PROJECT_ROOT, capture_output=True, text=True
    ).stdout
    lineage = resolve_lineage(get_config(), "HEAD")
    assert lineage.data_hash == yaml.safe_load(committed)["outs"][0]["md5"]
    assert len(lineage.commit) == 40
