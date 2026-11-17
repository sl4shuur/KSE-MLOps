"""Drift monitoring: the served window against the training reference of the same model version."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import mlflow
import pandas as pd
import pandas.core.dtypes.common
import psycopg
from mlflow import MlflowClient
from mlflow.sklearn import load_model
from pandas.api.types import pandas_dtype
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway
from psycopg import sql

from cryptosignal.config import Config
from cryptosignal.core.custom_logger import get_custom_logger
from cryptosignal.dataset.features import FEATURE_COLUMNS, FEATURE_VERSION
from cryptosignal.dataset.split import Split
from cryptosignal.etl.warehouse import insert_rows
from cryptosignal.train.lineage import read_candles
from cryptosignal.train.run import INPUT_COLUMNS, build_rows, macro_f1

logger = get_custom_logger(__name__)

REFERENCE = sql.Identifier("drift_reference")
REFERENCE_COLUMNS = (
    "model_version",
    "data_hash",
    "symbol",
    *FEATURE_COLUMNS,
    "prediction",
    "label",
)
REFERENCE_SCHEMA = sql.SQL("""
CREATE TABLE IF NOT EXISTS {table} (
    model_version text NOT NULL,
    data_hash text NOT NULL,
    symbol text NOT NULL,
    {feature_columns},
    prediction text NOT NULL,
    label text NOT NULL
);
""").format(
    table=REFERENCE,
    feature_columns=sql.SQL(",\n    ").join(
        sql.SQL("{} double precision NOT NULL").format(sql.Identifier(name))
        for name in FEATURE_COLUMNS
    ),
)

# Served rows joined to their labels on the full feature key; a NULL label has not matured yet.
WINDOW_QUERY = sql.SQL("""
SELECT p.*, f.label FROM predictions p
LEFT JOIN features f ON f.symbol = p.symbol AND f.strategy = p.strategy
    AND f.feature_version = p.feature_version AND f.decision_time = p.decision_time
WHERE p.received_at >= %s AND p.received_at < %s
""")


@dataclass(frozen=True)
class WindowDrift:
    model_version: str
    rows: int
    labeled_rows: int
    # Evidently drift score per feature (normed Wasserstein distance for large references).
    feature_scores: dict[str, float]
    drifted_share: float
    prediction_drift: float
    macro_f1: float | None


def build_reference(config: Config, version: str) -> pd.DataFrame:
    """A training-split sample of `version`'s own data version, with that model's predictions."""
    # load_model reads the global tracking URI: https://mlflow.org/docs/latest/api_reference/python_api/mlflow.html#mlflow.set_tracking_uri
    mlflow.set_tracking_uri(config.train.tracking_uri)
    client = MlflowClient()
    run_id = client.get_model_version(config.train.model_name, version).run_id
    if run_id is None:
        raise ValueError(f"Model version {version} has no training run")
    run = client.get_run(run_id)
    candles = read_candles(config, run.data.tags["git_commit"])
    rows = build_rows(config, candles, config.serve.strategy)
    train = rows.loc[rows["split"].eq(Split.TRAIN.value)].dropna(subset=["label"])
    sample = train.sample(n=min(config.monitor.reference_rows, len(train)), random_state=0)
    model = load_model(f"models:/{config.train.model_name}/{version}")
    if model is None:
        raise ValueError(f"Model version {version} has no scikit-learn model")
    return sample.assign(
        model_version=version,
        data_hash=run.data.tags["dvc_data_hash"],
        prediction=model.predict(sample.loc[:, INPUT_COLUMNS]),
    ).loc[:, list(REFERENCE_COLUMNS)]


def save_reference(url: str, reference: pd.DataFrame) -> None:
    """Replace the stored reference of the frame's model version."""
    (version,) = reference["model_version"].unique()
    with psycopg.connect(url) as connection, connection.cursor() as cursor:
        cursor.execute(REFERENCE_SCHEMA)
        cursor.execute(
            sql.SQL("DELETE FROM {} WHERE model_version = %s").format(REFERENCE), (version,)
        )
        insert_rows(cursor, "drift_reference", reference)


def read_frame(url: str, query: sql.SQL | sql.Composed, params: tuple) -> pd.DataFrame:
    with psycopg.connect(url) as connection, connection.cursor() as cursor:
        cursor.execute(query, params)
        columns = [column.name for column in cursor.description or ()]
        return pd.DataFrame(cursor.fetchall(), columns=pd.Index(columns))


def read_reference(url: str, version: str) -> pd.DataFrame:
    query = sql.SQL("SELECT * FROM {} WHERE model_version = %s").format(REFERENCE)
    try:
        return read_frame(url, query, (version,))
    except psycopg.errors.UndefinedTable:
        return pd.DataFrame(columns=pd.Index(REFERENCE_COLUMNS))


def drift_scores(
    reference: pd.DataFrame, current: pd.DataFrame
) -> tuple[dict[str, float], float, float]:
    """Evidently scores per feature, the drifted feature share, and the prediction drift score."""

    # Evidently 0.7.23 imports a helper pandas 3 removed: https://github.com/evidentlyai/evidently/issues/1974
    pandas.core.dtypes.common.infer_dtype_from_object = lambda dtype: pandas_dtype(dtype).type  # type: ignore[attr-defined]

    # Data drift preset and column drift: https://docs.evidentlyai.com/metrics/preset_data_drift
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(
        numerical_columns=list(FEATURE_COLUMNS), categorical_columns=["prediction"]
    )
    columns = [*FEATURE_COLUMNS, "prediction"]
    report = Report(
        [DataDriftPreset(columns=list(FEATURE_COLUMNS)), ValueDrift(column="prediction")]
    )
    snapshot = report.run(
        Dataset.from_pandas(current.loc[:, columns], data_definition=definition),
        Dataset.from_pandas(reference.loc[:, columns], data_definition=definition),
    )
    scores, share, prediction = {}, 0.0, 0.0
    for metric in snapshot.dict()["metrics"]:
        settings, value = metric["config"], metric["value"]
        if settings["type"].endswith("DriftedColumnsCount"):
            share = float(value["share"])
        elif settings["column"] == "prediction":
            prediction = float(value)
        else:
            scores[settings["column"]] = float(value)
    return scores, share, prediction


def measure_window(
    reference: pd.DataFrame, current: pd.DataFrame, version: str, min_labels: int
) -> WindowDrift:
    labeled = current.dropna(subset=["label"])
    scores, share, prediction = drift_scores(reference, current)
    return WindowDrift(
        model_version=version,
        rows=len(current),
        labeled_rows=len(labeled),
        feature_scores=scores,
        drifted_share=share,
        prediction_drift=prediction,
        macro_f1=(
            macro_f1(pd.Series(labeled["label"]), labeled["prediction"].to_numpy())
            if len(labeled) >= min_labels
            else None
        ),
    )


def push_drift(
    config: Config, windows: list[WindowDrift], window_rows: int, missing: list[str]
) -> None:
    """Replace the job's Pushgateway group, so versions that left the window vanish."""
    registry = CollectorRegistry()
    version = ["model_version"]

    # https://prometheus.github.io/client_python/exporting/pushgateway/
    Gauge(
        "drift_last_success_timestamp_seconds", "Last finished drift job", registry=registry
    ).set_to_current_time()
    Gauge(
        "drift_window_rows_total", "Served rows in the window, all versions", registry=registry
    ).set(window_rows)
    rows = Gauge("drift_window_rows", "Served rows in the window", version, registry=registry)
    share = Gauge("drift_feature_share", "Share of drifted features", version, registry=registry)
    prediction = Gauge(
        "drift_prediction_score", "Prediction drift score", version, registry=registry
    )
    quality = Gauge("drift_macro_f1", "Macro-F1 on matured labels", version, registry=registry)
    feature = Gauge(
        "drift_feature_score", "Drift score per feature", [*version, "feature"], registry=registry
    )
    absent = Gauge(
        "drift_reference_missing", "Served version without a reference", version, registry=registry
    )
    for window in windows:
        rows.labels(window.model_version).set(window.rows)
        share.labels(window.model_version).set(window.drifted_share)
        prediction.labels(window.model_version).set(window.prediction_drift)
        if window.macro_f1 is not None:
            quality.labels(window.model_version).set(window.macro_f1)
        for name, score in window.feature_scores.items():
            feature.labels(window.model_version, name).set(score)
    for name in missing:
        absent.labels(name).set(1)
    push_to_gateway(config.monitor.pushgateway_url, job="drift_monitor", registry=registry)


def run_drift(config: Config, now: datetime | None = None) -> list[WindowDrift]:
    """Measure every model version served in the last window and push the results."""
    end = now or datetime.now(UTC)
    start = end - timedelta(minutes=config.monitor.window_minutes)
    url = config.warehouse.url
    current = read_frame(url, WINDOW_QUERY, (start, end))
    current = current.loc[current["feature_version"].eq(FEATURE_VERSION)]
    windows, missing = [], []
    for version, rows in current.groupby("model_version"):
        if len(rows) < config.monitor.min_rows:
            logger.warning(
                f"Version {version}: {len(rows)} rows, below {config.monitor.min_rows}; not scored"
            )
            continue
        reference = read_reference(url, str(version))
        if reference.empty:
            logger.warning(f"No reference for model version {version}; run `make reference`")
            missing.append(str(version))
            continue
        windows.append(measure_window(reference, rows, str(version), config.monitor.min_labels))
    push_drift(config, windows, len(current), missing)
    for window in windows:
        top = max(window.feature_scores, key=lambda name: window.feature_scores[name])
        logger.success(
            f"Version {window.model_version}: {window.rows} rows, drifted share "
            f"{window.drifted_share:.2f}, top feature {top} {window.feature_scores[top]:.3f}"
        )
    if current.empty:
        logger.warning(f"Empty window {start:%H:%M}–{end:%H:%M} UTC")
    return windows
