"""ML service: the registered signal classifier behind a readiness contract.

Run with `uvicorn cryptosignal.serve.ml_app:app`; settings: https://uvicorn.dev/settings/
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial

import mlflow
import pandas as pd
import psycopg
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from mlflow.models import get_model_info
from mlflow.sklearn import load_model
from prometheus_client import Counter, Histogram, make_asgi_app
from pydantic import BaseModel
from sklearn.pipeline import Pipeline

from cryptosignal.config import Config, get_config
from cryptosignal.core.custom_logger import get_custom_logger
from cryptosignal.core.models import Signal
from cryptosignal.dataset.features import FEATURE_VERSION
from cryptosignal.serve.health import LoadSlot, add_health_routes, loading_lifespan
from cryptosignal.serve.predictions import (
    PredictionRecord,
    PredictRequest,
    create_predictions_table,
    record_prediction,
)
from cryptosignal.serve.registry import roll_back
from cryptosignal.train.run import INPUT_COLUMNS

logger = get_custom_logger(__name__)

# Metric types: https://prometheus.github.io/client_python/instrumenting/
REQUESTS = Counter("ml_predict_requests", "Prediction requests by outcome", ["status"])
LATENCY = Histogram("ml_predict_latency_seconds", "Time to answer a prediction request")
LOG_ERRORS = Counter("ml_request_log_errors", "Predictions missing from the request log")


@dataclass(frozen=True)
class LoadedModel:
    pipeline: Pipeline
    version: str


class Probabilities(BaseModel):
    long: float
    short: float
    none: float


class FiredAlert(BaseModel):
    status: str
    labels: dict[str, str]


class AlertPayload(BaseModel):
    status: str
    alerts: list[FiredAlert]


class RollbackResult(BaseModel):
    rolled_back_to: str | None


class Prediction(BaseModel):
    signal: Signal
    probabilities: Probabilities
    model_version: str


def load_registered_model(config: Config) -> LoadedModel:
    """Load `model_name@alias` and refuse a model trained with another feature setup."""
    mlflow.set_tracking_uri(config.train.tracking_uri)
    name, alias = config.train.model_name, config.serve.model_alias

    # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.client.html#mlflow.client.MlflowClient.get_model_version_by_alias
    version = MlflowClient().get_model_version_by_alias(name, alias).version

    # Pin the version so a concurrent alias move cannot mix two models.
    uri = f"models:/{name}/{version}"

    # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.models.html#mlflow.models.get_model_info
    metadata = get_model_info(uri).metadata or {}
    expected = {
        "feature_version": FEATURE_VERSION,
        "feature_columns": INPUT_COLUMNS,
        "strategy": config.strategies[config.serve.strategy].model_dump(mode="json"),
    }
    trained = {key: metadata.get(key) for key in expected}
    if trained != expected:
        raise ValueError(f"{name} version {version} was trained with {trained}, serving {expected}")
    pipeline = load_model(uri)
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"{name} version {version} is not a scikit-learn pipeline")
    return LoadedModel(pipeline=pipeline, version=str(version))


def load_for_serving(config: Config) -> LoadedModel:
    """Everything the service needs before it reports ready."""
    create_predictions_table(config.warehouse.url)
    return load_registered_model(config)


def create_app(
    config: Config,
    load: Callable[[], LoadedModel],
    record: Callable[[PredictionRecord], None],
    roll_back: Callable[[str], str | None],
) -> FastAPI:
    slot: LoadSlot[LoadedModel] = LoadSlot()
    app = FastAPI(
        title="Signal classifier",
        lifespan=loading_lifespan(slot, load, config.serve.load_retry_seconds),
    )

    # https://prometheus.github.io/client_python/exporting/http/fastapi-gunicorn/
    app.add_route("/metrics", make_asgi_app())
    add_health_routes(app, slot, lambda model: model.version)

    @app.post("/predict")
    def predict(request: PredictRequest) -> Prediction:
        started = time.perf_counter()
        model = slot.value
        if model is None:
            REQUESTS.labels(status="unready").inc()
            raise HTTPException(503, f"Model not loaded: {slot.detail}")
        if request.feature_version != FEATURE_VERSION:
            REQUESTS.labels(status="rejected").inc()
            raise HTTPException(
                422, f"feature_version {request.feature_version}, served {FEATURE_VERSION}"
            )
        row = {**request.features.model_dump(), "symbol": request.symbol.value}
        frame = pd.DataFrame([row]).loc[:, INPUT_COLUMNS]
        scores = dict(
            zip(model.pipeline.classes_, model.pipeline.predict_proba(frame)[0], strict=True)
        )
        signal = Signal(max(scores, key=lambda label: scores[label]))
        try:
            record(
                PredictionRecord(
                    received_at=datetime.now(UTC),
                    decision_time=request.decision_time,
                    symbol=request.symbol,
                    strategy=config.serve.strategy.value,
                    feature_version=request.feature_version,
                    features=request.features,
                    prediction=signal,
                    model_version=model.version,
                )
            )

        # A lost log row must not cost the caller its answer; the counter makes the gap visible.
        except (psycopg.Error, OSError) as error:
            LOG_ERRORS.inc()
            logger.warning(f"Request not logged: {error}")
        REQUESTS.labels(status="ok").inc()
        LATENCY.observe(time.perf_counter() - started)
        return Prediction(
            signal=signal,
            probabilities=Probabilities(
                long=scores[Signal.LONG.value],
                short=scores[Signal.SHORT.value],
                none=scores[Signal.NONE.value],
            ),
            model_version=model.version,
        )

    # Grafana webhook payload: https://grafana.com/docs/grafana/latest/alerting/configure-notifications/manage-contact-points/integrations/webhook-notifier/
    @app.post("/alerts/rollback")
    def rollback(payload: AlertPayload) -> RollbackResult:
        """Stretch goal: a firing drift alert moves the alias back and reloads the model."""
        alerted = {
            alert.labels["model_version"]
            for alert in payload.alerts
            if alert.status == "firing"
            and alert.labels.get("action") == "rollback"
            and "model_version" in alert.labels
        }
        moved = {version: roll_back(version) for version in sorted(alerted)}
        targets = [target for target in moved.values() if target is not None]
        if targets:
            # One replica serves, so reloading here is the restart the alias move needs.
            slot.value = load()
            logger.warning(f"Rolled back to version {slot.value.version} after a drift alert")
        return RollbackResult(rolled_back_to=targets[-1] if targets else None)

    return app


def build_app() -> FastAPI:
    config = get_config()
    return create_app(
        config,
        load=partial(load_for_serving, config),
        record=partial(record_prediction, config.warehouse.url),
        roll_back=partial(roll_back, config),
    )


app = build_app()
