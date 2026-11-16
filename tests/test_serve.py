import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from cryptosignal.config import Config, get_config
from cryptosignal.core.models import Signal, Symbol
from cryptosignal.dataset.features import FEATURE_COLUMNS, FEATURE_VERSION
from cryptosignal.serve.cli import shift_feature
from cryptosignal.serve.ml_app import LoadedModel, create_app
from cryptosignal.serve.news_app import NewsBackend
from cryptosignal.serve.news_app import create_app as create_news_app
from cryptosignal.serve.predictions import Features, PredictionRecord, PredictRequest
from cryptosignal.serve.registry import choose_rollback
from cryptosignal.train.run import INPUT_COLUMNS, make_model

# Long enough for the background loader to finish its first attempt.
WAIT_SECONDS = 5.0
REQUEST = {
    "symbol": Symbol.BTCUSDT.value,
    "decision_time": "2026-10-30T12:00:00Z",
    "feature_version": FEATURE_VERSION,
    "features": dict.fromkeys(FEATURE_COLUMNS, 0.0),
}


@pytest.fixture
def config() -> Config:
    config = get_config()
    return config.model_copy(
        update={"serve": config.serve.model_copy(update={"load_retry_seconds": 0.05})}
    )


def fitted_model() -> LoadedModel:
    rng = np.random.default_rng(0)
    labels = [signal.value for signal in Signal] * 10
    values = rng.normal(size=(len(labels), len(FEATURE_COLUMNS)))
    rows = pd.DataFrame(values, columns=list(FEATURE_COLUMNS)).assign(symbol=Symbol.BTCUSDT.value)
    pipeline = make_model(get_config()).fit(rows[INPUT_COLUMNS], labels)
    return LoadedModel(pipeline=pipeline, version="7")


def wait_for(client: TestClient, done: bool) -> dict:
    """Poll readiness until the loader has finished (done) or failed at least once."""
    deadline = time.monotonic() + WAIT_SECONDS
    while True:
        body = client.get("/health/ready").json()
        if body["ready"] == done and body["detail"] != "loading" or time.monotonic() > deadline:
            return body
        time.sleep(0.01)


def test_feature_fields_follow_the_feature_columns() -> None:
    assert tuple(Features.model_fields) == FEATURE_COLUMNS


def test_service_stays_unready_while_the_model_is_missing(config: Config) -> None:
    def missing() -> LoadedModel:
        raise ValueError("alias not found")

    with TestClient(create_app(config, missing, lambda _: None, lambda _: None)) as client:
        body = wait_for(client, done=False)
        assert client.get("/health/ready").status_code == 503
        assert "alias not found" in body["detail"]
        assert client.post("/predict", json=REQUEST).status_code == 503
        assert client.get("/health/live").status_code == 200


def test_ready_service_predicts_and_logs_the_request(config: Config) -> None:
    records: list[PredictionRecord] = []
    with TestClient(create_app(config, fitted_model, records.append, lambda _: None)) as client:
        assert wait_for(client, done=True)["version"] == "7"
        response = client.post("/predict", json=REQUEST)
    assert response.status_code == 200
    body = response.json()
    assert body["signal"] in {signal.value for signal in Signal}
    assert sum(body["probabilities"].values()) == pytest.approx(1.0)
    (record,) = records
    assert record.model_version == "7"
    assert record.prediction.value == body["signal"]
    assert record.strategy == config.serve.strategy.value


def test_other_feature_version_is_rejected(config: Config) -> None:
    with TestClient(create_app(config, fitted_model, lambda _: None, lambda _: None)) as client:
        wait_for(client, done=True)
        response = client.post("/predict", json=REQUEST | {"feature_version": "other"})
    assert response.status_code == 422


def test_news_service_stays_unready_without_its_backend(config: Config) -> None:
    def no_key() -> NewsBackend:
        raise ValueError("Set GROQ_API_KEY")

    news = {"title": "t", "text": "x", "published_at": "2026-10-30T12:00:00Z"}
    with TestClient(create_news_app(config, no_key)) as client:
        assert "GROQ_API_KEY" in wait_for(client, done=False)["detail"]
        assert client.post("/decide", json=news).status_code == 503


def test_shift_changes_only_the_chosen_fraction_of_one_feature() -> None:
    rows = [PredictRequest.model_validate(REQUEST) for _ in range(10)]
    rows = [
        r.model_copy(update={"features": r.features.model_copy(update={"volatility": 2.0})})
        for r in rows
    ]
    shifted = shift_feature(rows, "volatility", factor=1.5, fraction=0.3, seed=0)
    assert sorted(r.features.volatility for r in shifted) == [2.0] * 7 + [3.0] * 3
    assert all(r.features.body == 0.0 for r in shifted)


@pytest.mark.parametrize(
    ("current", "previous", "alerted", "target"),
    [
        ("3", "2", "3", "2"),
        ("2", "2", "3", None),  # already rolled back: a repeated delivery changes nothing
        ("3", None, "3", None),  # nothing to roll back to
        ("4", "3", "3", None),  # the alert is about a version that no longer serves
    ],
)
def test_rollback_only_moves_the_alerted_serving_version(
    current: str, previous: str | None, alerted: str, target: str | None
) -> None:
    assert choose_rollback(current, previous, alerted) == target


def test_only_firing_rollback_alerts_trigger_the_webhook(config: Config) -> None:
    calls: list[str] = []

    def roll_back(version: str) -> str | None:
        calls.append(version)
        return "2"

    alert = {"status": "firing", "labels": {"action": "rollback", "model_version": "3"}}
    other = {"status": "firing", "labels": {"alertname": "stale"}}
    resolved = alert | {"status": "resolved"}
    app = create_app(config, fitted_model, lambda _: None, roll_back)
    with TestClient(app) as client:
        wait_for(client, done=True)
        quiet = client.post("/alerts/rollback", json={"status": "resolved", "alerts": [resolved]})
        fired = client.post("/alerts/rollback", json={"status": "firing", "alerts": [alert, other]})
    assert quiet.json() == {"rolled_back_to": None}
    assert fired.json() == {"rolled_back_to": "2"}
    assert calls == ["3"]
