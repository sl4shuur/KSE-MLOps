"""Request log of the ML service: every served prediction is one row of the `predictions` table."""

import psycopg

# Composing identifiers and column lists: https://www.psycopg.org/psycopg3/docs/api/sql.html#module-usage
from psycopg import sql
from pydantic import AwareDatetime, BaseModel

from cryptosignal.core.models import Signal, Symbol
from cryptosignal.dataset.features import FEATURE_COLUMNS

TABLE = sql.Identifier("predictions")
SCHEMA = sql.SQL("""
CREATE TABLE IF NOT EXISTS {table} (
    received_at timestamptz NOT NULL,
    decision_time timestamptz NOT NULL,
    symbol text NOT NULL,
    strategy text NOT NULL,
    feature_version text NOT NULL,
    {feature_columns},
    prediction text NOT NULL,
    model_version text NOT NULL
);
CREATE INDEX IF NOT EXISTS predictions_received_at ON {table} (received_at);
""").format(
    table=TABLE,
    feature_columns=sql.SQL(",\n    ").join(
        sql.SQL("{} double precision NOT NULL").format(sql.Identifier(name))
        for name in FEATURE_COLUMNS
    ),
)


class Features(BaseModel):
    """One feature row; the field order must match FEATURE_COLUMNS (checked by a test)."""

    return_1: float
    return_4: float
    return_16: float
    body: float
    range: float
    ema_12: float
    ema_26: float
    volatility: float
    relative_volume: float


class PredictRequest(BaseModel):
    symbol: Symbol
    decision_time: AwareDatetime
    feature_version: str
    features: Features


class PredictionRecord(BaseModel):
    # Service clock; the monitoring window is cut on it, since replayed candles are old.
    received_at: AwareDatetime
    decision_time: AwareDatetime
    symbol: Symbol
    strategy: str
    feature_version: str
    features: Features
    prediction: Signal
    model_version: str


def create_predictions_table(url: str) -> None:
    with psycopg.connect(url) as connection:
        connection.execute(SCHEMA)


def record_prediction(url: str, record: PredictionRecord) -> None:
    columns = [
        "received_at",
        "decision_time",
        "symbol",
        "strategy",
        "feature_version",
        *FEATURE_COLUMNS,
        "prediction",
        "model_version",
    ]
    values = [
        record.received_at,
        record.decision_time,
        record.symbol.value,
        record.strategy,
        record.feature_version,
        *(getattr(record.features, name) for name in FEATURE_COLUMNS),
        record.prediction.value,
        record.model_version,
    ]
    query = sql.SQL("INSERT INTO {table} ({columns}) VALUES ({values})").format(
        table=TABLE,
        columns=sql.SQL(", ").join(sql.Identifier(name) for name in columns),
        values=sql.SQL(", ").join(sql.SQL("%s") for _ in columns),
    )
    with psycopg.connect(url) as connection:
        connection.execute(query, values)
