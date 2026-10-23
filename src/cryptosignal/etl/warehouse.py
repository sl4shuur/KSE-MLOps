"""PostgreSQL warehouse tables filled by the daily pipeline."""

from datetime import datetime

import pandas as pd
import psycopg

# Composing identifiers and column lists: https://www.psycopg.org/psycopg3/docs/api/sql.html#module-usage
from psycopg import sql

from cryptosignal.dataset.features import FEATURE_COLUMNS, FEATURE_VERSION

CANDLE_COLUMNS = ("symbol", "timestamp", "open", "high", "low", "close", "volume", "turnover")
FEATURE_TABLE_COLUMNS = (
    "symbol",
    "strategy",
    "feature_version",
    "timeframe",
    "lookback",
    "decision_time",
    *FEATURE_COLUMNS,
    "label",
    "label_end_time",
)
SCHEMA = sql.SQL("""
CREATE TABLE IF NOT EXISTS candles (
    symbol text NOT NULL,
    timestamp timestamptz NOT NULL,
    open double precision NOT NULL,
    high double precision NOT NULL,
    low double precision NOT NULL,
    close double precision NOT NULL,
    volume double precision NOT NULL,
    turnover double precision NOT NULL,
    PRIMARY KEY (symbol, timestamp)
);
CREATE TABLE IF NOT EXISTS features (
    symbol text NOT NULL,
    strategy text NOT NULL,
    feature_version text NOT NULL,
    timeframe interval NOT NULL,
    lookback interval NOT NULL,
    decision_time timestamptz NOT NULL,
    {feature_columns},
    label text,
    label_end_time timestamptz,
    PRIMARY KEY (symbol, strategy, feature_version, decision_time)
);
""").format(
    feature_columns=sql.SQL(",\n    ").join(
        sql.SQL("{} double precision").format(sql.Identifier(name)) for name in FEATURE_COLUMNS
    )
)


def replace_interval(
    url: str,
    symbol: str,
    start: datetime,
    end: datetime,
    candles: pd.DataFrame,
    features: pd.DataFrame,
) -> None:
    """Delete then insert one symbol's interval in one transaction; a rerun adds no duplicates."""

    # The connection block commits on success and rolls back on error: https://www.psycopg.org/psycopg3/docs/basic/usage.html#connection-context
    with psycopg.connect(url) as connection, connection.cursor() as cursor:
        cursor.execute(SCHEMA)
        cursor.execute(
            "DELETE FROM candles WHERE symbol = %s AND timestamp >= %s AND timestamp < %s",
            (symbol, start, end),
        )
        cursor.execute(
            "DELETE FROM features WHERE symbol = %s AND feature_version = %s"
            " AND decision_time >= %s AND decision_time < %s",
            (symbol, FEATURE_VERSION, start, end),
        )
        _insert_rows(cursor, "candles", candles.loc[:, list(CANDLE_COLUMNS)])
        _insert_rows(cursor, "features", features.loc[:, list(FEATURE_TABLE_COLUMNS)])


def _insert_rows(cursor: psycopg.Cursor, table: str, frame: pd.DataFrame) -> None:
    query = sql.SQL("INSERT INTO {table} ({columns}) VALUES ({values})").format(
        table=sql.Identifier(table),
        columns=sql.SQL(", ").join(sql.Identifier(name) for name in frame.columns),
        values=sql.SQL(", ").join(sql.SQL("%s") for _ in frame.columns),
    )
    rows = frame.astype(object).where(frame.notna(), None).itertuples(index=False, name=None)

    # https://www.psycopg.org/psycopg3/docs/basic/usage.html#main-objects-in-psycopg-3
    cursor.executemany(query, list(rows))


def read_interval(
    url: str, table: str, time_column: str, start: datetime, end: datetime
) -> pd.DataFrame:
    query = sql.SQL("SELECT * FROM {table} WHERE {time} >= %s AND {time} < %s").format(
        table=sql.Identifier(table), time=sql.Identifier(time_column)
    )
    with psycopg.connect(url) as connection, connection.cursor() as cursor:
        cursor.execute(query, (start, end))
        columns = [column.name for column in cursor.description or ()]
        return pd.DataFrame(cursor.fetchall(), columns=pd.Index(columns))
