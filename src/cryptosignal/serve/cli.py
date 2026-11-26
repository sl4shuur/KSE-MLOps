"""Command-line interface for bring-up checks and requests to the deployed services."""

import os
import time
from datetime import UTC, date, datetime, timedelta

import numpy as np
import psycopg
import requests
import rich_click as click
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from psycopg import sql

from cryptosignal.cli_common import CONTEXT_SETTINGS
from cryptosignal.config import Config, get_config
from cryptosignal.dataset.features import FEATURE_COLUMNS, FEATURE_VERSION
from cryptosignal.monitor.drift import read_reference
from cryptosignal.serve.predictions import Features, PredictRequest
from cryptosignal.serve.registry import alias_version
from cryptosignal.serve.registry import promote as promote_version

# Seconds a smoke or replay request may take, model inference included.
REQUEST_TIMEOUT_SECONDS = 30

# Grafana's email contact point and SMTP login, read from .env into the cluster Secret.
ALERT_SETTINGS = ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "ALERT_EMAIL")

# Replay pace; design 6.3 sets one request per second for test replay.
REPLAY_INTERVAL_SECONDS = 1.0


@click.group(context_settings=CONTEXT_SETTINGS, help="[bold]Deployed services.[/]")
def serve() -> None:
    """Group of serving commands."""


def feature_requests(
    config: Config, start: datetime, end: datetime, newest_only: bool = False
) -> list[PredictRequest]:
    """Warehouse feature rows of the served strategy and feature version in [start, end)."""
    query = sql.SQL(
        "SELECT symbol, decision_time, {columns} FROM features"
        " WHERE strategy = %s AND feature_version = %s"
        " AND decision_time >= %s AND decision_time < %s"
        " ORDER BY decision_time {order}, symbol {limit}"
    ).format(
        columns=sql.SQL(", ").join(sql.Identifier(name) for name in FEATURE_COLUMNS),
        order=sql.SQL("DESC" if newest_only else "ASC"),
        limit=sql.SQL("LIMIT 1" if newest_only else ""),
    )
    params = (config.serve.strategy.value, FEATURE_VERSION, start, end)
    with psycopg.connect(config.warehouse.url) as connection:
        rows = connection.execute(query, params).fetchall()
    return [
        PredictRequest(
            symbol=row[0],
            decision_time=row[1],
            feature_version=FEATURE_VERSION,
            features=Features(**dict(zip(FEATURE_COLUMNS, row[2:], strict=True))),
        )
        for row in rows
    ]


def latest_feature_row(config: Config) -> PredictRequest | None:
    """Newest warehouse feature row of the served strategy, or None if the ETL never ran."""
    rows = feature_requests(config, datetime.min.replace(tzinfo=UTC), datetime.now(UTC), True)
    return rows[0] if rows else None


def shift_feature(
    requests: list[PredictRequest], feature: str, factor: float, fraction: float, seed: int
) -> list[PredictRequest]:
    """Multiply `feature` by `factor` in a random `fraction` of the requests."""
    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(len(requests), size=round(fraction * len(requests)), replace=False))
    return [
        request.model_copy(
            update={
                "features": request.features.model_copy(
                    update={feature: getattr(request.features, feature) * factor}
                )
            }
        )
        if index in chosen
        else request
        for index, request in enumerate(requests)
    ]


def post_prediction(
    url: str, request: PredictRequest, timeout: float = REQUEST_TIMEOUT_SECONDS
) -> dict:
    response = requests.post(
        f"{url}/predict", json=request.model_dump(mode="json"), timeout=timeout
    )
    if not response.ok:
        raise click.ClickException(f"{response.status_code}: {response.text}")
    return response.json()


def count_news_chunks(config: Config) -> int:
    with psycopg.connect(config.warehouse.url) as connection:
        row = connection.execute("SELECT count(*) FROM news_chunks").fetchone()
    return 0 if row is None else row[0]


def missing_prerequisites(config: Config) -> list[str]:
    """What `make up` needs in the compose stores, each with the command that provides it."""
    problems = []
    if not config.llm.api_key.get_secret_value():
        problems.append("GROQ_API_KEY is empty: fill .env")
    for name in ALERT_SETTINGS:
        if not os.environ.get(name):
            problems.append(f"{name} is empty: fill .env (see .env.example)")
    name, alias = config.train.model_name, config.serve.model_alias
    version = alias_version(MlflowClient(config.train.tracking_uri), name, alias)
    if version is None:
        problems.append(f"No {name}@{alias}: run `make data-pull` and `make train ALIAS={alias}`")
    elif read_reference(config.warehouse.url, version).empty:
        problems.append(f"No drift reference for version {version}: run `make reference`")
    try:
        if count_news_chunks(config) == 0:
            problems.append("The news index is empty: run `make news-index`")
    except psycopg.Error:
        problems.append("No news index: run `make news-index`")
    try:
        if latest_feature_row(config) is None:
            problems.append("No warehouse features to replay: run `make etl-run DAY=...`")
    except psycopg.Error:
        problems.append("No warehouse features table: run `make etl-run DAY=...`")
    return problems


@serve.command(help="Check that the registry, index, and warehouse hold what the cluster needs.")
def check() -> None:
    problems = missing_prerequisites(get_config())
    if problems:
        raise click.ClickException("Prerequisites missing:\n- " + "\n- ".join(problems))
    click.echo("Prerequisites present")


@serve.command(help="Send the newest warehouse feature row to the ML service.")
@click.option("--url", required=True, help="ML service base URL, e.g. http://ml-service.")
def smoke(url: str) -> None:
    request = latest_feature_row(get_config())
    if request is None:
        raise click.ClickException("No warehouse features to send")
    click.echo(f"Smoke request answered: {post_prediction(url, request)}")


@serve.command(help="Send one ETL day of feature rows to the ML service, optionally shifted.")
@click.option("--url", required=True, help="ML service base URL, e.g. http://ml-service.")
@click.option("--day", type=click.DateTime(["%Y-%m-%d"]), required=True, help="UTC day to replay.")
@click.option("--feature", type=click.Choice(FEATURE_COLUMNS), help="Feature to shift.")
@click.option("--factor", type=float, default=2.0, show_default=True, help="Shift multiplier.")
@click.option("--fraction", type=float, default=0.3, show_default=True, help="Rows shifted.")
def replay(url: str, day: datetime, feature: str | None, factor: float, fraction: float) -> None:
    config = get_config()
    start = datetime.combine(date(day.year, day.month, day.day), datetime.min.time(), UTC)
    rows = feature_requests(config, start, start + timedelta(days=1))
    if not rows:
        raise click.ClickException(f"No warehouse features on {start:%Y-%m-%d}")
    if feature:
        rows = shift_feature(rows, feature, factor, fraction, config.train.seed)
    for request in rows:
        post_prediction(url, request)
        time.sleep(REPLAY_INTERVAL_SECONDS)
    shift = f", {feature} x{factor} in {fraction:.0%} of rows" if feature else ""
    click.echo(f"Replayed {len(rows)} rows of {start:%Y-%m-%d}{shift}")


@serve.command(
    help="Point the serving alias at a model version; the old one becomes the rollback alias."
)
@click.option("--version", required=True, help="Registered model version to serve.")
def promote(version: str) -> None:
    config = get_config()
    try:
        old = promote_version(config, version)
    except MlflowException as error:
        raise click.ClickException(f"{error}") from error
    click.echo(
        f"{config.serve.model_alias} -> version {version}; "
        f"{config.serve.rollback_alias} -> version {old}"
    )


if __name__ == "__main__":
    serve()
