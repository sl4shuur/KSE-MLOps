"""Command-line interface for the drift reference and the scheduled drift job."""

import rich_click as click
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from psycopg import Error as DatabaseError

from cryptosignal.cli_common import CONTEXT_SETTINGS
from cryptosignal.config import get_config
from cryptosignal.monitor.drift import build_reference, run_drift, save_reference

# A failed push raises urllib.error.URLError, an OSError.
ERRORS = (ValueError, OSError, DatabaseError, MlflowException)


@click.group(context_settings=CONTEXT_SETTINGS, help="[bold]Drift monitoring.[/]")
def monitor() -> None:
    """Group of monitoring commands."""


@monitor.command(
    help="Store the training reference of a model version (default: the served alias)."
)
@click.option("--version", help="Registered model version; defaults to serve.model_alias.")
def reference(version: str | None) -> None:
    config = get_config()
    try:
        if version is None:
            # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.client.html#mlflow.client.MlflowClient.get_model_version_by_alias
            version = (
                MlflowClient(config.train.tracking_uri)
                .get_model_version_by_alias(config.train.model_name, config.serve.model_alias)
                .version
            )
        frame = build_reference(config, str(version))
        save_reference(config.warehouse.url, frame)
    except ERRORS as error:
        raise click.ClickException(f"{error}") from error
    click.echo(f"Stored {len(frame)} reference rows for model version {version}")


@monitor.command(
    help="Compare the last window of served requests with its reference and push metrics."
)
def drift() -> None:
    try:
        run_drift(get_config())
    except ERRORS as error:
        raise click.ClickException(f"{error}") from error


if __name__ == "__main__":
    monitor()
