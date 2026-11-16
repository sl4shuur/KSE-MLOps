"""Alias moves in the model registry: promotion by the owner, rollback by the drift alert."""

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from cryptosignal.config import Config


def alias_version(client: MlflowClient, name: str, alias: str) -> str | None:
    try:
        # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.client.html#mlflow.client.MlflowClient.get_model_version_by_alias
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def promote(config: Config, version: str) -> str | None:
    """Point the serving alias at `version`; the old target becomes the rollback alias."""
    client = MlflowClient(config.train.tracking_uri)
    name, serving = config.train.model_name, config.serve.model_alias
    current = alias_version(client, name, serving)

    # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.client.html#mlflow.client.MlflowClient.set_registered_model_alias
    if current is not None and current != version:
        client.set_registered_model_alias(name, config.serve.rollback_alias, current)
    client.set_registered_model_alias(name, serving, version)
    return current


def choose_rollback(current: str | None, previous: str | None, alerted: str) -> str | None:
    """Roll back only while the alerted version still serves and an older one is known."""
    if current != alerted or previous is None or previous == current:
        return None
    return previous


def roll_back(config: Config, alerted: str) -> str | None:
    """Move the serving alias back to the rollback alias; None when nothing should change."""
    client = MlflowClient(config.train.tracking_uri)
    name = config.train.model_name
    current = alias_version(client, name, config.serve.model_alias)
    target = choose_rollback(
        current, alias_version(client, name, config.serve.rollback_alias), alerted
    )
    if target is None:
        return None
    client.set_registered_model_alias(name, config.serve.model_alias, target)

    # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.client.html#mlflow.client.MlflowClient.set_model_version_tag
    client.set_model_version_tag(name, alerted, "rolled_back_by", "drift alert")
    return target
