"""Command-line interface for model training and run reproduction."""

import rich_click as click
from mlflow.exceptions import MlflowException

from cryptosignal.cli_common import CONTEXT_SETTINGS
from cryptosignal.config import get_config
from cryptosignal.train import run


@click.command(
    context_settings=CONTEXT_SETTINGS,
    help="[bold]Train signal models on the DVC data version of HEAD and track them in MLflow.[/]",
    epilog="[dim]Tip: use [bold cyan]-h[/] as a shortcut for [bold cyan]--help[/].[/]",
)
@click.option("--alias", help="Registry alias to point at the new model version, e.g. champion.")
@click.option(
    "--reproduce",
    "run_id",
    help="Retrain a logged run from its commit and data version and compare its score.",
)
def train(alias: str | None, run_id: str | None) -> None:
    """Train and register a model, or reproduce a logged run."""
    config = get_config()
    try:
        result = run.reproduce(config, run_id) if run_id else run.train(config, alias=alias)
    except (ValueError, OSError, MlflowException) as error:
        raise click.ClickException(f"{error}") from error
    click.echo(f"Run {result.run_id}: validation macro-F1 {result.validation_macro_f1:.4f}")
    if result.model_version:
        click.echo(f"Registered {config.train.model_name} version {result.model_version}")


if __name__ == "__main__":
    train()
