"""Command-line interface for historical candle ingestion."""

from datetime import datetime

import rich_click as click
from pybit.exceptions import FailedRequestError, InvalidRequestError
from requests.exceptions import RequestException

from cryptosignal.cli_common import CONTEXT_SETTINGS
from cryptosignal.config import get_config
from cryptosignal.core.models import CandleBatch, Symbol
from cryptosignal.data import ingest


@click.command(
    context_settings=CONTEXT_SETTINGS,
    help="[bold]Download historical Bybit candles.[/]",
    epilog="[dim]Tip: use [bold cyan]-h[/] as a shortcut for [bold cyan]--help[/].[/]",
)
@click.option("--symbol", type=click.Choice(Symbol), required=True)
@click.option("--start", required=True, help="Inclusive ISO timestamp with UTC offset.")
@click.option("--end", required=True, help="Exclusive ISO timestamp with UTC offset.")
def main(symbol: Symbol, start: str, end: str) -> None:
    """Save a complete interval of one-minute Bybit futures candles."""
    try:
        batch = CandleBatch(
            symbol=symbol, start=datetime.fromisoformat(start), end=datetime.fromisoformat(end)
        )
        result = ingest(batch, get_config().data.directory)
    except (
        ValueError,
        FailedRequestError,
        InvalidRequestError,
        RequestException,
        OSError,
    ) as error:
        raise click.ClickException(f"{error}") from error
    click.echo(f"Saved {result.row_count} candles to {result.path}")


if __name__ == "__main__":
    main()
