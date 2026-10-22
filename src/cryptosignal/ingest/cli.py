"""Command-line interface for historical candle ingestion."""

import rich_click as click
from pybit.exceptions import FailedRequestError, InvalidRequestError
from requests.exceptions import RequestException

from cryptosignal.cli_common import CONTEXT_SETTINGS, parse_datetime
from cryptosignal.config import get_config
from cryptosignal.core.models import CandleBatch, Symbol
from cryptosignal.ingest import bybit
from cryptosignal.log import setup_logging


@click.command(
    context_settings=CONTEXT_SETTINGS,
    help="[bold]Download historical Bybit candles.[/]",
    epilog="[dim]Tip: use [bold cyan]-h[/] as a shortcut for [bold cyan]--help[/].[/]",
)
@click.option("--symbol", type=click.Choice(Symbol), required=True)
@click.option("--start", required=True, help="Inclusive datetime")
@click.option("--end", required=True, help="Exclusive datetime")
def ingest(symbol: Symbol, start: str, end: str) -> None:
    """Save a complete interval of Bybit futures candles."""
    setup_logging(get_config().logging)
    try:
        batch = CandleBatch(symbol=symbol, start=parse_datetime(start), end=parse_datetime(end))
        result = bybit.ingest(batch, get_config().data.directory)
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
    ingest()
