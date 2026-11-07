"""Command-line interface for news collection, index rebuilds, and evaluation."""

import logging
from datetime import UTC, datetime
from pathlib import Path

import rich_click as click
from openai import OpenAIError
from psycopg import Error as DatabaseError
from requests.exceptions import RequestException

from cryptosignal.cli_common import CONTEXT_SETTINGS
from cryptosignal.config import get_config
from cryptosignal.news import evaluate as evaluation
from cryptosignal.news import index
from cryptosignal.news.sources import RssNewsSource, save_items

ERRORS = (ValueError, OSError, RequestException, DatabaseError, OpenAIError)

# The OpenAI client logs every HTTP request at INFO through its `httpx2` logger.
logging.getLogger("httpx2").setLevel(logging.WARNING)


@click.group(
    context_settings=CONTEXT_SETTINGS, help="[bold]News corpus, index, and LLM evaluation.[/]"
)
def news() -> None:
    """Group of news commands."""


@news.command(help="Save the current RSS items as a JSON-lines snapshot.")
def collect() -> None:
    config = get_config()
    try:
        items = RssNewsSource(config.news.rss_url).fetch()
        path = config.news.rss_directory / f"{datetime.now(UTC):%Y%m%dT%H%MZ}.jsonl"
        save_items(items, path)
    except ERRORS as error:
        raise click.ClickException(f"{error}") from error
    click.echo(f"Saved {len(items)} items to {path}")


@news.command(name="index", help="Rebuild the vector index from a corpus file.")
@click.option(
    "--corpus", type=click.Path(exists=True, path_type=Path), help="Defaults to news.eval_set."
)
def rebuild(corpus: Path | None) -> None:
    config = get_config()
    try:
        documents, chunks = index.rebuild_index(config, corpus or config.news.eval_set)
    except ERRORS as error:
        raise click.ClickException(f"{error}") from error
    click.echo(f"Indexed {documents} documents as {chunks} chunks")


@news.command(help="Answer the evaluation set and log one MLflow run.")
@click.option("--top-k", type=click.IntRange(min=0), help="Retrieved chunks; 0 is LLM-only.")
def evaluate(top_k: int | None) -> None:
    config = get_config()
    try:
        result = evaluation.evaluate(config, config.news.top_k if top_k is None else top_k)
    except ERRORS as error:
        raise click.ClickException(f"{error}") from error
    click.echo(
        f"Run {result.run_id}: " + ", ".join(f"{k} {v:.3f}" for k, v in result.metrics.items())
    )


if __name__ == "__main__":
    news()
