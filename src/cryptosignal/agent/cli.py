"""Command-line interface for one agent run and the agent evaluation."""

import logging
from datetime import UTC, datetime

import mlflow
import rich_click as click
from mlflow.openai import autolog as autolog_openai
from openai import OpenAIError
from psycopg import Error as DatabaseError

from cryptosignal.agent.evaluate import evaluate_agent
from cryptosignal.agent.loop import run_agent
from cryptosignal.cli_common import CONTEXT_SETTINGS
from cryptosignal.config import AgentTool, get_config
from cryptosignal.news.llm import connect_llm, load_prompt

ERRORS = (ValueError, OSError, DatabaseError, OpenAIError)

# The OpenAI client logs every HTTP request at INFO through its `httpx2` logger.
logging.getLogger("httpx2").setLevel(logging.WARNING)


@click.group(context_settings=CONTEXT_SETTINGS, help="[bold]Agent over news and the ML model.[/]")
def agent() -> None:
    """Group of agent commands."""


@agent.command(help="Answer one task; the run is traced in MLflow.")
@click.argument("task")
@click.option(
    "--as-of",
    type=click.DateTime(formats=["%Y-%m-%dT%H:%M"]),
    help="The run's now, UTC, e.g. 2026-12-10T12:00. Defaults to now.",
)
@click.option(
    "--unavailable",
    type=click.Choice([tool.value for tool in AgentTool]),
    help="Make this tool answer 503, to show the budget stopping a retrying agent.",
)
@click.option(
    "--max-tool-calls",
    type=click.IntRange(min=0),
    help="Override agent.max_tool_calls for this run.",
)
def ask(
    task: str, as_of: datetime | None, unavailable: str | None, max_tool_calls: int | None
) -> None:
    config = get_config()
    if max_tool_calls is not None:
        limits = config.agent.model_copy(update={"max_tool_calls": max_tool_calls})
        config = config.model_copy(update={"agent": limits})
    moment = as_of.replace(tzinfo=UTC) if as_of else datetime.now(UTC)
    broken = frozenset({AgentTool(unavailable)} if unavailable else set())
    try:
        client = connect_llm(config)
        mlflow.set_tracking_uri(config.train.tracking_uri)
        mlflow.set_experiment(config.agent.experiment)
        autolog_openai()
        result = run_agent(config, client, load_prompt(config.agent.prompt), task, moment, broken)
    except ERRORS as error:
        raise click.ClickException(f"{error}") from error
    answer = result.answer
    click.echo(f"{result.stop_reason}: {answer.asset} {answer.signal}. {answer.reason}")
    click.echo(
        f"Tools: {', '.join(result.tools) or 'none'}; {result.model_calls} model calls, "
        f"{result.input_tokens + result.output_tokens} tokens, ${result.cost_usd:.5f}, "
        f"{result.seconds:.1f} s; trace {result.trace_id}"
    )


@agent.command(name="eval", help="Run the task set and log one MLflow run.")
@click.option("--temperature", type=click.FloatRange(0, 2), help="Override llm.temperature.")
def evaluate(temperature: float | None) -> None:
    config = get_config()
    if temperature is not None:
        config = config.model_copy(
            update={"llm": config.llm.model_copy(update={"temperature": temperature})}
        )
    try:
        result = evaluate_agent(config)
    except ERRORS as error:
        raise click.ClickException(f"{error}") from error
    summary = ", ".join(f"{name} {value:.4g}" for name, value in result.metrics.items())
    click.echo(f"MLflow run {result.run_id}: {summary}")
