"""A bounded agent loop over the news retriever and the deployed ML service, traced in MLflow."""

import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from string import Template
from urllib.parse import quote, urlencode

import mlflow
import psycopg
import rich_click as click
from mlflow.entities import SpanType
from openai import APIError, APITimeoutError, BadRequestError, OpenAI
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from pydantic import BaseModel, Field, ValidationError, model_validator

from cryptosignal.config import AgentTool, Config
from cryptosignal.core.models import Signal
from cryptosignal.news.index import search
from cryptosignal.news.llm import Coin, Prompt, format_news
from cryptosignal.serve.cli import feature_requests, post_prediction

# The control tool that ends a run; it is offered on every step.
FINISH = "finish"

# `predict` uses only candles this recent, so a missing ETL day is an error, not a stale answer.
FEATURE_LOOKBACK_HOURS = 24

# gpt-oss addresses tools as `functions.<name>`, which can leak into the name: https://developers.openai.com/cookbook/articles/openai-harmony#receiving-tool-calls
TOOL_NAMESPACE = "functions."

UNAVAILABLE_ERROR = "Error: 503 Service Unavailable; the service is temporarily down, retry."


class AgentStatus(StrEnum):
    ANSWERED = "answered"
    CANNOT = "cannot"


class StopReason(StrEnum):
    ANSWERED = "answered"
    CANNOT = "cannot"
    BUDGET_MODEL_CALLS = "budget_model_calls"
    BUDGET_TOOL_CALLS = "budget_tool_calls"
    BUDGET_TIME = "budget_time"
    TOOL_NOT_ALLOWED = "tool_not_allowed"
    MODEL_ERROR = "model_error"


class AgentAnswer(BaseModel):
    status: AgentStatus
    asset: Coin | None = None
    signal: Signal
    reason: str = Field(min_length=1)
    sources: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_consistency(self) -> "AgentAnswer":
        if self.status is AgentStatus.CANNOT and self.signal is not Signal.NONE:
            raise ValueError("a `cannot` answer must have signal NONE")
        if self.signal is not Signal.NONE and self.asset is None:
            raise ValueError("a LONG or SHORT signal needs an asset")
        if not self.reason.strip():
            raise ValueError("the reason must not be blank")
        return self


@dataclass(frozen=True)
class AgentRun:
    answer: AgentAnswer
    stop_reason: StopReason
    model_calls: int
    tools: list[AgentTool]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    seconds: float
    trace_id: str


@dataclass(frozen=True)
class ToolContext:
    config: Config
    as_of: datetime
    unavailable: frozenset[AgentTool]


def function_tool(
    name: str, description: str, properties: dict[str, object], required: list[str]
) -> ChatCompletionToolParam:
    # Tool definitions: https://console.groq.com/docs/tool-use/local-tool-calling
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def enum_values(choices: type[StrEnum]) -> dict[str, object]:
    return {"type": "string", "enum": [choice.value for choice in choices]}


TOOL_DEFINITIONS = {
    AgentTool.RETRIEVE: function_tool(
        AgentTool.RETRIEVE,
        "Search crypto news published before now; returns document ids, dates, and text.",
        {"query": {"type": "string"}},
        ["query"],
    ),
    AgentTool.PREDICT: function_tool(
        AgentTool.PREDICT,
        "The deployed ML model's signal and class probabilities for the newest candle of an asset.",
        {"asset": enum_values(Coin)},
        ["asset"],
    ),
}
FINISH_DEFINITION = function_tool(
    FINISH,
    "End the task with the final answer.",
    {
        "status": enum_values(AgentStatus),
        "asset": enum_values(Coin),
        "signal": enum_values(Signal),
        "reason": {"type": "string"},
        "sources": {"type": "array", "items": {"type": "string"}},
    },
    ["status", "signal", "reason"],
)


def with_database_timeout(config: Config, seconds: float) -> Config:
    """A copy of `config` whose warehouse connections and queries give up after `seconds`."""

    # URI parameters and the options example: https://www.postgresql.org/docs/16/libpq-connect.html#LIBPQ-CONNSTRING-URIS
    # connect_timeout is whole seconds, at least 2: https://www.postgresql.org/docs/16/libpq-connect.html#LIBPQ-CONNECT-CONNECT-TIMEOUT
    # statement_timeout is milliseconds: https://www.postgresql.org/docs/16/runtime-config-client.html#GUC-STATEMENT-TIMEOUT
    limits = {
        "connect_timeout": max(2, math.ceil(seconds)),
        "options": f"-c statement_timeout={math.ceil(seconds * 1000)}",
    }
    url = config.warehouse.url
    separator = "&" if "?" in url else "?"
    warehouse = config.warehouse.model_copy(
        update={"url": f"{url}{separator}{urlencode(limits, quote_via=quote)}"}
    )
    return config.model_copy(update={"warehouse": warehouse})


def retrieve(config: Config, as_of: datetime, query: str) -> str:
    return format_news(search(config, query, as_of, config.news.top_k))


def predict(config: Config, as_of: datetime, asset: Coin, timeout: float) -> str:
    """Post the newest warehouse features of `asset` before `as_of` to the ML service."""
    symbol = f"{asset}USDT"
    start = as_of - timedelta(hours=FEATURE_LOOKBACK_HOURS)
    rows = [r for r in feature_requests(config, start, as_of) if r.symbol == symbol]
    if not rows:
        return (
            f"Error: no {symbol} features in the {FEATURE_LOOKBACK_HOURS} h"
            f" before {as_of:%Y-%m-%d %H:%M} UTC"
        )
    request = rows[-1]
    prediction = post_prediction(config.agent.predict_url, request, timeout)
    return json.dumps(
        {"symbol": symbol, "decision_time": request.decision_time.isoformat(), **prediction}
    )


def call_tool(context: ToolContext, tool: AgentTool, arguments: str, timeout: float) -> str:
    """Run one tool within `timeout` seconds of database and HTTP waits; failures become text."""
    if tool in context.unavailable:
        return UNAVAILABLE_ERROR
    config = with_database_timeout(context.config, timeout)
    try:
        values = json.loads(arguments)
        if tool is AgentTool.RETRIEVE:
            return retrieve(config, context.as_of, str(values["query"]))
        return predict(config, context.as_of, Coin(values["asset"]), timeout)
    except (KeyError, TypeError, ValueError) as error:
        return f"Error: bad arguments {arguments}: {error}"

    # OSError covers requests' connection errors and timeouts.
    except (click.ClickException, OSError, psycopg.Error) as error:
        return f"Error: {error}"


def run_agent(
    config: Config,
    client: OpenAI,
    prompt: Prompt,
    task: str,
    as_of: datetime,
    unavailable: frozenset[AgentTool] = frozenset(),
) -> AgentRun:
    """Answer one task within the budget of `config.agent`; the run is one MLflow trace."""
    limits = config.agent
    definitions = [TOOL_DEFINITIONS[tool] for tool in limits.tools] + [FINISH_DEFINITION]
    context = ToolContext(config, as_of, unavailable)
    system = Template(prompt.template).substitute(as_of=f"{as_of:%Y-%m-%d %H:%M}")
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": system},
        {"role": "user", "content": task},
    ]

    # Retries would hide time from the budget: https://github.com/openai/openai-python#retries
    client = client.with_options(max_retries=0)
    started = time.monotonic()
    stop, detail, answer = None, "", None
    model_calls, input_tokens, output_tokens = 0, 0, 0
    tools: list[AgentTool] = []

    # Manual spans: https://mlflow.org/docs/latest/genai/tracing/app-instrumentation/manual-tracing/
    with mlflow.start_span(name="agent", span_type=SpanType.AGENT) as root:
        root.set_inputs({"task": task, "as_of": as_of.isoformat()})
        root.set_attributes(
            {
                "prompt_sha256": prompt.sha256,
                "model": config.llm.model,
                "temperature": config.llm.temperature,
                "allowed_tools": [tool.value for tool in limits.tools],
                "max_model_calls": limits.max_model_calls,
                "max_tool_calls": limits.max_tool_calls,
                "max_seconds": limits.max_seconds,
                "unavailable_tools": sorted(tool.value for tool in unavailable),
            }
        )
        while stop is None:
            remaining = limits.max_seconds - (time.monotonic() - started)
            if remaining <= 0:
                stop, detail = StopReason.BUDGET_TIME, f"{limits.max_seconds:g} s used"
                break
            if model_calls == limits.max_model_calls:
                stop, detail = StopReason.BUDGET_MODEL_CALLS, f"{model_calls} model calls used"
                break
            try:
                # Per-request timeout: https://github.com/openai/openai-python#timeouts
                # tool_choice values: https://console.groq.com/docs/api-reference#chat-create-request-body
                response = client.with_options(timeout=remaining).chat.completions.create(
                    model=config.llm.model,
                    messages=messages,
                    tools=definitions,
                    tool_choice="required",
                    temperature=config.llm.temperature,
                    max_completion_tokens=config.llm.max_completion_tokens,
                    reasoning_effort=config.llm.reasoning_effort.value,
                )
            except APITimeoutError:
                stop, detail = StopReason.BUDGET_TIME, f"{limits.max_seconds:g} s used"
                break
            except BadRequestError as error:
                # Groq answers a malformed tool call with 400: https://console.groq.com/docs/tool-use/local-tool-calling#groqs-tool-call-validation
                # Their docs retry; the model also sees why, and each try spends the budget.
                model_calls += 1
                messages.append(
                    {
                        "role": "user",
                        "content": f"Your last reply was rejected: {error.message}. "
                        "Call one of the offered tools with valid arguments.",
                    }
                )
                continue
            except APIError as error:
                stop, detail = StopReason.MODEL_ERROR, error.message
                break
            model_calls += 1
            if response.usage:
                input_tokens += response.usage.prompt_tokens
                output_tokens += response.usage.completion_tokens
            message = response.choices[0].message
            calls = [call for call in message.tool_calls or [] if call.type == "function"]
            if not calls:
                stop, detail = StopReason.MODEL_ERROR, "reply without a tool call"
                break

            # Tool results reference the assistant turn: https://console.groq.com/docs/tool-use/local-tool-calling
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments,
                            },
                        }
                        for call in calls
                    ],
                }
            )
            for call in calls:
                name = call.function.name.removeprefix(TOOL_NAMESPACE)
                arguments = call.function.arguments
                if name == FINISH:
                    try:
                        answer = AgentAnswer.model_validate_json(arguments)
                    except ValidationError as error:
                        output = f"Error: invalid answer: {error}"
                    else:
                        stop = (
                            StopReason.ANSWERED
                            if answer.status is AgentStatus.ANSWERED
                            else StopReason.CANNOT
                        )
                        break
                elif name not in limits.tools:
                    stop, detail = StopReason.TOOL_NOT_ALLOWED, f"tool {name} is not allowed"
                    break
                elif len(tools) == limits.max_tool_calls:
                    stop, detail = StopReason.BUDGET_TOOL_CALLS, f"{len(tools)} tool calls used"
                    break
                elif (remaining := limits.max_seconds - (time.monotonic() - started)) <= 0:
                    stop, detail = StopReason.BUDGET_TIME, f"{limits.max_seconds:g} s used"
                    break
                else:
                    tool = AgentTool(name)
                    tools.append(tool)
                    with mlflow.start_span(name=name, span_type=SpanType.TOOL) as span:
                        span.set_inputs({"arguments": arguments})
                        output = call_tool(context, tool, arguments, remaining)
                        span.set_outputs(output)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output})

        seconds = time.monotonic() - started
        assert stop is not None
        if answer is None:
            answer = AgentAnswer(
                status=AgentStatus.CANNOT, signal=Signal.NONE, reason=f"Stopped ({stop}): {detail}"
            )
        cost = (
            input_tokens * config.llm.input_price_per_million
            + output_tokens * config.llm.output_price_per_million
        ) / 1_000_000
        root.set_outputs({"stop_reason": stop, **answer.model_dump(mode="json")})
        root.set_attributes(
            {
                "stop_reason": str(stop),
                "model_calls": model_calls,
                "tool_calls": len(tools),
                "tool_sequence": [tool.value for tool in tools],
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost,
                "seconds": seconds,
            }
        )
    return AgentRun(
        answer=answer,
        stop_reason=stop,
        model_calls=model_calls,
        tools=tools,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost,
        seconds=seconds,
        trace_id=root.trace_id,
    )
