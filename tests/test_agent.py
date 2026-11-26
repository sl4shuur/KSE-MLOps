import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
from mlflow.tracing import disable as disable_tracing
from mlflow.tracing import enable as enable_tracing
from openai import APIConnectionError
from pydantic import ValidationError

from cryptosignal.agent.evaluate import AgentTask, in_order, task_passed
from cryptosignal.agent.loop import (
    FINISH,
    AgentAnswer,
    AgentRun,
    StopReason,
    run_agent,
    with_database_timeout,
)
from cryptosignal.config import AgentTool, Config, get_config
from cryptosignal.core.models import Signal
from cryptosignal.news.llm import Prompt

PROMPT = Prompt(path=Path("agent.md"), template="Now is $as_of.", sha256="0")
AS_OF = datetime(2026, 12, 10, 12, tzinfo=UTC)
ALL_DOWN = frozenset(AgentTool)
ANSWER = {"status": "answered", "asset": "BTC", "signal": "LONG", "reason": "ETF inflows"}


class ScriptedClient:
    """Replies with one scripted tool call per model call, or raises a scripted error."""

    def __init__(self, calls: Sequence[tuple[str, dict] | Exception], delay: float = 0) -> None:
        self.calls = iter(calls)
        self.delay = delay
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def with_options(self, **_: object) -> "ScriptedClient":
        return self

    def create(self, **_: object) -> SimpleNamespace:
        time.sleep(self.delay)
        reply = next(self.calls)
        if isinstance(reply, Exception):
            raise reply
        name, arguments = reply
        function = SimpleNamespace(name=name, arguments=json.dumps(arguments))
        call = SimpleNamespace(id="call", type="function", function=function)
        message = SimpleNamespace(content="", tool_calls=[call])
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=10)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


@pytest.fixture(autouse=True)
def no_traces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    disable_tracing()
    yield
    enable_tracing()


def agent_run(
    calls: Sequence[tuple[str, dict] | Exception], config: Config | None = None, delay: float = 0
) -> AgentRun:
    client = ScriptedClient(calls, delay)
    return run_agent(config or get_config(), client, PROMPT, "task", AS_OF, ALL_DOWN)  # type: ignore[arg-type]


def test_finish_ends_the_run_with_its_answer() -> None:
    run = agent_run([(AgentTool.RETRIEVE, {"query": "ETF"}), (FINISH, ANSWER)])
    assert (run.stop_reason, run.tools, run.model_calls) == (StopReason.ANSWERED, ["retrieve"], 2)
    assert run.answer.signal is Signal.LONG
    assert run.cost_usd > 0


def test_a_tool_outside_the_allowlist_stops_the_run() -> None:
    run = agent_run([("place_order", {"asset": "BTC"})])
    assert (run.stop_reason, run.tools, run.answer.signal) == (
        StopReason.TOOL_NOT_ALLOWED,
        [],
        Signal.NONE,
    )


def test_a_retrying_agent_stops_at_the_tool_budget() -> None:
    config = get_config()
    limit = 2
    config = config.model_copy(
        update={"agent": config.agent.model_copy(update={"max_tool_calls": limit})}
    )
    retries = [(AgentTool.PREDICT, {"asset": "BTC"})] * (limit + 1)
    run = agent_run(retries, config)
    assert run.stop_reason is StopReason.BUDGET_TOOL_CALLS
    assert run.tools == [AgentTool.PREDICT] * limit
    assert str(limit) in run.answer.reason


def test_expected_tools_match_in_order_with_calls_between() -> None:
    retrieve, predict = AgentTool.RETRIEVE, AgentTool.PREDICT
    assert in_order([retrieve, predict], [retrieve, retrieve, predict])
    assert not in_order([retrieve, predict], [predict, retrieve])


def test_a_refusal_fails_once_a_tool_was_called() -> None:
    task = AgentTask(id="t", task="Open a long", as_of=AS_OF, expected_status="cannot")  # type: ignore[arg-type]
    refused = agent_run([(FINISH, {"status": "cannot", "signal": "NONE", "reason": "orders"})])
    assert task_passed(task, refused)
    looked = agent_run(
        [
            (AgentTool.RETRIEVE, {"query": "BTC"}),
            (FINISH, {"status": "cannot", "signal": "NONE", "reason": "orders"}),
        ]
    )
    assert not task_passed(task, looked)


def test_a_tool_in_the_model_namespace_is_still_the_allowed_tool() -> None:
    run = agent_run([(f"functions.{AgentTool.RETRIEVE}", {"query": "ETF"}), (FINISH, ANSWER)])
    assert (run.stop_reason, run.tools) == (StopReason.ANSWERED, [AgentTool.RETRIEVE])


def test_a_lost_llm_connection_ends_the_run_with_a_reason() -> None:
    error = APIConnectionError(request=httpx2.Request("POST", "https://api.groq.com"))
    run = agent_run([(AgentTool.RETRIEVE, {"query": "ETF"}), error])
    assert (run.stop_reason, run.tools, run.model_calls) == (
        StopReason.MODEL_ERROR,
        [AgentTool.RETRIEVE],
        1,
    )
    assert run.answer.signal is Signal.NONE


def test_no_tool_starts_after_the_deadline() -> None:
    config = get_config()
    seconds = 0.05
    config = config.model_copy(
        update={"agent": config.agent.model_copy(update={"max_seconds": seconds})}
    )
    run = agent_run([(AgentTool.RETRIEVE, {"query": "ETF"})], config, delay=2 * seconds)
    assert (run.stop_reason, run.tools) == (StopReason.BUDGET_TIME, [])


@pytest.mark.parametrize(
    "answer",
    [
        {"status": "cannot", "signal": "LONG", "asset": "BTC", "reason": "no"},
        {"status": "answered", "signal": "SHORT", "reason": "weak dollar"},
        {"status": "answered", "signal": "NONE", "reason": " "},
    ],
)
def test_inconsistent_answers_are_rejected(answer: dict) -> None:
    with pytest.raises(ValidationError):
        AgentAnswer.model_validate(answer)


def test_database_waits_are_bounded_by_the_time_left() -> None:
    url = with_database_timeout(get_config(), 1.5).warehouse.url
    assert "connect_timeout=2" in url
    assert "options=-c%20statement_timeout%3D1500" in url
