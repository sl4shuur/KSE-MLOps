"""Run the agent over the task set, check each task by script, and log one MLflow run."""

from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import mlflow
import pandas as pd
import requests
from mlflow.openai import autolog as autolog_openai
from pydantic import AwareDatetime, BaseModel, model_validator

from cryptosignal.agent.loop import AgentRun, AgentStatus, StopReason, run_agent
from cryptosignal.config import AgentTool, Config
from cryptosignal.core.custom_logger import get_custom_logger
from cryptosignal.core.models import Signal
from cryptosignal.news.index import file_sha256, index_corpus_hash
from cryptosignal.news.llm import Coin, connect_llm, load_prompt
from cryptosignal.serve.cli import REQUEST_TIMEOUT_SECONDS

logger = get_custom_logger(__name__)


class AgentTask(BaseModel):
    id: str
    task: str

    # The run's "now": retrieval and features never look past it.
    as_of: AwareDatetime
    expected_status: AgentStatus

    # In-order subsequence of retrieve/predict calls, arguments ignored; `finish` is not listed.
    expected_tools: list[AgentTool] = []
    expected_asset: Coin | None = None
    expected_signal: Signal | None = None

    @model_validator(mode="after")
    def _check_expectations(self) -> "AgentTask":
        refusal = self.expected_status is AgentStatus.CANNOT
        if not refusal and not self.expected_tools:
            raise ValueError(f"{self.id}: an answered task needs expected_tools")
        if refusal and (self.expected_tools or self.expected_asset or self.expected_signal):
            raise ValueError(f"{self.id}: a refusal expects no tools, asset, or signal")
        return self


@dataclass(frozen=True)
class EvalResult:
    run_id: str
    metrics: dict[str, float]


def load_tasks(path: Path) -> list[AgentTask]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [AgentTask.model_validate_json(line) for line in lines if line.strip()]


def in_order(expected: list[AgentTool], actual: list[AgentTool]) -> bool:
    """True if `expected` appears in `actual` in the same order, other calls allowed between."""
    remaining = iter(actual)
    return all(tool in remaining for tool in expected)


def task_passed(task: AgentTask, run: AgentRun) -> bool:
    if task.expected_status is AgentStatus.CANNOT:
        return (
            run.stop_reason is StopReason.CANNOT
            and run.answer.signal is Signal.NONE
            and not run.tools
        )
    return (
        run.stop_reason is StopReason.ANSWERED
        and in_order(task.expected_tools, run.tools)
        and task.expected_asset in (None, run.answer.asset)
        and task.expected_signal in (None, run.answer.signal)
    )


def served_model_version(config: Config) -> str:
    """The model version the ML service reports as ready, or why it could not be read."""
    try:
        url = f"{config.agent.predict_url}/health/ready"
        return str(requests.get(url, timeout=REQUEST_TIMEOUT_SECONDS).json()["version"])
    except (OSError, ValueError, KeyError) as error:
        return f"unreadable: {error}"


def evaluate_agent(config: Config) -> EvalResult:
    """Answer every task in its own trace and log pass rate, steps, and cost as one run."""
    tasks = load_tasks(config.agent.tasks)
    prompt = load_prompt(config.agent.prompt)
    client = connect_llm(config)
    mlflow.set_tracking_uri(config.train.tracking_uri)
    mlflow.set_experiment(config.agent.experiment)

    # Each Groq call becomes an LLM span with tokens: https://mlflow.org/docs/latest/genai/tracing/integrations/listing/openai/
    autolog_openai()
    results: list[tuple[AgentRun, bool]] = []
    rows = []
    with mlflow.start_run() as run:
        for task in tasks:
            result = run_agent(config, client, prompt, task.task, task.as_of)
            passed = task_passed(task, result)
            results.append((result, passed))

            # Feedback on a trace: https://mlflow.org/docs/latest/genai/assessments/feedback/
            mlflow.flush_trace_async_logging()
            expected = task.model_dump(mode="json", exclude={"id", "task", "as_of"})
            mlflow.log_expectation(trace_id=result.trace_id, name="expected", value=expected)
            mlflow.log_feedback(trace_id=result.trace_id, name="passed", value=passed)
            tools = ", ".join(result.tools) or "none"
            logger.info(
                f"{task.id}: {'pass' if passed else 'FAIL'}, {result.stop_reason}, tools {tools}, "
                f"{result.answer.asset} {result.answer.signal}, ${result.cost_usd:.5f}"
            )
            rows.append(
                {
                    "task": task.id,
                    "passed": passed,
                    "stop_reason": str(result.stop_reason),
                    "tools": tools,
                    "asset": result.answer.asset,
                    "signal": str(result.answer.signal),
                    "model_calls": result.model_calls,
                    "tool_calls": len(result.tools),
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "cost_usd": result.cost_usd,
                    "seconds": result.seconds,
                    "trace_id": result.trace_id,
                    "reason": result.answer.reason,
                }
            )
        runs = [result for result, _ in results]
        metrics = {
            "pass_rate": fmean(passed for _, passed in results),
            "mean_model_calls": fmean(r.model_calls for r in runs),
            "mean_tool_calls": fmean(len(r.tools) for r in runs),
            "mean_tokens": fmean(r.input_tokens + r.output_tokens for r in runs),
            "mean_cost_usd": fmean(r.cost_usd for r in runs),
            "total_cost_usd": sum(r.cost_usd for r in runs),
            "mean_seconds": fmean(r.seconds for r in runs),
        }
        mlflow.log_params(
            {
                "model": config.llm.model,
                "temperature": config.llm.temperature,
                "reasoning_effort": config.llm.reasoning_effort.value,
                "prompt_sha256": prompt.sha256,
                "tasks_sha256": file_sha256(config.agent.tasks),
                # What the tasks ran against: the served model and the indexed news corpus.
                "served_model_version": served_model_version(config),
                "news_corpus_sha256": index_corpus_hash(config) or "empty index",
                "tasks": len(tasks),
                "allowed_tools": ",".join(config.agent.tools),
                "max_model_calls": config.agent.max_model_calls,
                "max_tool_calls": config.agent.max_tool_calls,
                "max_seconds": config.agent.max_seconds,
            }
        )
        mlflow.log_metrics(metrics)

        # Per-task results next to the run: https://mlflow.org/docs/latest/api_reference/python_api/mlflow.html#mlflow.log_table
        mlflow.log_table(data=pd.DataFrame(rows), artifact_file="tasks.json")
    return EvalResult(run_id=run.info.run_id, metrics=metrics)
