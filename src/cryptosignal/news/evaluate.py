"""Evaluate retrieval and the news strategy on the labeled news set; log one MLflow run."""

import statistics
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.entities import Document, SpanType
from mlflow.openai import autolog as autolog_openai
from openai import OpenAI

from cryptosignal.config import Config
from cryptosignal.core.custom_logger import get_custom_logger
from cryptosignal.core.models import Signal
from cryptosignal.news.index import Chunk, file_sha256, index_corpus_hash, search
from cryptosignal.news.llm import (
    Coin,
    Prompt,
    SignalReply,
    Usage,
    connect_llm,
    decide,
    format_news,
    judge,
    load_prompt,
)
from cryptosignal.news.sources import NewsItem
from cryptosignal.train.lineage import resolve_lineage
from cryptosignal.train.run import macro_f1

logger = get_custom_logger(__name__)

# Questions may find any item in the corpus.
END_OF_TIME = datetime.max.replace(tzinfo=UTC)

# Credit for the right direction on the wrong coin; the right coin earns 1.
WRONG_ASSET_CREDIT = 0.5


class EvalCase(NewsItem):
    """A news item with its label; the model sees only title, text, and publication time."""

    asset: Coin | None
    signal: Signal
    event_group: str | None

    # Paraphrased retrieval question whose relevant document is this item; never sent to the model.
    question: str | None = None


@dataclass(frozen=True)
class EvalResult:
    run_id: str
    metrics: dict[str, float]


def load_cases(path: Path) -> list[EvalCase]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [EvalCase.model_validate_json(line) for line in lines if line.strip()]


def trade_credit(case: EvalCase, signal: Signal, asset: Coin | None) -> float:
    """1 for the right trade, partial credit for the right direction on another coin, else 0.

    For a NONE label there is no trade, so only the signal counts.
    """
    if signal is not case.signal:
        return 0.0
    if signal is Signal.NONE or asset == case.asset:
        return 1.0
    return WRONG_ASSET_CREDIT


def hit_rate(rankings: list[list[str]], relevant: list[list[str]]) -> float:
    """Share of cases with at least one relevant document among the retrieved ones."""
    hits = [
        bool(set(ranked) & set(wanted)) for ranked, wanted in zip(rankings, relevant, strict=True)
    ]
    return float(np.mean(hits))


def mean_reciprocal_rank(rankings: list[list[str]], relevant: list[list[str]]) -> float:
    """Mean of 1 / rank of the first relevant document; 0 when none was retrieved."""
    ranks = [
        next((1 / rank for rank, doc in enumerate(ranked, 1) if doc in wanted), 0.0)
        for ranked, wanted in zip(rankings, relevant, strict=True)
    ]
    return float(np.mean(ranks))


def latency_quantiles(seconds: list[float]) -> tuple[float, float]:
    """p50 and p95 latency: https://docs.python.org/3/library/statistics.html#statistics.quantiles"""
    cuts = statistics.quantiles(seconds, n=20, method="inclusive")
    return statistics.median(seconds), cuts[18]


@dataclass(frozen=True)
class CaseResult:
    question_ranking: list[str] | None
    reply: SignalReply
    credit: float
    judge_score: int
    decision: Usage
    judgement: Usage


def traced_search(
    config: Config, name: str, query: str, as_of: datetime, top_k: int
) -> list[Chunk]:
    """Search the index inside a retriever span."""

    # Retriever outputs as documents: https://mlflow.org/docs/latest/genai/concepts/span/
    with mlflow.start_span(name=name, span_type=SpanType.RETRIEVER) as span:
        span.set_inputs({"query": query, "top_k": top_k})
        chunks = search(config, query, as_of, top_k)
        span.set_outputs([Document(page_content=c.text, id=c.doc_id).to_dict() for c in chunks])
    return chunks


def answer_case(
    config: Config,
    client: OpenAI,
    prompts: tuple[Prompt, Prompt],
    case: EvalCase,
    top_k: int,
) -> CaseResult:
    """Answer one case in its own trace, then attach its label and scores to the trace."""
    signal_prompt, judge_prompt = prompts
    published_at = f"{case.published_at:%Y-%m-%d %H:%M}"

    # Manual spans: https://mlflow.org/docs/latest/genai/tracing/app-instrumentation/manual-tracing/
    with mlflow.start_span(name=case.id, span_type=SpanType.CHAIN) as root:
        root.set_inputs({"published_at": published_at, "title": case.title, "text": case.text})
        query = f"{case.title}. {case.text}"
        chunks = traced_search(config, "search", query, case.published_at, top_k)
        context = format_news(chunks)
        values = {
            "published_at": published_at,
            "title": case.title,
            "text": case.text,
            "news": context,
        }
        reply, decision = decide(config, client, signal_prompt, values)
        given = f"- [{case.id}, {published_at}] {case.title}. {case.text}\n{context}"
        with mlflow.start_span(name="judge", span_type=SpanType.EVALUATOR):
            score, judgement = judge(config, client, judge_prompt, given, reply.reason)
        root.set_outputs(reply.model_dump(mode="json"))

        # Questions search the whole corpus; only their ranking is scored.
        question_ranking = None
        if case.question and top_k:
            found = traced_search(config, "question_search", case.question, END_OF_TIME, top_k)
            question_ranking = [c.doc_id for c in found]
    credit = trade_credit(case, reply.signal, reply.asset)

    # Feedback on a trace: https://mlflow.org/docs/latest/genai/assessments/feedback/
    # Traces are exported in the background, so store this one before attaching scores.
    mlflow.flush_trace_async_logging()
    expected = {"asset": case.asset, "signal": case.signal.value}
    mlflow.log_expectation(trace_id=root.trace_id, name="expected", value=expected)
    mlflow.log_feedback(trace_id=root.trace_id, name="trade_credit", value=credit)
    mlflow.log_feedback(trace_id=root.trace_id, name="judge", value=score)
    logger.info(
        f"{case.id}: {reply.asset} {reply.signal} (expected {case.asset} {case.signal}), "
        f"credit {credit}, judge {score}"
    )
    return CaseResult(
        question_ranking=question_ranking,
        reply=reply,
        credit=credit,
        judge_score=score,
        decision=decision,
        judgement=judgement,
    )


def evaluate(config: Config, top_k: int) -> EvalResult:
    """Answer every case with `top_k` retrieved chunks (0 means LLM-only) and log the run."""
    if top_k and index_corpus_hash(config) != file_sha256(config.news.eval_set):
        raise ValueError("The index was built from another corpus; run `make news-index` first")
    cases = load_cases(config.news.eval_set)
    prompts = load_prompt(config.llm.signal_prompt), load_prompt(config.llm.judge_prompt)
    client = connect_llm(config)

    # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.html#mlflow.set_tracking_uri
    mlflow.set_tracking_uri(config.train.tracking_uri)
    mlflow.set_experiment(config.llm.experiment)

    # Each Groq call becomes an LLM span with tokens: https://mlflow.org/docs/latest/genai/tracing/integrations/listing/openai/
    autolog_openai()

    # Traces made inside the run carry its ID; no docs page states it, checked with search_traces.
    with mlflow.start_run() as run:
        results = [answer_case(config, client, prompts, case, top_k) for case in cases]
        decisions = [r.decision for r in results]
        judgements = [r.judgement for r in results]
        calls = decisions + judgements
        input_tokens = sum(u.input_tokens for u in calls)
        output_tokens = sum(u.output_tokens for u in calls)
        p50, p95 = latency_quantiles([u.latency_seconds for u in decisions])
        metrics = {
            "macro_f1": macro_f1(
                pd.Series([case.signal.value for case in cases]),
                np.array([r.reply.signal.value for r in results]),
            ),
            "trade_score": float(np.mean([r.credit for r in results])),
            "judge_score": float(np.mean([r.judge_score for r in results])),
            "input_tokens": float(input_tokens),
            "output_tokens": float(output_tokens),
            "cost_usd": (
                input_tokens * config.llm.input_price_per_million
                + output_tokens * config.llm.output_price_per_million
            )
            / 1_000_000,
            "latency_p50_s": p50,
            "latency_p95_s": p95,
            "calls": float(len(calls)),
        }

        # Each question has one relevant document: the item it was written for.
        asked = [(r.question_ranking, [c.id]) for r, c in zip(results, cases, strict=True)]
        retrieval = [(ranking, wanted) for ranking, wanted in asked if ranking is not None]
        if retrieval:
            rankings = [ranking for ranking, _ in retrieval]
            relevant = [wanted for _, wanted in retrieval]
            metrics["hit_rate_at_k"] = hit_rate(rankings, relevant)
            metrics["mrr"] = mean_reciprocal_rank(rankings, relevant)

        lineage = resolve_lineage(config, "HEAD")

        mlflow.log_params(
            {
                "model": config.llm.model,
                "temperature": config.llm.temperature,
                "max_completion_tokens": config.llm.max_completion_tokens,
                "reasoning_effort": config.llm.reasoning_effort.value,
                "top_k": top_k,
                "chunk_size": config.news.chunk_size,
                "chunk_overlap": config.news.chunk_overlap,
                "embedding_model": config.news.embedding_model,
                "eval_cases": len(cases),
            }
        )
        mlflow.set_tags(
            {
                "signal_prompt_sha256": prompts[0].sha256,
                "judge_prompt_sha256": prompts[1].sha256,
                "eval_set_sha256": file_sha256(config.news.eval_set),
                "git_commit": lineage.commit,
                "git_dirty": str(lineage.dirty),
            }
        )
        mlflow.log_metrics(metrics)
    logger.success(
        f"Run {run.info.run_id} with top_k={top_k}: macro-F1 {metrics['macro_f1']:.3f}, "
        f"judge {metrics['judge_score']:.3f}, cost ${metrics['cost_usd']:.4f}"
    )
    return EvalResult(run_id=run.info.run_id, metrics=metrics)
