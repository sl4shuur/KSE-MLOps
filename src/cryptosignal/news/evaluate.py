"""Evaluate retrieval and the news strategy on the labeled news set; log one MLflow run."""

import statistics
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from cryptosignal.config import Config
from cryptosignal.core.custom_logger import get_custom_logger
from cryptosignal.core.models import Signal
from cryptosignal.news.index import file_sha256, index_corpus_hash, search
from cryptosignal.news.llm import (
    Coin,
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

# Credit for the right direction on the wrong coin; the right coin earns 1.
WRONG_ASSET_CREDIT = 0.5


class EvalCase(NewsItem):
    """A news item with its label; the model sees only title, text, and publication time."""

    asset: Coin | None
    signal: Signal
    event_group: str | None


@dataclass(frozen=True)
class EvalResult:
    run_id: str
    metrics: dict[str, float]


def load_cases(path: Path) -> list[EvalCase]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [EvalCase.model_validate_json(line) for line in lines if line.strip()]


def earlier_in_group(case: EvalCase, cases: list[EvalCase]) -> list[str]:
    """IDs of earlier items about the same event: the documents retrieval should find."""
    if case.event_group is None:
        return []
    return [
        other.id
        for other in cases
        if other.event_group == case.event_group and other.published_at < case.published_at
    ]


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


def evaluate(config: Config, top_k: int) -> EvalResult:
    """Answer every case with `top_k` retrieved chunks (0 means LLM-only) and log the run."""
    if top_k and index_corpus_hash(config) != file_sha256(config.news.eval_set):
        raise ValueError("The index was built from another corpus; run `make news-index` first")
    cases = load_cases(config.news.eval_set)
    signal_prompt = load_prompt(config.llm.signal_prompt)
    judge_prompt = load_prompt(config.llm.judge_prompt)
    client = connect_llm(config)

    rankings, predictions, credits, scores = [], [], [], []
    decisions: list[Usage] = []
    judgements: list[Usage] = []
    for case in cases:
        published_at = f"{case.published_at:%Y-%m-%d %H:%M}"
        chunks = search(config, f"{case.title}. {case.text}", case.published_at, top_k)
        context = format_news(chunks)
        values = {
            "published_at": published_at,
            "title": case.title,
            "text": case.text,
            "news": context,
        }
        reply, usage = decide(config, client, signal_prompt, values)
        given = f"- [{case.id}, {published_at}] {case.title}. {case.text}\n{context}"
        score, judge_usage = judge(config, client, judge_prompt, given, reply.reason)
        rankings.append([chunk.doc_id for chunk in chunks])
        predictions.append(reply.signal.value)
        credits.append(trade_credit(case, reply.signal, reply.asset))
        scores.append(score)
        decisions.append(usage)
        judgements.append(judge_usage)
        logger.info(
            f"{case.id}: {reply.asset} {reply.signal} (expected {case.asset} {case.signal}), "
            f"credit {credits[-1]}, judge {score}"
        )

    calls = decisions + judgements
    input_tokens = sum(u.input_tokens for u in calls)
    output_tokens = sum(u.output_tokens for u in calls)
    p50, p95 = latency_quantiles([u.latency_seconds for u in decisions])
    metrics = {
        "macro_f1": macro_f1(
            pd.Series([case.signal.value for case in cases]), np.array(predictions)
        ),
        "trade_score": float(np.mean(credits)),
        "judge_score": float(np.mean(scores)),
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

    # Retrieval metrics use only items with an earlier item about the same event.
    relevant = [earlier_in_group(case, cases) for case in cases]
    retrieval = [(r, ids) for r, ids in zip(rankings, relevant, strict=True) if ids]
    if top_k and retrieval:
        ranked, wanted = map(list, zip(*retrieval, strict=True))
        metrics["hit_rate_at_k"] = hit_rate(ranked, wanted)
        metrics["mrr"] = mean_reciprocal_rank(ranked, wanted)

    lineage = resolve_lineage(config, "HEAD")

    # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.html#mlflow.set_tracking_uri
    mlflow.set_tracking_uri(config.train.tracking_uri)
    mlflow.set_experiment(config.llm.experiment)
    with mlflow.start_run() as run:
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
                "signal_prompt_sha256": signal_prompt.sha256,
                "judge_prompt_sha256": judge_prompt.sha256,
                "dataset_sha256": file_sha256(config.news.eval_set),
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
