"""LLM service: the Lab 3 news strategy behind the same readiness contract; the model stays on Groq.

Run with `uvicorn cryptosignal.serve.news_app:app`; settings: https://uvicorn.dev/settings/
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from fastapi import FastAPI, HTTPException
from openai import OpenAI, OpenAIError
from prometheus_client import Counter, Histogram, make_asgi_app
from psycopg import Error as DatabaseError
from pydantic import AwareDatetime, BaseModel

from cryptosignal.config import Config, get_config
from cryptosignal.core.models import Signal
from cryptosignal.news.index import index_corpus_hash, load_embedder, search
from cryptosignal.news.llm import Coin, Prompt, connect_llm, decide, format_news, load_prompt
from cryptosignal.serve.health import LoadSlot, add_health_routes, loading_lifespan

# Metric types: https://prometheus.github.io/client_python/instrumenting/
REQUESTS = Counter("news_decide_requests", "Decision requests by outcome", ["status"])
LATENCY = Histogram(
    "news_decide_latency_seconds",
    "Time to answer a decision request, retrieval and LLM call included",
    buckets=(0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)
TOKENS = Counter("news_llm_tokens", "Tokens billed by the LLM API", ["direction"])


@dataclass(frozen=True)
class NewsBackend:
    client: OpenAI
    prompt: Prompt


class NewsRequest(BaseModel):
    title: str
    text: str
    published_at: AwareDatetime


class Decision(BaseModel):
    asset: Coin | None
    signal: Signal
    reason: str
    sources: list[str]
    model: str
    prompt_sha256: str


def load_backend(config: Config) -> NewsBackend:
    """Check the key and the index and warm the embedder before reporting ready."""
    client = connect_llm(config)
    if index_corpus_hash(config) is None:
        raise ValueError("The news index is empty; run `make news-index`")
    load_embedder(config.news.embedding_model)
    return NewsBackend(client=client, prompt=load_prompt(config.llm.signal_prompt))


def create_app(config: Config, load: Callable[[], NewsBackend]) -> FastAPI:
    slot: LoadSlot[NewsBackend] = LoadSlot()
    app = FastAPI(
        title="News strategy",
        lifespan=loading_lifespan(slot, load, config.serve.load_retry_seconds),
    )

    # https://prometheus.github.io/client_python/exporting/http/fastapi-gunicorn/
    app.add_route("/metrics", make_asgi_app())
    add_health_routes(app, slot, lambda backend: backend.prompt.sha256)

    @app.post("/decide")
    def decide_news(request: NewsRequest) -> Decision:
        started = time.perf_counter()
        backend = slot.value
        if backend is None:
            REQUESTS.labels(status="unready").inc()
            raise HTTPException(503, f"Not ready: {slot.detail}")
        try:
            query = f"{request.title}. {request.text}"
            chunks = search(config, query, request.published_at, config.news.top_k)
            values = {
                "published_at": f"{request.published_at:%Y-%m-%d %H:%M}",
                "title": request.title,
                "text": request.text,
                "news": format_news(chunks),
            }
            reply, usage = decide(config, backend.client, backend.prompt, values)
        except (DatabaseError, OpenAIError) as error:
            REQUESTS.labels(status="error").inc()
            raise HTTPException(502, f"{type(error).__name__}: {error}") from error
        REQUESTS.labels(status="ok").inc()
        TOKENS.labels(direction="input").inc(usage.input_tokens)
        TOKENS.labels(direction="output").inc(usage.output_tokens)
        LATENCY.observe(time.perf_counter() - started)
        return Decision(
            asset=reply.asset,
            signal=reply.signal,
            reason=reply.reason,
            sources=[chunk.doc_id for chunk in chunks],
            model=config.llm.model,
            prompt_sha256=backend.prompt.sha256,
        )

    return app


def build_app() -> FastAPI:
    config = get_config()
    return create_app(config, load=partial(load_backend, config))


app = build_app()
