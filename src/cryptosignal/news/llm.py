"""Versioned prompt files and the LLM calls of the news strategy and its judge."""

import time
from enum import StrEnum
from pathlib import Path
from string import Template

from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from cryptosignal.config import Config
from cryptosignal.core.custom_logger import get_custom_logger
from cryptosignal.core.models import Signal
from cryptosignal.news.index import Chunk, file_sha256

logger = get_custom_logger(__name__)


class Prompt(BaseModel):
    path: Path
    template: str
    sha256: str


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int
    latency_seconds: float


class Coin(StrEnum):
    BTC = "BTC"
    ETH = "ETH"
    SOL = "SOL"


class SignalReply(BaseModel):
    asset: Coin | None = None
    signal: Signal
    reason: str


class JudgeReply(BaseModel):
    score: int = Field(ge=0, le=1)


def load_prompt(path: Path) -> Prompt:
    # https://docs.python.org/3/library/hashlib.html#hashlib.sha256
    return Prompt(path=path, template=path.read_text(encoding="utf-8"), sha256=file_sha256(path))


def connect_llm(config: Config) -> OpenAI:
    # Groq's OpenAI-compatible endpoint: https://console.groq.com/docs/openai#configuring-openai-to-use-groq-api
    # Rate-limit (429) replies are retried: https://github.com/openai/openai-python#retries
    api_key = config.llm.api_key.get_secret_value()
    if not api_key:
        raise ValueError("Set GROQ_API_KEY in .env and run through make, or export it")
    return OpenAI(base_url=config.llm.base_url, api_key=api_key, max_retries=5)


def format_news(chunks: list[Chunk]) -> str:
    if not chunks:
        return "(none)"
    return "\n".join(f"- [{c.doc_id}, {c.published_at:%Y-%m-%d %H:%M}] {c.text}" for c in chunks)


def complete_json(config: Config, client: OpenAI, content: str) -> tuple[str, Usage]:
    """Send one user message in JSON mode; return the reply text and its usage."""
    started = time.perf_counter()

    # Request fields: https://console.groq.com/docs/api-reference#chat-create-request-body
    response = client.chat.completions.create(
        model=config.llm.model,
        messages=[{"role": "user", "content": content}],
        temperature=config.llm.temperature,
        max_completion_tokens=config.llm.max_completion_tokens,
        reasoning_effort=config.llm.reasoning_effort.value,
        response_format={"type": "json_object"},
    )
    latency = time.perf_counter() - started
    usage = response.usage
    return response.choices[0].message.content or "", Usage(
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
        latency_seconds=latency,
    )


def decide(
    config: Config, client: OpenAI, prompt: Prompt, values: dict[str, str]
) -> tuple[SignalReply, Usage]:
    """Ask for a direction; an unreadable reply counts as NONE."""

    # https://docs.python.org/3/library/string.html#template-strings
    text, usage = complete_json(config, client, Template(prompt.template).substitute(values))
    try:
        return SignalReply.model_validate_json(text), usage
    except ValidationError:
        logger.warning(f"Unreadable signal reply, counted as NONE: {text[:200]}")
        return SignalReply(signal=Signal.NONE, reason=""), usage


def judge(
    config: Config, client: OpenAI, prompt: Prompt, news: str, reason: str
) -> tuple[int, Usage]:
    """Score 1 if the reason is supported by the news it was given, else 0."""
    content = Template(prompt.template).substitute(news=news, reason=reason)
    text, usage = complete_json(config, client, content)
    try:
        return JudgeReply.model_validate_json(text).score, usage
    except ValidationError:
        logger.warning(f"Unreadable judge reply, scored 0: {text[:200]}")
        return 0, usage
