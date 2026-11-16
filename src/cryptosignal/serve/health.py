"""Shared readiness contract: dependencies load in the background; unready until then."""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from fastapi import FastAPI, Response
from pydantic import BaseModel

from cryptosignal.core.custom_logger import get_custom_logger

logger = get_custom_logger(__name__)


class LoadSlot[T]:
    """What the service needs to answer, once loaded, and why it is not loaded yet."""

    def __init__(self) -> None:
        self.value: T | None = None
        self.detail = "loading"


class Readiness(BaseModel):
    ready: bool
    version: str | None
    detail: str


def loading_lifespan[T](
    slot: LoadSlot[T], load: Callable[[], T], retry_seconds: float
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    """Retry `load` in the background until it succeeds; requests are served meanwhile."""

    async def keep_loading() -> None:
        while True:
            try:
                slot.value = await asyncio.to_thread(load)
            # Any failure (store down, missing model or index) keeps the service unready.
            except Exception as error:
                slot.detail = f"{type(error).__name__}: {error}"
                logger.warning(f"Not ready, retrying in {retry_seconds} s: {slot.detail}")
                await asyncio.sleep(retry_seconds)
            else:
                slot.detail = "loaded"
                logger.success("Ready")
                return

    # Lifespan: https://fastapi.tiangolo.com/advanced/lifespan/
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(keep_loading())
        yield
        task.cancel()

    return lifespan


def add_health_routes[T](app: FastAPI, slot: LoadSlot[T], version: Callable[[T], str]) -> None:
    """`/health/live` for the liveness probe, `/health/ready` (503 until loaded) for readiness."""

    @app.get("/health/live")
    def live() -> Readiness:
        return Readiness(ready=slot.value is not None, version=None, detail="alive")

    # Status code from a handler: https://fastapi.tiangolo.com/advanced/response-change-status-code/
    @app.get("/health/ready")
    def ready(response: Response) -> Readiness:
        value = slot.value
        if value is None:
            response.status_code = 503
        return Readiness(
            ready=value is not None,
            version=None if value is None else version(value),
            detail=slot.detail,
        )
