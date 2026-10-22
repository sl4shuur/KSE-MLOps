"""Loguru setup: one colored line per record with a clickable `path:line` location."""

# Loguru types exist only in its stubs: https://loguru.readthedocs.io/en/stable/api/type_hints.html
from __future__ import annotations

import inspect
import logging
import sys
from pathlib import Path

import loguru
from loguru import logger

from cryptosignal.config import PROJECT_ROOT, LoggingConfig


def _location(record: loguru.Record) -> str:
    path = Path(record["file"].path)
    return str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path)


def setup_logging(config: LoggingConfig) -> None:
    # Format callable and time tokens: https://loguru.readthedocs.io/en/stable/api/logger.html#loguru._logger.Logger.add
    def line_format(record: loguru.Record) -> str:
        return (
            f"<green>{{time:{config.date_format}}}</green>  <level>{{level: <8}}</level>  "
            f"<cyan>{_location(record)}:{{line}}</cyan>  <level>{{message}}</level>\n{{exception}}"
        )

    # Drop the default stderr handler: https://loguru.readthedocs.io/en/stable/api/logger.html#loguru._logger.Logger.remove
    logger.remove()
    logger.add(sys.stderr, level=config.level, format=line_format)
    logger.add(config.directory / "app.log", level=config.level, format=line_format)

    # Route standard logging (for example pybit): https://loguru.readthedocs.io/en/stable/overview.html#entirely-compatible-with-standard-logging
    logging.basicConfig(handlers=[_InterceptHandler()], level=0, force=True)


class _InterceptHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        frame, depth = inspect.currentframe(), 0
        while frame and (depth == 0 or frame.f_code.co_filename == logging.__file__):
            frame = frame.f_back
            depth += 1
        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())
