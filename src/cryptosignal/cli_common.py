"""Shared setup for command-line entry points: Rich-Click settings, date parsing, and logging.

Importing this module configures logging once, so every CLI that imports it gets the same output.
Library code only uses standard `logging`; hosts such as Airflow keep their own log setup.
"""

# Loguru types exist only in its stubs: https://loguru.readthedocs.io/en/stable/api/type_hints.html
from __future__ import annotations

import inspect
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import loguru
import rich_click as click
from loguru import logger

from cryptosignal.config import PROJECT_ROOT, LoggingConfig, get_config
from cryptosignal.core import custom_logger

# Configure Rich-Click
click.rich_click.TEXT_MARKUP = "rich"
click.rich_click.SHOW_ARGUMENTS = True
click.rich_click.GROUP_ARGUMENTS_OPTIONS = True
click.rich_click.STYLE_ERRORS_SUGGESTION = "magenta italic"
click.rich_click.ERRORS_SUGGESTION = (
    "\nTry running the [bold cyan]'--help'[/] flag for more information."
)
click.rich_click.ERRORS_EPILOGUE = "To find out more, visit our documentation."

CONTEXT_SETTINGS = {
    "help_option_names": ["-h", "--help"],
    "rich_help_config": {
        "text_markup": "rich",
        "show_arguments": True,
        "group_arguments_options": True,
        "style_option": "bold cyan",
        "style_command": "bold cyan",
        "style_usage": "bold yellow",
        "style_errors_panel_border": "red",
    },
}


def parse_datetime(value: str) -> datetime:
    """Parse an ISO or dotted date/time and return a timezone-aware UTC value."""
    raw = value.strip()
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        for fmt in ("%d.%m.%Y", "%d.%m.%Y %H:%M", "%d.%m.%Y %H:%M:%S"):
            try:
                return datetime.strptime(raw, fmt).replace(tzinfo=UTC)
            except ValueError:
                continue
        raise ValueError(f"Unrecognised date/time value: {value!r}") from None
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def _location(record: loguru.Record) -> str:
    path = Path(record["file"].path)
    return str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path)


def _setup_logging(config: LoggingConfig) -> None:
    """Print standard logging records as colored Loguru lines with a clickable `path:line`."""

    # Format callable and time tokens: https://loguru.readthedocs.io/en/stable/api/logger.html#loguru._logger.Logger.add
    def line_format(record: loguru.Record) -> str:
        # Passed as a field, not pasted into the template, so `<...>` in a path is not a color tag.
        record["extra"]["location"] = _location(record)
        return (
            f"<green>{{time:{config.date_format}}}</green>  <level>{{level: <8}}</level>  "
            "<cyan>{extra[location]}:{line}</cyan>  <level>{message}</level>\n{exception}"
        )

    # Drop the default stderr handler: https://loguru.readthedocs.io/en/stable/api/logger.html#loguru._logger.Logger.remove
    logger.remove()
    logger.add(sys.stderr, level=config.level, format=line_format)
    logger.add(config.directory / "app.log", level=config.level, format=line_format)

    # Route standard logging into Loguru: https://loguru.readthedocs.io/en/stable/overview.html#entirely-compatible-with-standard-logging
    logging.basicConfig(handlers=[_InterceptHandler()], level=0, force=True)


class _InterceptHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        # Skip logging internals and the SUCCESS helper so the line points at the caller.
        helpers = (logging.__file__, custom_logger.__file__)
        frame, depth = inspect.currentframe(), 0
        while frame and (depth == 0 or frame.f_code.co_filename in helpers):
            frame = frame.f_back
            depth += 1
        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


_setup_logging(get_config().logging)
