import logging
from typing import Any, cast

# Between INFO (20) and WARNING (30): https://docs.python.org/3/library/logging.html#logging-levels
# Loguru uses 25 too: https://loguru.readthedocs.io/en/stable/api/logger.html#loguru._logger.Logger.success
SUCCESS = 25


class CustomLogger(logging.Logger):
    def success(self, message: str, *args: object, **kwargs: Any) -> None:
        # Point the record at the caller: https://docs.python.org/3/library/logging.html#logging.Logger.debug
        kwargs.setdefault("stacklevel", 2)
        self.log(SUCCESS, message, *args, **kwargs)


# https://docs.python.org/3/library/logging.html#logging.addLevelName
logging.addLevelName(SUCCESS, "SUCCESS")

# https://docs.python.org/3/library/logging.html#logging.setLoggerClass
logging.setLoggerClass(CustomLogger)


def get_custom_logger(name: str) -> CustomLogger:
    logger = logging.getLogger(name)
    if not isinstance(logger, CustomLogger):
        raise TypeError(f"Logger {name!r} existed before cryptosignal.core.custom_logger was imported")
    return logger
