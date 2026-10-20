"""Application orchestration, independent of the command-line interface."""

from cryptosignal.bootstrap import bootstrap
from cryptosignal.loggers import CustomLogger, EvalLogger, get_logger


def run() -> int:
    """Run the application."""
    config = bootstrap()

    logger = get_logger(CustomLogger, name=__name__, config=config.logging)
    eval_logger = get_logger(EvalLogger, name=__name__, config=config.logging)

    eval_logger.metric("example_metric", 0.5234)
    logger.success("This is a success message.")

    return 0
