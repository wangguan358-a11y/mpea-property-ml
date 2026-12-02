"""Shared command-line setup: common arguments, logging and timing."""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .paths import log_dir

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
_HANDLER_FLAG = "_mpeaml_cli"


def base_parser(step: str, description: str) -> argparse.ArgumentParser:
    """Parser with the arguments every step accepts: --config, --tasks, --log-level."""
    parser = argparse.ArgumentParser(prog=f"python -m mpeaml.{step}", description=description)
    parser.add_argument("--config", default=None, help="config file (default: configs/default.yaml)")
    parser.add_argument(
        "--tasks", nargs="+", default=None, metavar="TASK",
        help="run only these task ids (space or comma separated)",
    )
    parser.add_argument("--log-level", default="INFO", choices=LOG_LEVELS)
    return parser


def close_logging() -> None:
    """Remove the handlers added by setup_logging (and close the log file)."""
    logger = logging.getLogger("mpeaml")
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_FLAG, False):
            logger.removeHandler(handler)
            handler.close()


def setup_logging(step: str, level: str = "INFO") -> Path:
    """Log to stderr and to runs/logs/<step>_<YYYYmmdd-HHMMSS>.log; returns the log file."""
    close_logging()
    logger = logging.getLogger("mpeaml")
    path = log_dir() / f"{step}_{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(LOG_FORMAT)
    for handler in (logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(formatter)
        setattr(handler, _HANDLER_FLAG, True)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.debug("log file: runs/logs/%s", path.name)
    return path


@contextmanager
def timed(logger: logging.Logger, label: str) -> Iterator[None]:
    """Log the start and the elapsed time of a block at INFO."""
    start = time.perf_counter()
    logger.info("%s ...", label)
    yield
    logger.info("%s done in %.1f s", label, time.perf_counter() - start)


def format_seconds(seconds: float) -> str:
    """Compact duration: 42 s, 3.5 min, 1.2 h."""
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


class FitProgress:
    """Counts model fits against a planned total; `log` adds elapsed time and a rough ETA.

    The ETA assumes every remaining fit costs the average so far (fits differ a lot in cost,
    e.g. GP versus Ridge), so it is only a guide.
    """

    def __init__(self, logger: logging.Logger, label: str, planned: int):
        self.logger, self.label, self.planned = logger, label, max(int(planned), 1)
        self.done = 0
        self.start = time.perf_counter()

    def add(self, n: int = 1) -> None:
        self.done += int(n)

    def elapsed(self) -> float:
        return time.perf_counter() - self.start

    def log(self, message: str, *args, level: int = logging.INFO) -> None:
        elapsed = self.elapsed()
        share = min(self.done / self.planned, 1.0)
        eta = elapsed * (self.planned - self.done) / self.done if 0 < self.done < self.planned else 0.0
        self.logger.log(
            level, "[%s] " + message + " | fits %d/~%d (%.0f%%), elapsed %s, ETA ~%s",
            self.label, *args, self.done, self.planned, 100 * share, format_seconds(elapsed), format_seconds(eta),
        )
