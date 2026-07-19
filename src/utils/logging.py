"""Structured logging utilities for LoraForge."""

from __future__ import annotations

import logging
import sys
from typing import Optional

_CONFIGURED = False

DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger.

    The root logger is configured exactly once with a stream handler using a
    consistent, machine-parseable format.  Child loggers inherit the handler
    but keep their own names for granular filtering.
    """
    global _CONFIGURED
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not _CONFIGURED:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(DEFAULT_FORMAT))
        logging.basicConfig(handlers=[handler], level=level, force=True)
        _CONFIGURED = True
    return logger


def configure_logging(level: int = logging.INFO, log_file: Optional[str] = None) -> None:
    """Reconfigure the root logger, optionally adding a file handler."""
    global _CONFIGURED
    # Remove any existing handlers to avoid file locking
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter(DEFAULT_FORMAT))
        handlers.append(fh)
    logging.basicConfig(
        handlers=handlers, level=level, format=DEFAULT_FORMAT, force=True
    )
    _CONFIGURED = True
