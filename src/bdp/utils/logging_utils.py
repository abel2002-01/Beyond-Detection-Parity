"""
Structured logging configuration via loguru.

Provides:
  - Colour-coded console output (INFO level by default)
  - Rotating, gzip-compressed file log in the run's output directory (DEBUG)

Usage:
    from bdp.utils.logging_utils import setup_logging
    setup_logging(log_dir=out_dir / "logs")
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from loguru import logger


def setup_logging(
    log_dir: Optional[Path] = None,
    level: str = "INFO",
    rotation: str = "50 MB",
) -> None:
    """
    Configure loguru sinks.

    Args:
        log_dir:  directory for the rotating log file; None = console only
        level:    minimum level for the console sink
        rotation: loguru rotation trigger (size or time string)
    """
    logger.remove()  # clear defaults

    logger.add(
        sys.stderr,
        level=level,
        format=(
            "<green>{time:HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{line}</cyan> — "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    if log_dir is not None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        logger.add(
            str(Path(log_dir) / "run_{time}.log"),
            level="DEBUG",
            format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{line} — {message}",
            rotation=rotation,
            compression="gz",
            encoding="utf-8",
        )
