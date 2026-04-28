"""
utils.logger — Structured logging powered by Loguru.

Every log line includes: timestamp · agent name · asset · log level.
Logs are emitted to **stdout** and a **rotating file** at logs/cwt_{date}.log.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from loguru import logger

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
_LOG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Format string
# ---------------------------------------------------------------------------
_FMT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{extra[agent]}</cyan> | "
    "<yellow>{extra[asset]}</yellow> | "
    "{message}"
)

# ---------------------------------------------------------------------------
# Configure sinks (remove default first)
# ---------------------------------------------------------------------------
logger.remove()

# Console sink
logger.add(
    sys.stdout,
    format=_FMT,
    level="DEBUG",
    colorize=True,
)

# Rotating file sink — one file per day, kept for 30 days
logger.add(
    str(_LOG_DIR / "cwt_{time:YYYY-MM-DD}.log"),
    format=_FMT,
    level="DEBUG",
    rotation="00:00",      # new file at midnight
    retention="30 days",
    compression="zip",
    enqueue=True,          # thread-safe
)


def get_logger(agent_name: str, asset: str = "GLOBAL") -> Any:
    """Return a context-bound logger for a specific agent and asset.

    Usage::

        log = get_logger("MarketScanner", "BTC-USD")
        log.info("Scanning order book …")
    """
    return logger.bind(agent=agent_name, asset=asset)
