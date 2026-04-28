"""
utils.config — Centralised configuration loader with validation.

Reads values from a ``.env`` file (via python-dotenv) and exposes them as
typed attributes on a ``Settings`` singleton.  Raises immediately on startup
if any **required** key is missing so you never hit a surprise ``None`` deep
in a pipeline run.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_ENV_PATH)


# ---------------------------------------------------------------------------
# Required keys — every field in this dataclass MUST have a matching env var.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Settings:
    """Immutable bag of validated configuration values."""

    OPENROUTER_API_KEY: str
    APIFY_TOKEN: str
    POLYMARKET_API_URL: str
    KALSHI_API_KEY: str
    TELEGRAM_BOT_TOKEN: str
    TELEGRAM_CHAT_ID: str
    DATABASE_PATH: str

    @classmethod
    def from_env(cls) -> "Settings":
        """Build a ``Settings`` instance from environment variables.

        Raises ``EnvironmentError`` with a human-readable message listing
        **all** missing keys (not just the first one).
        """
        values: dict[str, str] = {}
        missing: list[str] = []

        for f in fields(cls):
            val = os.getenv(f.name)
            if val is None or val.strip() == "":
                missing.append(f.name)
            else:
                values[f.name] = val.strip()

        if missing:
            bullet_list = "\n  • ".join(missing)
            raise EnvironmentError(
                f"Missing required environment variable(s):\n"
                f"  • {bullet_list}\n\n"
                f"Copy .env.example → .env and fill in the values."
            )

        return cls(**values)


# ---------------------------------------------------------------------------
# Module-level singleton — import ``settings`` anywhere you need config.
# ---------------------------------------------------------------------------
def load_settings() -> Settings:
    """Load and validate settings.  Safe to call repeatedly."""
    return Settings.from_env()
