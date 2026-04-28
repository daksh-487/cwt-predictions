"""
tools.kalshi_client — Kalshi exchange API client.

Searches for BTCUSD / ETHUSD contracts, extracts ``yes_ask`` prices as
implied probabilities, and handles retry logic with exponential backoff.

Base URL: https://trading-api.kalshi.com/trade-api/v2
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional

import aiohttp

from utils.logger import get_logger

log = get_logger("KalshiClient")

_DEFAULT_BASE_URL = "https://trading-api.kalshi.com/trade-api/v2"

# Retry configuration
_MAX_RETRIES = 3
_BACKOFF_BASE = 1.0  # seconds — doubled each retry

# Asset → Kalshi ticker-prefix mapping
ASSET_TICKER_MAP: Dict[str, str] = {
    "BTC": "KXBTC",
    "ETH": "KXETH",
}


class KalshiClient:
    """Async client for the Kalshi trading API with retry logic."""

    def __init__(self, api_key: str, base_url: str = _DEFAULT_BASE_URL) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        log.info("KalshiClient initialised → {url}", url=self.base_url)

    # ------------------------------------------------------------------
    # Internal: HTTP with retries
    # ------------------------------------------------------------------
    async def _request(
        self,
        path: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Execute a GET request with retry + exponential backoff.

        Logs every attempt including response time.  Raises after
        ``_MAX_RETRIES`` consecutive failures.
        """
        url = f"{self.base_url}{path}"

        last_exc: Optional[BaseException] = None
        for attempt in range(1, _MAX_RETRIES + 1):
            backoff = _BACKOFF_BASE * (2 ** (attempt - 1))
            t0 = time.perf_counter()
            try:
                async with aiohttp.ClientSession(headers=self.headers) as session:
                    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                        elapsed_ms = (time.perf_counter() - t0) * 1000
                        log.info(
                            "GET {url} → {status} ({ms:.0f} ms) [attempt {a}/{m}]",
                            url=url,
                            status=resp.status,
                            ms=elapsed_ms,
                            a=attempt,
                            m=_MAX_RETRIES,
                        )
                        resp.raise_for_status()
                        return await resp.json()

            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000
                last_exc = exc
                log.warning(
                    "GET {url} FAILED ({ms:.0f} ms) [attempt {a}/{m}]: {err}",
                    url=url,
                    ms=elapsed_ms,
                    a=attempt,
                    m=_MAX_RETRIES,
                    err=str(exc),
                )
                if attempt < _MAX_RETRIES:
                    log.debug("Retrying in {b:.1f}s …", b=backoff)
                    await asyncio.sleep(backoff)

        raise ConnectionError(
            f"Kalshi API request failed after {_MAX_RETRIES} retries: {last_exc}"
        ) from last_exc

    # ------------------------------------------------------------------
    # Public: list markets for an asset
    # ------------------------------------------------------------------
    async def get_markets_for_asset(
        self,
        asset: str,
        *,
        status: str = "open",
        limit: int = 100,
        max_pages: int = 5,
    ) -> List[Dict[str, Any]]:
        """Fetch active Kalshi markets matching an asset ticker prefix.

        Handles cursor-based pagination up to *max_pages*.

        Parameters
        ----------
        asset:
            Short asset code (``"BTC"`` or ``"ETH"``).
        status:
            Market status filter (``"open"``, ``"closed"``, etc.).
        limit:
            Page size.
        max_pages:
            Safety cap on number of pages fetched.

        Returns
        -------
        list[dict]
            Raw market objects from the Kalshi ``/markets`` endpoint.
        """
        ticker_prefix = ASSET_TICKER_MAP.get(asset.upper(), f"KX{asset.upper()}")
        all_markets: List[Dict[str, Any]] = []
        cursor: Optional[str] = None

        for page in range(1, max_pages + 1):
            params: Dict[str, Any] = {
                "limit": limit,
                "status": status,
                "ticker": ticker_prefix,
            }
            if cursor:
                params["cursor"] = cursor

            log.debug(
                "get_markets_for_asset page {p} — ticker={t}, cursor={c}",
                p=page, t=ticker_prefix, c=cursor or "NONE",
            )

            data = await self._request("/markets", params=params)

            markets = data.get("markets", [])
            all_markets.extend(markets)

            # Cursor-based pagination
            cursor = data.get("cursor")
            if not cursor or len(markets) < limit:
                break

        log.info(
            "get_markets_for_asset({a}) → {n} markets across {p} page(s)",
            a=asset, n=len(all_markets), p=page,
        )
        return all_markets

    # ------------------------------------------------------------------
    # Public: extract implied probability
    # ------------------------------------------------------------------
    @staticmethod
    def extract_yes_probability(market: Dict[str, Any]) -> Optional[float]:
        """Extract ``yes_ask`` price from a Kalshi market and convert to
        an implied probability in [0, 1].

        Kalshi prices are in **cents** (0–100).  Returns ``None`` if no
        valid price is available.
        """
        # Try yes_ask first, then yes_bid, then last_price
        for field in ("yes_ask", "yes_bid", "last_price"):
            val = market.get(field)
            if val is not None:
                try:
                    cents = float(val)
                    prob = round(cents / 100.0, 6)
                    return max(0.0, min(1.0, prob))
                except (ValueError, TypeError) as exc:
                    log.debug("Failed to parse Kalshi field '{f}': {err}", f=field, err=str(exc))
                    continue
        return None

    @staticmethod
    def extract_ticker(market: Dict[str, Any]) -> str:
        """Return the market ticker string."""
        return market.get("ticker", "UNKNOWN")

    @staticmethod
    def implied_probability(yes_price_cents: float) -> float:
        """Convert a YES contract price (cents 0-100) to probability."""
        return round(max(0.0, min(1.0, yes_price_cents / 100.0)), 6)
