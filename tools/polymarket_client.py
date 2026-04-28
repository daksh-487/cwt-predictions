"""
tools.polymarket_client — Polymarket Gamma API client.

Searches for active prediction markets by keyword, extracts YES token
prices (== implied probability of UP move), and handles pagination +
retry logic with exponential backoff.

Base URL: https://gamma-api.polymarket.com
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional

import aiohttp

from utils.logger import get_logger

log = get_logger("PolymarketClient")

_DEFAULT_BASE_URL = "https://gamma-api.polymarket.com"

# Retry configuration
_MAX_RETRIES = 3
_BACKOFF_BASE = 1.0  # seconds — doubled each retry


class PolymarketClient:
    """Async client for the Polymarket Gamma REST API with retry logic."""

    def __init__(self, base_url: str = _DEFAULT_BASE_URL) -> None:
        self.base_url = base_url.rstrip("/")
        log.info("PolymarketClient → {url}", url=self.base_url)

    # ------------------------------------------------------------------
    # Internal: HTTP with retries
    # ------------------------------------------------------------------
    async def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Execute an HTTP request with retry + exponential backoff.

        Logs every attempt including response time.  Raises after
        ``_MAX_RETRIES`` consecutive failures.
        """
        url = f"{self.base_url}{path}"

        last_exc: Optional[BaseException] = None
        for attempt in range(1, _MAX_RETRIES + 1):
            backoff = _BACKOFF_BASE * (2 ** (attempt - 1))
            t0 = time.perf_counter()
            try:
                async with aiohttp.ClientSession() as session:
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

        # All retries exhausted
        raise ConnectionError(
            f"Polymarket API request failed after {_MAX_RETRIES} retries: {last_exc}"
        ) from last_exc

    # ------------------------------------------------------------------
    # Public: search markets
    # ------------------------------------------------------------------
    async def search_markets(
        self,
        query: str,
        *,
        active: bool = True,
        closed: bool = False,
        limit: int = 100,
        max_pages: int = 5,
    ) -> List[Dict[str, Any]]:
        """Search for markets matching *query* with automatic pagination.

        Parameters
        ----------
        query:
            Free-text search term (e.g. ``"Bitcoin"``).
        active:
            Only return currently active markets.
        closed:
            Include closed markets.
        limit:
            Page size per request (max 100 on Gamma API).
        max_pages:
            Safety cap on number of pages fetched.

        Returns
        -------
        list[dict]
            Raw market objects from the Gamma API.
        """
        all_markets: List[Dict[str, Any]] = []
        offset = 0

        for page in range(1, max_pages + 1):
            params: Dict[str, Any] = {
                "limit": limit,
                "offset": offset,
                "active": str(active).lower(),
                "closed": str(closed).lower(),
            }
            # The Gamma API accepts a tag or text_query parameter
            if query:
                params["tag"] = query

            log.debug(
                "search_markets page {p} — query={q}, offset={o}",
                p=page, q=query, o=offset,
            )

            data = await self._request("GET", "/markets", params=params)

            # The Gamma API returns a list directly
            if isinstance(data, list):
                markets = data
            elif isinstance(data, dict):
                markets = data.get("data", data.get("markets", []))
            else:
                markets = []

            if not markets:
                log.debug("No more results on page {p} — stopping pagination", p=page)
                break

            all_markets.extend(markets)
            offset += limit

            # If we got fewer results than the limit, we've hit the last page
            if len(markets) < limit:
                break

        log.info(
            "search_markets({q}) → {n} markets across {p} page(s)",
            q=query, n=len(all_markets), p=page,
        )
        return all_markets

    # ------------------------------------------------------------------
    # Public: extract implied probability
    # ------------------------------------------------------------------
    @staticmethod
    def extract_yes_probability(market: Dict[str, Any]) -> Optional[float]:
        """Extract the YES token price from a Gamma API market object.

        The YES price is treated as the implied probability of an UP move.
        Returns ``None`` if the price cannot be determined.
        """
        # Gamma API surfaces probability in several possible fields
        # depending on the market type.  We try them in priority order.

        # 1. Direct outcomePrices field  (e.g. "[0.54, 0.46]")
        outcome_prices = market.get("outcomePrices")
        if outcome_prices:
            try:
                if isinstance(outcome_prices, str):
                    import json
                    prices = json.loads(outcome_prices)
                else:
                    prices = outcome_prices
                if prices and len(prices) >= 1:
                    return round(float(prices[0]), 6)
            except (ValueError, TypeError, IndexError) as exc:
                log.debug("Failed to parse outcomePrices: {err}", err=str(exc))

        # 2. bestAsk / lastTradePrice on the first token
        tokens = market.get("tokens", [])
        if tokens:
            yes_token = tokens[0]  # first token is YES by convention
            for field in ("price", "lastTradePrice", "bestAsk"):
                val = yes_token.get(field)
                if val is not None:
                    try:
                        return round(float(val), 6)
                    except (ValueError, TypeError) as exc:
                        log.debug("Failed to parse token field '{f}': {err}", f=field, err=str(exc))
                        continue

        # 3. Top-level price field
        price = market.get("price")
        if price is not None:
            try:
                return round(float(price), 6)
            except (ValueError, TypeError) as exc:
                log.debug("Failed to parse top-level price: {err}", err=str(exc))

        return None

    @staticmethod
    def implied_probability(best_ask: float) -> float:
        """Clamp a raw price into the [0, 1] probability range."""
        return round(max(0.0, min(1.0, best_ask)), 6)
