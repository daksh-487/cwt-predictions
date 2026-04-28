"""
tools.apify_client — Wrapper around the Apify SDK for web-scraping tasks.

Provides a general-purpose ``run_actor`` method and a specialised
``fetch_binance_candles`` method that attempts to use the Apify actor
``dtrungtin/binance-candles-scraper``.  If the actor is unavailable or
fails, falls back to the free Binance public REST API
(``/api/v3/klines``).

All operations are fully logged with timing information.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional

import aiohttp

from utils.logger import get_logger

log = get_logger("ApifyClientWrapper")

# ── Binance public REST endpoint (free, no auth) ─────────────────────
_BINANCE_BASE = "https://api.binance.com"
_KLINES_PATH = "/api/v3/klines"

# ── Asset → Binance trading-pair symbol ───────────────────────────────
ASSET_SYMBOL_MAP: Dict[str, str] = {
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
}

# ── Apify actor IDs to try, in priority order ────────────────────────
_ACTOR_IDS = [
    "dtrungtin/binance-candles-scraper",
    "apify/binance-prices",
]


class ApifyClientWrapper:
    """Convenience wrapper over the official ``apify-client`` SDK.

    Falls back to the free Binance REST API when no Apify actor is
    available or when a run fails.
    """

    def __init__(self, token: str) -> None:
        self.token = token
        self._sdk_client: Any = None  # lazy-loaded
        log.info("ApifyClientWrapper initialised")

    # ------------------------------------------------------------------
    # Lazy SDK import (avoids hard crash if apify-client isn't installed)
    # ------------------------------------------------------------------
    def _get_sdk(self) -> Any:
        if self._sdk_client is None:
            try:
                from apify_client import ApifyClient as _ApifyClient
                self._sdk_client = _ApifyClient(self.token)
                log.debug("apify-client SDK loaded ✓")
            except ImportError:
                log.warning("apify-client package not installed — Apify actors unavailable")
        return self._sdk_client

    # ------------------------------------------------------------------
    # General-purpose actor runner
    # ------------------------------------------------------------------
    def run_actor(
        self,
        actor_id: str,
        run_input: Dict[str, Any],
        timeout_secs: int = 300,
    ) -> List[Dict[str, Any]]:
        """Run an Apify actor **synchronously** and return dataset items.

        Parameters
        ----------
        actor_id:
            e.g. ``"dtrungtin/binance-candles-scraper"``.
        run_input:
            Input payload forwarded to the actor.
        timeout_secs:
            Max wait before giving up.

        Returns
        -------
        list[dict]
            Items from the actor's default dataset.

        Raises
        ------
        RuntimeError
            If the SDK is missing or the run fails.
        """
        sdk = self._get_sdk()
        if sdk is None:
            raise RuntimeError("apify-client SDK is not available")

        t0 = time.perf_counter()
        log.info("Actor run START — {actor}", actor=actor_id)

        run = sdk.actor(actor_id).call(
            run_input=run_input,
            timeout_secs=timeout_secs,
        )

        elapsed = time.perf_counter() - t0
        dataset_id = run["defaultDatasetId"]
        items: List[Dict[str, Any]] = list(
            sdk.dataset(dataset_id).iterate_items()
        )

        log.info(
            "Actor run COMPLETE — {actor} | {n} items | {s:.1f}s",
            actor=actor_id,
            n=len(items),
            s=elapsed,
        )
        return items

    # ------------------------------------------------------------------
    # Binance candle fetcher (Apify → Binance REST fallback)
    # ------------------------------------------------------------------
    def fetch_binance_candles(
        self,
        symbol: str,
        interval: str = "5m",
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        """Fetch OHLCV candles for *symbol*.

        **Strategy:**

        1. Try each Apify actor in ``_ACTOR_IDS`` (priority order).
        2. If all actors fail, fall back to the free Binance ``/api/v3/klines``
           endpoint (synchronous wrapper around ``aiohttp``).

        Parameters
        ----------
        symbol:
            Binance trading pair (e.g. ``"BTCUSDT"``).
        interval:
            Candle interval (e.g. ``"5m"``).
        limit:
            Number of candles (max 1000 per Binance API call).

        Returns
        -------
        list[dict]
            Each dict has keys:
            ``timestamp``, ``open``, ``high``, ``low``, ``close``, ``volume``.
        """
        # ── Attempt Apify actors first ────────────────────────────────
        for actor_id in _ACTOR_IDS:
            try:
                log.info(
                    "Trying Apify actor {actor} for {sym}/{iv}",
                    actor=actor_id,
                    sym=symbol,
                    iv=interval,
                )
                items = self.run_actor(
                    actor_id,
                    run_input={
                        "symbol": symbol,
                        "interval": interval,
                        "limit": limit,
                    },
                    timeout_secs=120,
                )
                if items:
                    return self._normalise_apify_items(items)
                log.warning("Actor {actor} returned 0 items", actor=actor_id)
            except Exception as exc:
                log.warning(
                    "Actor {actor} failed: {err}",
                    actor=actor_id,
                    err=str(exc),
                )

        # ── Fallback: Binance public REST API ─────────────────────────
        log.info(
            "All Apify actors failed — falling back to Binance REST for {sym}/{iv}",
            sym=symbol,
            iv=interval,
        )
        return self._fetch_binance_rest(symbol, interval, limit)

    # ------------------------------------------------------------------
    # Binance REST fallback
    # ------------------------------------------------------------------
    def _fetch_binance_rest(
        self,
        symbol: str,
        interval: str,
        limit: int,
    ) -> List[Dict[str, Any]]:
        """Synchronous wrapper around the async Binance klines fetch."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # We're inside an already-running event loop (e.g. Jupyter),
            # use a thread to avoid nested-loop issues.
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(
                    asyncio.run,
                    self._async_binance_klines(symbol, interval, limit),
                )
                return future.result(timeout=30)
        else:
            return asyncio.run(
                self._async_binance_klines(symbol, interval, limit)
            )

    async def _async_binance_klines(
        self,
        symbol: str,
        interval: str,
        limit: int,
    ) -> List[Dict[str, Any]]:
        """Hit the Binance ``/api/v3/klines`` endpoint directly."""
        url = f"{_BINANCE_BASE}{_KLINES_PATH}"
        params = {"symbol": symbol, "interval": interval, "limit": limit}

        t0 = time.perf_counter()
        async with aiohttp.ClientSession() as session:
            async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=20)) as resp:
                elapsed_ms = (time.perf_counter() - t0) * 1000
                log.info(
                    "Binance REST GET {url} → {status} ({ms:.0f} ms)",
                    url=url,
                    status=resp.status,
                    ms=elapsed_ms,
                )
                resp.raise_for_status()
                raw: List[List[Any]] = await resp.json()

        # Binance klines format: [[open_time, o, h, l, c, vol, close_time, ...], …]
        candles: List[Dict[str, Any]] = []
        for k in raw:
            candles.append(
                {
                    "timestamp": int(k[0]),     # open time (ms epoch)
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "close": float(k[4]),
                    "volume": float(k[5]),
                }
            )

        log.info(
            "Binance REST returned {n} candles for {sym}/{iv}",
            n=len(candles),
            sym=symbol,
            iv=interval,
        )
        return candles

    # ------------------------------------------------------------------
    # Normalise Apify actor output
    # ------------------------------------------------------------------
    @staticmethod
    def _normalise_apify_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Map whatever schema the Apify actor returns into the standard
        candle format: ``{timestamp, open, high, low, close, volume}``."""
        normalised: List[Dict[str, Any]] = []
        for item in items:
            try:
                normalised.append(
                    {
                        "timestamp": int(
                            item.get("openTime")
                            or item.get("timestamp")
                            or item.get("time", 0)
                        ),
                        "open": float(item.get("open", 0)),
                        "high": float(item.get("high", 0)),
                        "low": float(item.get("low", 0)),
                        "close": float(item.get("close", 0)),
                        "volume": float(item.get("volume", 0)),
                    }
                )
            except (ValueError, TypeError) as exc:
                log.debug("Skipping unparseable item: {err}", err=str(exc))
                continue
        return normalised
