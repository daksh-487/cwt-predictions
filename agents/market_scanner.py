"""
agents.market_scanner — Scans Polymarket & Kalshi for tradeable crypto markets.

Connects to both prediction-market APIs concurrently, extracts implied
probabilities from YES token / yes_ask prices, and merges results into
a unified per-asset snapshot.  Degrades gracefully if either source is
unavailable.

Usage::

    scanner = MarketScanner(polymarket_client, kalshi_client)
    results = await scanner.scan(assets=["BTC", "ETH"])
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from tools.polymarket_client import PolymarketClient
from tools.kalshi_client import KalshiClient
from utils.logger import get_logger

log = get_logger("MarketScanner")

# Maps short asset codes → Polymarket search keywords
_POLY_SEARCH_TERMS: Dict[str, str] = {
    "BTC": "Bitcoin",
    "ETH": "Ethereum",
}


class MarketScanner:
    """Discovers prediction-market opportunities on Polymarket & Kalshi.

    Each call to :meth:`scan` returns a list of per-asset dicts containing
    implied probabilities from both sources (or ``None`` if a source is
    down), plus the arithmetic average.
    """

    def __init__(
        self,
        polymarket_client: Optional[PolymarketClient] = None,
        kalshi_client: Optional[KalshiClient] = None,
    ) -> None:
        self.polymarket = polymarket_client
        self.kalshi = kalshi_client
        log.info("MarketScanner initialised")

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    async def scan(
        self,
        assets: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Scan both prediction markets for each *asset* and return merged results.

        Parameters
        ----------
        assets:
            Short asset codes to scan (default ``["BTC", "ETH"]``).

        Returns
        -------
        list[dict]
            One dict per asset::

                {
                    "asset": "BTC",
                    "polymarket_implied_prob": 0.54 | None,
                    "kalshi_implied_prob": 0.52 | None,
                    "avg_implied_prob": 0.53 | None,
                    "timestamp": "2026-04-27T05:47:00+00:00",
                }
        """
        if assets is None:
            assets = ["BTC", "ETH"]

        log.info("Starting market scan for assets={a}", a=assets)

        results: List[Dict[str, Any]] = []

        for asset in assets:
            _log = get_logger("MarketScanner", asset)
            _log.info("Scanning {asset} …", asset=asset)

            # Fire both sources concurrently
            poly_task = asyncio.create_task(self._scan_polymarket(asset))
            kalshi_task = asyncio.create_task(self._scan_kalshi(asset))

            poly_prob, kalshi_prob = await asyncio.gather(
                poly_task, kalshi_task, return_exceptions=False,
            )

            # Compute average (skip None sources)
            avg_prob = self._average_probs(poly_prob, kalshi_prob)

            record: Dict[str, Any] = {
                "asset": asset,
                "polymarket_implied_prob": poly_prob,
                "kalshi_implied_prob": kalshi_prob,
                "avg_implied_prob": avg_prob,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            results.append(record)

            _log.info(
                "Scan result — poly={pp}, kalshi={kp}, avg={ap}",
                pp=self._fmt(poly_prob),
                kp=self._fmt(kalshi_prob),
                ap=self._fmt(avg_prob),
            )

        log.info(
            "Scan complete — {n} asset(s) processed",
            n=len(results),
        )
        return results

    # ------------------------------------------------------------------
    # Polymarket scanning
    # ------------------------------------------------------------------
    async def _scan_polymarket(self, asset: str) -> Optional[float]:
        """Query Polymarket for *asset* and return the best YES probability.

        Returns ``None`` on failure (graceful degradation).
        """
        if self.polymarket is None:
            log.warning("Polymarket client not configured — skipping")
            return None

        _log = get_logger("MarketScanner:Polymarket", asset)
        search_term = _POLY_SEARCH_TERMS.get(asset.upper(), asset)

        try:
            _log.info("Searching Polymarket for '{q}' …", q=search_term)
            markets = await self.polymarket.search_markets(
                search_term, active=True, limit=100,
            )

            if not markets:
                _log.warning("No active Polymarket markets found for '{q}'", q=search_term)
                return None

            # Extract YES probabilities from all matching markets and
            # pick the one from the most liquid / most recent market.
            best_prob: Optional[float] = None
            best_volume: float = -1.0

            for mkt in markets:
                prob = PolymarketClient.extract_yes_probability(mkt)
                if prob is None:
                    continue

                # Use volume (or any liquidity proxy) to pick the best market
                volume = _safe_float(mkt.get("volume", 0)) or _safe_float(mkt.get("volumeNum", 0))

                slug = mkt.get("slug", mkt.get("question", "?"))[:60]
                _log.debug(
                    "  market: {slug} | prob={p:.4f} | vol={v:.0f}",
                    slug=slug, p=prob, v=volume,
                )

                if volume > best_volume:
                    best_volume = volume
                    best_prob = prob

            if best_prob is not None:
                _log.info(
                    "Best Polymarket prob for {a} = {p:.4f} (vol={v:.0f})",
                    a=asset, p=best_prob, v=best_volume,
                )
            else:
                _log.warning("Could not extract any YES price from Polymarket results")

            return best_prob

        except Exception as exc:
            _log.warning(
                "Polymarket scan failed for {a}: {err} — degrading gracefully",
                a=asset, err=str(exc),
            )
            return None

    # ------------------------------------------------------------------
    # Kalshi scanning
    # ------------------------------------------------------------------
    async def _scan_kalshi(self, asset: str) -> Optional[float]:
        """Query Kalshi for *asset* and return the best yes_ask probability.

        Returns ``None`` on failure (graceful degradation).
        """
        if self.kalshi is None:
            log.warning("Kalshi client not configured — skipping")
            return None

        _log = get_logger("MarketScanner:Kalshi", asset)

        try:
            _log.info("Searching Kalshi for {a} contracts …", a=asset)
            markets = await self.kalshi.get_markets_for_asset(
                asset, status="open", limit=100,
            )

            if not markets:
                _log.warning("No open Kalshi markets found for {a}", a=asset)
                return None

            # Pick the market with the nearest expiry (≈ 5-min resolution)
            best_prob: Optional[float] = None
            best_ticker: str = ""

            for mkt in markets:
                prob = KalshiClient.extract_yes_probability(mkt)
                if prob is None:
                    continue

                ticker = KalshiClient.extract_ticker(mkt)
                _log.debug(
                    "  market: {ticker} | yes_prob={p:.4f}",
                    ticker=ticker, p=prob,
                )

                # Take the first valid one (API returns sorted by expiry)
                if best_prob is None:
                    best_prob = prob
                    best_ticker = ticker

            if best_prob is not None:
                _log.info(
                    "Best Kalshi prob for {a} = {p:.4f} (ticker={t})",
                    a=asset, p=best_prob, t=best_ticker,
                )
            else:
                _log.warning("Could not extract any yes_ask price from Kalshi results")

            return best_prob

        except Exception as exc:
            _log.warning(
                "Kalshi scan failed for {a}: {err} — degrading gracefully",
                a=asset, err=str(exc),
            )
            return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _average_probs(*probs: Optional[float]) -> Optional[float]:
        """Arithmetic mean of non-None probabilities.  Returns ``None``
        if every input is ``None``."""
        valid = [p for p in probs if p is not None]
        if not valid:
            return None
        return round(sum(valid) / len(valid), 6)

    @staticmethod
    def _fmt(val: Optional[float]) -> str:
        """Format a probability for logging (or 'N/A')."""
        return f"{val:.4f}" if val is not None else "N/A"


def _safe_float(val: Any) -> float:
    """Convert *val* to float, returning 0.0 on failure."""
    try:
        return float(val)
    except (ValueError, TypeError):
        return 0.0
