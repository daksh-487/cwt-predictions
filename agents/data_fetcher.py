"""
agents.data_fetcher — Fetches OHLCV candle data for crypto assets.

Uses :class:`~tools.apify_client.ApifyClientWrapper` (which tries Apify
actors first, then falls back to the Binance public REST API) to pull the
last 1 000 five-minute candles.

Results are returned as a validated ``pandas.DataFrame`` with columns:

    timestamp · open · high · low · close · volume · amount

A local **parquet cache** (``data/cache/{asset}_latest.parquet``) is
maintained so the agent can degrade gracefully when the upstream source
is unavailable.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from tools.apify_client import ApifyClientWrapper, ASSET_SYMBOL_MAP
from utils.logger import get_logger

log = get_logger("DataFetcher")

# ── Cache directory (relative to project root) ───────────────────────
_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"

# ── Expected DataFrame columns ───────────────────────────────────────
_EXPECTED_COLS = ["timestamp", "open", "high", "low", "close", "volume", "amount"]


class DataFetcher:
    """Fetches and validates OHLCV candle data for a given crypto asset.

    Parameters
    ----------
    apify_client:
        An initialised :class:`ApifyClientWrapper` instance.
    cache_dir:
        Override the default cache directory.
    """

    def __init__(
        self,
        apify_client: Optional[ApifyClientWrapper] = None,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.apify = apify_client
        self.cache_dir = cache_dir or _CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        log.info("DataFetcher initialised — cache_dir={d}", d=self.cache_dir)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def fetch(self, asset: str, interval: str = "5m", limit: int = 1000) -> pd.DataFrame:
        """Fetch OHLCV candles for *asset* and return a clean DataFrame.

        Strategy
        --------
        1. Try to pull fresh data via the Apify client (which itself
           attempts Apify actors, then Binance REST).
        2. On **any** failure, fall back to the local parquet cache.
        3. If neither source is available, return an empty DataFrame.

        The DataFrame always has columns:
        ``timestamp, open, high, low, close, volume, amount``.
        ``amount`` = ``close × volume``.
        """
        _log = get_logger("DataFetcher", asset)
        cache_path = self._cache_path(asset)

        # ── Attempt fresh fetch ───────────────────────────────────────
        df = self._fetch_fresh(asset, interval, limit)

        if df is not None and not df.empty:
            # Validate, compute amount, and persist to cache
            df = self._validate(df, asset)
            df["amount"] = df["close"] * df["volume"]
            self._save_cache(df, cache_path, asset)
            _log.info(
                "Fresh data — {n} rows fetched and cached",
                n=len(df),
            )
            return df[_EXPECTED_COLS]

        # ── Fallback: cache ───────────────────────────────────────────
        _log.warning("Fresh fetch failed — attempting cache fallback")
        df = self._load_cache(cache_path, asset)

        if df is not None and not df.empty:
            _log.warning(
                "CACHE HIT — serving {n} cached rows (may be stale)",
                n=len(df),
            )
            if "amount" not in df.columns:
                df["amount"] = df["close"] * df["volume"]
            return df[_EXPECTED_COLS]

        # ── Nothing available ─────────────────────────────────────────
        _log.error("No data available for {a} — returning empty DataFrame", a=asset)
        return pd.DataFrame(columns=_EXPECTED_COLS)

    # ------------------------------------------------------------------
    # Fresh data via Apify / Binance
    # ------------------------------------------------------------------
    def _fetch_fresh(
        self,
        asset: str,
        interval: str,
        limit: int,
    ) -> Optional[pd.DataFrame]:
        """Try to fetch candles from the upstream source."""
        _log = get_logger("DataFetcher", asset)

        if self.apify is None:
            _log.warning("No Apify client configured — skipping fresh fetch")
            return None

        symbol = ASSET_SYMBOL_MAP.get(asset.upper(), f"{asset.upper()}USDT")
        _log.info(
            "Fetching {limit} × {iv} candles for {sym} …",
            limit=limit,
            iv=interval,
            sym=symbol,
        )

        t0 = time.perf_counter()
        try:
            candles = self.apify.fetch_binance_candles(
                symbol=symbol,
                interval=interval,
                limit=limit,
            )
            elapsed = time.perf_counter() - t0
            _log.info(
                "Actor/REST run COMPLETE — {n} rows in {s:.1f}s",
                n=len(candles),
                s=elapsed,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            _log.error(
                "Candle fetch FAILED after {s:.1f}s: {err}",
                s=elapsed,
                err=str(exc),
            )
            return None

        if not candles:
            return None

        df = pd.DataFrame(candles)
        return df

    # ------------------------------------------------------------------
    # Data validation
    # ------------------------------------------------------------------
    def _validate(self, df: pd.DataFrame, asset: str) -> pd.DataFrame:
        """Check for missing candles, duplicates, zero values.

        Logs every anomaly found but does **not** drop rows — the caller
        can decide how strict to be.
        """
        _log = get_logger("DataFetcher:Validate", asset)
        issues = 0

        # --- Duplicate timestamps ---
        n_dupes = int(df["timestamp"].duplicated().sum())
        if n_dupes > 0:
            _log.warning("⚠ {n} duplicate timestamp(s) found", n=n_dupes)
            df = df.drop_duplicates(subset="timestamp", keep="last")
            issues += 1

        # --- Sort by timestamp ---
        df = df.sort_values("timestamp").reset_index(drop=True)

        # --- Missing candles (gaps in 5-min series) ---
        if len(df) >= 2:
            diffs = df["timestamp"].diff().dropna()
            expected_interval_ms = 5 * 60 * 1000  # 5 minutes in ms
            # Allow some tolerance — Binance timestamps are ms-precision
            gap_mask = diffs > (expected_interval_ms * 1.5)
            n_gaps = int(gap_mask.sum())
            if n_gaps > 0:
                _log.warning(
                    "⚠ {n} gap(s) detected in candle series "
                    "(expected {exp}ms interval)",
                    n=n_gaps,
                    exp=expected_interval_ms,
                )
                issues += 1

        # --- Zero / NaN values in OHLCV ---
        for col in ("open", "high", "low", "close", "volume"):
            if col not in df.columns:
                _log.warning("⚠ Missing column: {c}", c=col)
                issues += 1
                continue

            n_zero = int((df[col] == 0).sum())
            n_nan = int(df[col].isna().sum())
            if n_zero > 0:
                _log.warning("⚠ {n} zero value(s) in column '{c}'", n=n_zero, c=col)
                issues += 1
            if n_nan > 0:
                _log.warning("⚠ {n} NaN value(s) in column '{c}'", n=n_nan, c=col)
                issues += 1

        if issues == 0:
            _log.info("Validation PASSED — {n} rows, 0 anomalies", n=len(df))
        else:
            _log.warning(
                "Validation done — {n} rows, {i} anomaly type(s) logged",
                n=len(df),
                i=issues,
            )

        return df

    # ------------------------------------------------------------------
    # Parquet caching
    # ------------------------------------------------------------------
    def _cache_path(self, asset: str) -> Path:
        """Return the cache file path for *asset*."""
        return self.cache_dir / f"{asset.upper()}_latest.parquet"

    def _save_cache(self, df: pd.DataFrame, path: Path, asset: str) -> None:
        """Persist a DataFrame to parquet."""
        _log = get_logger("DataFetcher:Cache", asset)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=False, engine="pyarrow")
            _log.info("Cache SAVED → {p} ({n} rows)", p=path, n=len(df))
        except Exception as exc:
            _log.warning("Cache save failed: {err}", err=str(exc))

    def _load_cache(self, path: Path, asset: str) -> Optional[pd.DataFrame]:
        """Load a cached parquet file, or return ``None``."""
        _log = get_logger("DataFetcher:Cache", asset)
        if not path.exists():
            _log.info("CACHE MISS — no file at {p}", p=path)
            return None
        try:
            df = pd.read_parquet(path, engine="pyarrow")
            _log.info("CACHE HIT — loaded {n} rows from {p}", n=len(df), p=path)
            return df
        except Exception as exc:
            _log.warning("Cache read failed: {err}", err=str(exc))
            return None
