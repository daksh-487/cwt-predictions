"""
main.py — Entry point for the CWT Predictions pipeline.

CLI modes
---------
    python main.py --once       Run a single cycle and exit
    python main.py --loop       Run continuously every 5 minutes
    python main.py --backtest   Run on cached historical data

Features a rich startup banner with masked API keys, global exception
handling, and a 5-minute ``schedule`` loop.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
import traceback

import schedule

from utils.config import load_settings, Settings
from utils.db import DBManager
from utils.logger import get_logger

from agents.market_scanner import MarketScanner
from agents.data_fetcher import DataFetcher
from agents.kronos_predictor import KronosPredictor
from agents.risk_manager import RiskManager
from agents.orchestrator import Orchestrator

from tools.polymarket_client import PolymarketClient
from tools.kalshi_client import KalshiClient
from tools.apify_client import ApifyClientWrapper
from tools.kronos_wrapper import KronosWrapper
from tools.openrouter_client import OpenRouterClient

log = get_logger("Main")


# ======================================================================
# Startup banner
# ======================================================================
def _mask(value: str, show: int = 4) -> str:
    """Mask all but the last *show* characters of a secret."""
    if not value or len(value) <= show:
        return "****"
    return "*" * (len(value) - show) + value[-show:]


def _print_banner(settings: Settings, mode: str) -> None:
    """Print a rich ASCII startup banner showing config and schedule."""
    border = "═" * 54
    log.info(f"╔{border}╗")
    log.info(f"║  🚀  CWT Predictions Pipeline  v1.0.0              ║")
    log.info(f"║  Kronos × Kelly × Prediction Markets               ║")
    log.info(f"╠{border}╣")
    log.info(f"║  Mode:       {mode:<40} ║")
    log.info(f"╠{border}╣")
    log.info(f"║  API Keys (masked):                                ║")
    log.info(f"║    OPENROUTER    : {_mask(settings.OPENROUTER_API_KEY):<34} ║")
    log.info(f"║    APIFY_TOKEN   : {_mask(settings.APIFY_TOKEN):<34} ║")
    log.info(f"║    KALSHI_API_KEY: {_mask(settings.KALSHI_API_KEY):<34} ║")
    log.info(f"║    TELEGRAM_BOT  : {_mask(settings.TELEGRAM_BOT_TOKEN):<34} ║")
    log.info(f"║    TELEGRAM_CHAT : {settings.TELEGRAM_CHAT_ID:<34} ║")
    log.info(f"╠{border}╣")
    log.info(f"║  Polymarket URL  : {settings.POLYMARKET_API_URL:<34} ║")
    log.info(f"║  Database        : {settings.DATABASE_PATH:<34} ║")
    log.info(f"╠{border}╣")

    if mode == "LOOP":
        log.info(f"║  Schedule: every 5 minutes                        ║")
    elif mode == "ONCE":
        log.info(f"║  Schedule: single cycle then exit                  ║")
    elif mode == "BACKTEST":
        log.info(f"║  Schedule: backtest on cached data                 ║")

    log.info(f"╚{border}╝")


# ======================================================================
# Pipeline construction
# ======================================================================
def build_pipeline(settings: Settings) -> Orchestrator:
    """Construct the full agent pipeline from validated settings."""
    log.info("Assembling pipeline …")

    # --- Tools ---
    polymarket = PolymarketClient(base_url=settings.POLYMARKET_API_URL)
    kalshi = KalshiClient(api_key=settings.KALSHI_API_KEY)
    apify = ApifyClientWrapper(token=settings.APIFY_TOKEN)
    kronos = KronosWrapper(max_context=512)
    llm = OpenRouterClient(api_key=settings.OPENROUTER_API_KEY)

    # --- Agents ---
    scanner = MarketScanner(polymarket_client=polymarket, kalshi_client=kalshi)
    fetcher = DataFetcher(apify_client=apify)
    predictor = KronosPredictor(kronos_wrapper=kronos)
    risk_mgr = RiskManager(kelly_multiplier=0.25, max_bet_pct=5.0)

    # --- Persistence ---
    db = DBManager(settings.DATABASE_PATH)

    # --- Orchestrator ---
    orchestrator = Orchestrator(
        scanner=scanner,
        fetcher=fetcher,
        predictor=predictor,
        risk_mgr=risk_mgr,
        db=db,
        openrouter_client=llm,
        telegram_bot_token=settings.TELEGRAM_BOT_TOKEN,
        telegram_chat_id=settings.TELEGRAM_CHAT_ID,
        enable_hermes=True,
    )

    log.info("Pipeline assembled ✓")
    return orchestrator


# ======================================================================
# Cycle runner (sync wrapper)
# ======================================================================
def run_cycle(orchestrator: Orchestrator) -> None:
    """Execute one pipeline cycle with global exception handling."""
    try:
        log.info("▶ Triggering scheduled cycle …")
        results = asyncio.run(orchestrator.run())
        log.info("✓ Cycle complete — {n} results", n=len(results))

        for r in results:
            log.info(
                "   {asset} | {dir} | Kelly={k:.4f} | Bet={b:.1f}% | Edge={e:+.2%}",
                asset=r["asset"],
                dir=r["direction"],
                k=r["kelly_fraction"],
                b=r.get("recommended_bet_pct", 0.0),
                e=r["edge"],
            )

    except Exception:
        # Global exception handler — log full traceback and continue
        log.critical(
            "🔥 UNHANDLED EXCEPTION in pipeline cycle:\n{tb}",
            tb=traceback.format_exc(),
        )
        log.warning("Cycle failed — will retry on next schedule tick")


def run_backtest(orchestrator: Orchestrator) -> None:
    """Run backtest mode on cached historical data."""
    try:
        log.info("▶ Running backtest …")
        results = asyncio.run(orchestrator.backtest())
        log.info("✓ Backtest complete — {n} assets processed", n=len(results))

        for r in results:
            log.info(
                "   {asset} | P(up)={p:.2%} | direction={d}",
                asset=r["asset"],
                p=r["kronos_prob_up"],
                d=r["direction"],
            )
    except Exception:
        log.critical(
            "🔥 UNHANDLED EXCEPTION in backtest:\n{tb}",
            tb=traceback.format_exc(),
        )


# ======================================================================
# CLI argument parser
# ======================================================================
def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="cwt-predictions",
        description="CWT Predictions — Kronos × Kelly × Prediction Markets",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--once",
        action="store_true",
        help="Run a single pipeline cycle and exit",
    )
    group.add_argument(
        "--loop",
        action="store_true",
        help="Run continuously every 5 minutes (default)",
    )
    group.add_argument(
        "--backtest",
        action="store_true",
        help="Run on cached historical data for calibration",
    )
    return parser.parse_args()


# ======================================================================
# Main entry point
# ======================================================================
def main() -> None:
    """Start the CWT prediction pipeline."""
    args = parse_args()

    # Determine mode
    if args.once:
        mode = "ONCE"
    elif args.backtest:
        mode = "BACKTEST"
    else:
        mode = "LOOP"

    # Load and validate settings
    try:
        settings = load_settings()
    except EnvironmentError as exc:
        log.error("Configuration error:\n{err}", err=str(exc))
        sys.exit(1)

    # Print startup banner
    _print_banner(settings, mode)

    # Build pipeline
    orchestrator = build_pipeline(settings)

    # ── Execute based on mode ─────────────────────────────────────────
    if mode == "ONCE":
        run_cycle(orchestrator)

    elif mode == "BACKTEST":
        run_backtest(orchestrator)

    elif mode == "LOOP":
        # Run once immediately
        run_cycle(orchestrator)

        # Schedule recurring runs every 5 minutes
        schedule.every(5).minutes.do(run_cycle, orchestrator=orchestrator)
        log.info("⏰ Scheduler armed — running every 5 minutes")
        log.info("Press Ctrl+C to stop")

        try:
            while True:
                schedule.run_pending()
                time.sleep(10)  # check every 10 seconds
        except KeyboardInterrupt:
            log.info("⏹ Shutting down gracefully …")
            sys.exit(0)


if __name__ == "__main__":
    main()
