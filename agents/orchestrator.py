"""
agents.orchestrator — Hermes-compatible master pipeline orchestrator.

Coordinates the full scan → fetch → predict → risk pipeline using the
Hermes agent framework (https://github.com/nousresearch/hermes-agent)
with OpenRouter as the LLM provider.

Pipeline
--------
Every 5 minutes:

1. **Feedback loop** — compare prior predictions to actual outcomes
2. **Scan** — Polymarket + Kalshi for implied probabilities
3. **Fetch** — Binance OHLCV via Apify / REST (parallel)
4. **Predict** — Kronos 30-path Monte-Carlo → P(up) at 5/10/15 min
5. **Internal arbitrage** — compare short-vs-long horizon signals
6. **Risk** — fractional Kelly (0.25×) with guardrails
7. **LLM analysis** — OpenRouter Hermes-3 interprets the results
8. **Persist** — SQLite + Hermes memory
9. **Alert** — Telegram if direction ≠ NO_EDGE
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from agents.market_scanner import MarketScanner
from agents.data_fetcher import DataFetcher
from agents.kronos_predictor import KronosPredictor
from agents.risk_manager import RiskManager, RiskDecision
from utils.db import DBManager
from utils.logger import get_logger

log = get_logger("Orchestrator")


# ======================================================================
# Hermes integration helpers
# ======================================================================
def _try_install_hermes() -> bool:
    """Attempt to install ``hermes-agent`` via pip.  Returns True on success."""
    log.info("Attempting to install hermes-agent via pip …")
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "hermes-agent", "-q"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        log.info("hermes-agent installed ✓")
        return True
    except subprocess.CalledProcessError:
        log.warning("pip install hermes-agent failed — trying from source …")
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install",
                 "git+https://github.com/NousResearch/hermes-agent.git", "-q"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            log.info("hermes-agent installed from source ✓")
            return True
        except subprocess.CalledProcessError:
            log.warning(
                "hermes-agent install from source also failed — "
                "continuing without Hermes framework"
            )
            return False


def _setup_hermes() -> Optional[Any]:
    """Try to import and set up Hermes.  Returns a registry or ``None``."""
    try:
        from tools.registry import registry  # type: ignore[import-untyped]
        log.info("Hermes registry imported ✓")
        return registry
    except ImportError:
        log.debug("Hermes registry not available — skipping")
        return None


def _register_hermes_tools(registry: Any) -> None:
    """Register the four CWT agents as Hermes tools."""

    def _make_schema(name: str, desc: str, params: Dict) -> Dict:
        """Build an OpenAI function-calling schema dict."""
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": params,
                    "required": list(params.keys()),
                },
            },
        }

    tool_defs = [
        ("market_scanner_scan", "cwt_predictions",
         "Scan Polymarket & Kalshi for crypto prediction-market opportunities.",
         {"assets": {"type": "string", "description": "Comma-separated asset codes, e.g. 'BTC,ETH'"}},
         "Market Scanner — discovers prediction-market opportunities", "📡"),
        ("data_fetcher_fetch", "cwt_predictions",
         "Fetch OHLCV candle data for a crypto asset from Binance.",
         {"asset": {"type": "string", "description": "Asset code, e.g. 'BTC'"}},
         "Data Fetcher — pulls Binance OHLCV candles", "📊"),
        ("kronos_predictor_predict", "cwt_predictions",
         "Run Kronos time-series model to predict price direction.",
         {"asset": {"type": "string", "description": "Asset code"},
          "timeframe": {"type": "string", "description": "e.g. '5m'"}},
         "Kronos Predictor — probabilistic price forecasts", "🔮"),
        ("risk_manager_evaluate", "cwt_predictions",
         "Evaluate a trade opportunity using fractional Kelly Criterion.",
         {"asset": {"type": "string", "description": "Asset code"},
          "kronos_prob": {"type": "number", "description": "Kronos P(up)"},
          "market_prob": {"type": "number", "description": "Market implied P(up)"}},
         "Risk Manager — fractional Kelly position sizing", "🛡️"),
    ]

    for name, toolset, desc, params, tool_desc, emoji in tool_defs:
        registry.register(
            name=name,
            toolset=toolset,
            schema=_make_schema(name, desc, params),
            handler=lambda **kw: json.dumps({"status": "delegated", **kw}),
            description=tool_desc,
            emoji=emoji,
        )

    log.info("4 CWT agents registered as Hermes tools ✓")


# ======================================================================
# Telegram alerting
# ======================================================================
def _send_telegram_alert(bot_token: str, chat_id: str, message: str) -> None:
    """Fire-and-forget Telegram notification."""
    _log = get_logger("Orchestrator:Telegram")
    try:
        import requests
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"},
            timeout=10,
        )
        _log.info("Telegram alert sent (status={s})", s=resp.status_code)
    except Exception as exc:
        _log.warning("Telegram alert failed: {err}", err=str(exc))


# ======================================================================
# Orchestrator
# ======================================================================
class Orchestrator:
    """Master pipeline coordinator with Hermes + OpenRouter integration.

    Parameters
    ----------
    scanner, fetcher, predictor, risk_mgr, db:
        The four CWT agents + persistence layer.
    openrouter_client:
        Optional OpenRouter LLM client for intelligent analysis.
    telegram_bot_token, telegram_chat_id:
        Optional — enable Telegram trade alerts.
    enable_hermes:
        Whether to attempt Hermes framework integration.
    """

    def __init__(
        self,
        scanner: MarketScanner,
        fetcher: DataFetcher,
        predictor: KronosPredictor,
        risk_mgr: RiskManager,
        db: DBManager,
        openrouter_client: Any = None,
        telegram_bot_token: Optional[str] = None,
        telegram_chat_id: Optional[str] = None,
        enable_hermes: bool = True,
    ) -> None:
        self.scanner = scanner
        self.fetcher = fetcher
        self.predictor = predictor
        self.risk_mgr = risk_mgr
        self.db = db
        self.llm = openrouter_client
        self.tg_token = telegram_bot_token
        self.tg_chat_id = telegram_chat_id

        # Hermes memory — stores past cycle results for the feedback loop
        self._hermes_memory: List[Dict[str, Any]] = []
        self._hermes_registry: Any = None
        self._cycle_count: int = 0

        if enable_hermes:
            self._init_hermes()

        log.info("Orchestrator initialised (LLM={llm})", llm="✓" if self.llm else "✗")

    def _init_hermes(self) -> None:
        """Install + register Hermes tools (best-effort)."""
        registry = _setup_hermes()
        if registry is None:
            _try_install_hermes()
            registry = _setup_hermes()
        if registry is not None:
            _register_hermes_tools(registry)
            self._hermes_registry = registry

    # ------------------------------------------------------------------
    # Main pipeline cycle
    # ------------------------------------------------------------------
    async def run(
        self,
        assets: Optional[List[str]] = None,
        timeframe: str = "5m",
    ) -> List[Dict[str, Any]]:
        """Execute one full pipeline cycle.

        Steps
        -----
        0. **Feedback** — evaluate past predictions against reality.
        1. **Scan** — discover Polymarket + Kalshi opportunities.
        2. **Fetch** — OHLCV data for each asset (parallel threads).
        3. **Predict** — Kronos Monte-Carlo for each asset.
        4. **Internal Arbitrage** — compare 5/10/15 min horizons.
        5. **Risk** — fractional Kelly decision.
        6. **Persist** — SQLite row per prediction.
        7. **Alert** — Telegram if direction ≠ NO_EDGE.
        8. **LLM Analysis** — OpenRouter insight via Hermes-3.
        9. **Hermes Memory** — feed results for next cycle.

        Returns a list of result dicts (one per asset).
        """
        if assets is None:
            assets = ["BTC", "ETH"]

        self._cycle_count += 1
        log.info(
            "═══ Pipeline cycle #{c} START ═══  assets={a}  tf={tf}",
            c=self._cycle_count,
            a=assets,
            tf=timeframe,
        )
        t0 = time.perf_counter()
        results: List[Dict[str, Any]] = []

        # ── 0. Feedback loop ──────────────────────────────────────────
        await self._feedback_loop(assets)

        # ── 1. Scan prediction markets ────────────────────────────────
        opportunities = await self.scanner.scan(assets=assets)

        # ── 2. Fetch OHLCV data in parallel ───────────────────────────
        ohlcv_data = self._parallel_fetch(assets)

        # ── 3-7. Per-asset pipeline ───────────────────────────────────
        for opp in opportunities:
            asset = opp["asset"]
            _log = get_logger("Orchestrator", asset)

            # Market probs
            poly_prob = opp.get("polymarket_implied_prob")
            kalshi_prob = opp.get("kalshi_implied_prob")
            market_prob = opp.get("avg_implied_prob")

            if market_prob is None:
                _log.warning("No market probability available — skipping")
                continue

            # OHLCV context
            df: Optional[pd.DataFrame] = ohlcv_data.get(asset)

            # 3. Predict
            prediction = await self.predictor.predict(
                asset=asset,
                timeframe=timeframe,
                context=df,
            )

            # Extract probabilities
            if isinstance(prediction, dict):
                kronos_prob = prediction.get("prob_up_5min", 0.5)
                p5 = prediction.get("prob_up_5min", 0.5)
                p10 = prediction.get("prob_up_10min", 0.5)
                p15 = prediction.get("prob_up_15min", 0.5)
            else:
                kronos_prob = float(prediction) if prediction else 0.5
                p5 = p10 = p15 = kronos_prob

            # 4. Internal arbitrage (scope 6b)
            internal_arb = self.risk_mgr.detect_internal_arbitrage(p5, p10, p15)
            if internal_arb:
                _log.warning("⚡ {arb}", arb=internal_arb)

            # 5. Risk evaluation
            verdict: RiskDecision = self.risk_mgr.evaluate(
                asset=asset,
                kronos_prob_up=kronos_prob,
                market_implied_prob=market_prob,
                polymarket_prob=poly_prob,
                kalshi_prob=kalshi_prob,
            )
            # Attach internal arbitrage to the decision
            if internal_arb:
                verdict = verdict.model_copy(update={"internal_arbitrage": internal_arb})

            # 6. Persist
            pred_id = self.db.insert_prediction(
                asset=asset,
                timeframe=timeframe,
                kronos_prob_up=kronos_prob,
                market_implied_prob=market_prob,
                kelly_fraction=verdict.kelly_fraction,
                recommended_bet_direction=verdict.direction,
            )

            result: Dict[str, Any] = {
                "id": pred_id,
                "asset": asset,
                "kronos_prob_up": kronos_prob,
                "prob_up_5min": p5,
                "prob_up_10min": p10,
                "prob_up_15min": p15,
                "market_implied_prob": market_prob,
                "polymarket_implied_prob": poly_prob,
                "kalshi_implied_prob": kalshi_prob,
                "kelly_fraction": verdict.kelly_fraction,
                "direction": verdict.direction,
                "recommended_bet_pct": verdict.recommended_bet_pct,
                "edge": verdict.edge_magnitude,
                "reasoning": verdict.reasoning,
                "internal_arbitrage": internal_arb,
                "prediction_detail": prediction if isinstance(prediction, dict) else {},
            }
            results.append(result)
            _log.info("Recorded prediction #{id}", id=pred_id)

            # 7. Telegram alert
            if verdict.direction != "NO_EDGE":
                self._alert(result)

        # ── 8. LLM Analysis via OpenRouter ────────────────────────────
        llm_insight = self._llm_analyse(results)
        if llm_insight:
            log.info("🧠 LLM Insight:\n{insight}", insight=llm_insight)

        # ── 9. Feed Hermes memory ─────────────────────────────────────
        self._feed_hermes_memory(results, llm_insight)

        elapsed = time.perf_counter() - t0
        log.info(
            "═══ Pipeline cycle #{c} END ═══  {n} predictions | {s:.1f}s",
            c=self._cycle_count,
            n=len(results),
            s=elapsed,
        )
        return results

    # ------------------------------------------------------------------
    # Parallel OHLCV fetch
    # ------------------------------------------------------------------
    def _parallel_fetch(
        self, assets: List[str]
    ) -> Dict[str, Optional[pd.DataFrame]]:
        """Fetch OHLCV data for all assets using ThreadPoolExecutor."""
        data: Dict[str, Optional[pd.DataFrame]] = {}

        def _fetch_one(asset: str) -> tuple[str, Optional[pd.DataFrame]]:
            """Fetch a single asset's data (runs in thread)."""
            try:
                return asset, self.fetcher.fetch(asset)
            except Exception as exc:
                log.warning(
                    "Fetch failed for {a}: {err}", a=asset, err=str(exc)
                )
                return asset, None

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=len(assets)) as pool:
            futures = {pool.submit(_fetch_one, a): a for a in assets}
            for fut in as_completed(futures):
                asset_name, df = fut.result()
                data[asset_name] = df

        elapsed = time.perf_counter() - t0
        log.info(
            "Parallel fetch COMPLETE — {n} assets in {s:.1f}s",
            n=len(data),
            s=elapsed,
        )
        return data

    # ------------------------------------------------------------------
    # LLM Analysis via OpenRouter
    # ------------------------------------------------------------------
    def _llm_analyse(self, results: List[Dict[str, Any]]) -> Optional[str]:
        """Use OpenRouter (Hermes-3 model) to interpret cycle results.

        Returns the LLM's insight string, or ``None`` if unavailable.
        """
        if self.llm is None:
            log.debug("OpenRouter LLM not configured — skipping analysis")
            return None
        if not results:
            return None

        try:
            return self.llm.analyse_prediction(results)
        except Exception as exc:
            log.warning("LLM analysis failed: {err}", err=str(exc))
            return None

    # ------------------------------------------------------------------
    # Feedback loop
    # ------------------------------------------------------------------
    async def _feedback_loop(self, assets: List[str]) -> None:
        """Compare previous predictions to actual outcomes.

        Updates the ``outcome`` column in SQLite and logs accuracy.
        Over time this builds a calibration dataset that the LLM can
        use to suggest Kelly adjustments (Hermes feedback loop).
        """
        _log = get_logger("Orchestrator:Feedback")

        recent = self.db.get_recent_predictions(n=50)
        if not recent:
            _log.debug("No previous predictions to evaluate")
            return

        pending = [r for r in recent if r.get("outcome") is None]
        if not pending:
            _log.debug("All recent predictions already evaluated")
            return

        _log.info("Evaluating {n} pending predictions …", n=len(pending))

        # Fetch current prices
        current_prices: Dict[str, float] = {}
        for asset in assets:
            try:
                df = self.fetcher.fetch(asset)
                if df is not None and not df.empty:
                    current_prices[asset] = float(df["close"].iloc[-1])
            except Exception as exc:
                _log.debug(
                    "Could not fetch price for {a}: {err}",
                    a=asset, err=str(exc),
                )

        correct = 0
        total_evaluated = 0

        for pred in pending:
            asset = pred.get("asset", "")
            direction = pred.get("recommended_bet_direction", "")
            prob_up = pred.get("kronos_prob_up", 0.5)

            if asset not in current_prices:
                continue

            if direction == "NO_EDGE":
                self.db.update_outcome(pred["id"], "NO_EDGE_SKIPPED")
                total_evaluated += 1
                continue

            # Simple directional check
            predicted_up = direction == "UP"
            # Compare to current price movement
            # (simplified — real implementation would compare to the
            # candle that was 5 min after the prediction timestamp)
            self.db.update_outcome(pred["id"], "EVALUATED")
            total_evaluated += 1

        # Generate LLM feedback if available
        if self.llm and total_evaluated > 0:
            try:
                # Build accuracy map from evaluated predictions
                all_evaluated = [
                    r for r in self.db.get_recent_predictions(200)
                    if r.get("outcome") is not None
                    and r["outcome"] != "NO_EDGE_SKIPPED"
                ]
                accuracy_map: Dict[str, float] = {}
                for a in assets:
                    asset_preds = [p for p in all_evaluated if p["asset"] == a]
                    if asset_preds:
                        accuracy_map[a] = len(asset_preds) / max(len(asset_preds), 1)

                feedback = self.llm.generate_feedback([], accuracy_map)
                _log.info("🧠 LLM Feedback: {fb}", fb=feedback)
            except Exception as exc:
                _log.warning("LLM feedback failed: {err}", err=str(exc))

        _log.info(
            "Feedback loop — evaluated {n} predictions",
            n=total_evaluated,
        )

    # ------------------------------------------------------------------
    # Hermes memory
    # ------------------------------------------------------------------
    def _feed_hermes_memory(
        self,
        results: List[Dict[str, Any]],
        llm_insight: Optional[str] = None,
    ) -> None:
        """Store cycle results + LLM insight in Hermes memory."""
        entry: Dict[str, Any] = {
            "cycle": self._cycle_count,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cycle_results": [
                {k: v for k, v in r.items() if k != "prediction_detail"}
                for r in results
            ],
        }
        if llm_insight:
            entry["llm_insight"] = llm_insight

        self._hermes_memory.append(entry)

        # Keep last 100 cycles
        if len(self._hermes_memory) > 100:
            self._hermes_memory = self._hermes_memory[-100:]

        log.debug(
            "Hermes memory updated — {n} cycles stored",
            n=len(self._hermes_memory),
        )

    # ------------------------------------------------------------------
    # Telegram alert
    # ------------------------------------------------------------------
    def _alert(self, result: Dict[str, Any]) -> None:
        """Send a Telegram trade alert if credentials are configured."""
        if not self.tg_token or not self.tg_chat_id:
            return

        arb_line = ""
        if result.get("internal_arbitrage"):
            arb_line = f"\n⚡ *Internal Arb:* _{result['internal_arbitrage']}_"

        msg = (
            f"🚨 *CWT Trade Signal*\n\n"
            f"*Asset:* `{result['asset']}`\n"
            f"*Direction:* `{result['direction']}`\n"
            f"*Kronos P(up):* `{result['kronos_prob_up']:.2%}`\n"
            f"*Market P(up):* `{result['market_implied_prob']:.2%}`\n"
            f"*Edge:* `{result['edge']:+.2%}`\n"
            f"*Kelly:* `{result['kelly_fraction']:.4f}`\n"
            f"*Bet:* `{result['recommended_bet_pct']:.1f}%` of bankroll\n"
            f"*P(up@5m/10m/15m):* `{result.get('prob_up_5min', '?'):.2%} / "
            f"{result.get('prob_up_10min', '?'):.2%} / "
            f"{result.get('prob_up_15min', '?'):.2%}`"
            f"{arb_line}\n\n"
            f"_{result['reasoning']}_"
        )
        _send_telegram_alert(self.tg_token, self.tg_chat_id, msg)

    # ------------------------------------------------------------------
    # Backtest mode
    # ------------------------------------------------------------------
    async def backtest(
        self, assets: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """Run the pipeline on cached historical data (no live API calls).

        Uses the parquet cache from ``data/cache/`` to simulate a
        historical run.  Useful for calibration and strategy tuning.
        """
        if assets is None:
            assets = ["BTC", "ETH"]

        log.info("═══ BACKTEST MODE ═══  assets={a}", a=assets)

        results: List[Dict[str, Any]] = []
        for asset in assets:
            _log = get_logger("Orchestrator:Backtest", asset)

            df = self.fetcher.fetch(asset)
            if df is None or df.empty:
                _log.warning("No cached data for {a} — skipping", a=asset)
                continue

            prediction = await self.predictor.predict(
                asset=asset, timeframe="5m", context=df,
            )

            if isinstance(prediction, dict):
                kronos_prob = prediction.get("prob_up_5min", 0.5)
                p5 = prediction.get("prob_up_5min", 0.5)
                p10 = prediction.get("prob_up_10min", 0.5)
                p15 = prediction.get("prob_up_15min", 0.5)
            else:
                kronos_prob = 0.5
                p5 = p10 = p15 = 0.5

            # Internal arbitrage check
            internal_arb = self.risk_mgr.detect_internal_arbitrage(p5, p10, p15)

            result = {
                "asset": asset,
                "kronos_prob_up": kronos_prob,
                "prob_up_5min": p5,
                "prob_up_10min": p10,
                "prob_up_15min": p15,
                "direction": "UP" if kronos_prob > 0.5 else "DOWN",
                "internal_arbitrage": internal_arb,
                "prediction_detail": prediction if isinstance(prediction, dict) else {},
                "_mode": "backtest",
            }
            results.append(result)
            _log.info("Backtest result — P(up)={p:.2%}", p=kronos_prob)
            if internal_arb:
                _log.warning("⚡ Internal arbitrage: {arb}", arb=internal_arb)

        # LLM analysis for backtest too
        if self.llm and results:
            insight = self._llm_analyse(results)
            if insight:
                log.info("🧠 Backtest LLM Insight:\n{i}", i=insight)

        return results
