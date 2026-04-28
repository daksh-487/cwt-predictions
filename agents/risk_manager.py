"""
agents.risk_manager — Fractional Kelly Criterion position-sizing agent.

Takes a Kronos probability and one or two market-implied probabilities
(Polymarket, Kalshi) and computes:

*  The raw Kelly fraction ``f* = (b·p − q) / b``
*  A **0.25× fractional Kelly** bet (configurable)
*  Hard guardrails: max 5 % of bankroll, minimum 2 % edge
*  Arbitrage detection when Polymarket vs Kalshi differ by > 3 %

Every decision is returned as a :class:`RiskDecision` Pydantic model and
logged in a single, human-readable line.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from utils.logger import get_logger

log = get_logger("RiskManager")

# ── Guardrail defaults ───────────────────────────────────────────────
_DEFAULT_KELLY_FRAC = 0.25     # fractional Kelly multiplier
_MAX_BET_PCT = 5.0             # hard cap: 5 % of bankroll
_MIN_EDGE = 0.02               # 2 % minimum edge to place a bet
_ARB_THRESHOLD = 0.03          # 3 % spread → arbitrage flag


# ======================================================================
# Pydantic output model
# ======================================================================
class RiskDecision(BaseModel):
    """Structured output of a single risk assessment."""

    asset: str = Field(description="Short asset code (e.g. 'BTC')")
    direction: str = Field(
        description="'UP', 'DOWN', or 'NO_EDGE'",
    )
    kelly_fraction: float = Field(
        description="Raw fractional Kelly value (already multiplied by kelly_multiplier)",
    )
    recommended_bet_pct: float = Field(
        description="Final recommended bet as a % of bankroll (after all caps)",
    )
    edge_magnitude: float = Field(
        description="Signed edge: kronos_prob - market_implied_prob",
    )
    reasoning: str = Field(
        description="Human-readable explanation of the decision",
    )
    internal_arbitrage: Optional[str] = Field(
        default=None,
        description="Internal horizon arbitrage signal, if detected",
    )

    # ── Backward-compat aliases used by orchestrator ──────────────────
    @property
    def recommended_bet_direction(self) -> str:
        """Alias kept for orchestrator compatibility."""
        return self.direction

    @property
    def edge(self) -> float:
        """Alias kept for orchestrator compatibility."""
        return self.edge_magnitude


# ======================================================================
# RiskManager agent
# ======================================================================
class RiskManager:
    """Computes fractional-Kelly position sizing with hard guardrails.

    Parameters
    ----------
    kelly_multiplier:
        Fraction of full Kelly to use (default 0.25).
    max_bet_pct:
        Hard ceiling on bet size as % of bankroll (default 5.0).
    min_edge:
        Minimum absolute edge to justify a bet (default 0.02 = 2 %).
    arb_threshold:
        If |polymarket_prob − kalshi_prob| exceeds this, flag arbitrage
        (default 0.03 = 3 %).
    """

    def __init__(
        self,
        kelly_multiplier: float = _DEFAULT_KELLY_FRAC,
        max_bet_pct: float = _MAX_BET_PCT,
        min_edge: float = _MIN_EDGE,
        arb_threshold: float = _ARB_THRESHOLD,
        # Legacy alias accepted for backward compatibility
        max_kelly: Optional[float] = None,
    ) -> None:
        self.kelly_multiplier = kelly_multiplier
        self.max_bet_pct = max_bet_pct
        self.min_edge = min_edge
        self.arb_threshold = arb_threshold

        # If the old-style `max_kelly` kwarg was passed, honour it as the
        # multiplier so existing call-sites don't break.
        if max_kelly is not None:
            self.kelly_multiplier = max_kelly

        log.info(
            "RiskManager initialised — kelly_mult={km}, max_bet={mb}%, "
            "min_edge={me}, arb_thresh={at}",
            km=self.kelly_multiplier,
            mb=self.max_bet_pct,
            me=self.min_edge,
            at=self.arb_threshold,
        )

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def evaluate(
        self,
        asset: str,
        kronos_prob_up: float,
        market_implied_prob: float,
        polymarket_prob: Optional[float] = None,
        kalshi_prob: Optional[float] = None,
    ) -> RiskDecision:
        """Evaluate a single opportunity and return a :class:`RiskDecision`.

        Parameters
        ----------
        asset:
            Short asset code (``"BTC"``, ``"ETH"``).
        kronos_prob_up:
            Model-estimated probability of an up move ∈ [0, 1].
        market_implied_prob:
            Combined / average market-implied probability ∈ (0, 1).
        polymarket_prob:
            Polymarket-specific implied prob (optional, for arb check).
        kalshi_prob:
            Kalshi-specific implied prob (optional, for arb check).
        """
        _log = get_logger("RiskManager", asset)

        # ── 1. Edge calculation ───────────────────────────────────────
        edge = kronos_prob_up - market_implied_prob
        abs_edge = abs(edge)

        # ── 2. Minimum-edge gate ──────────────────────────────────────
        if abs_edge < self.min_edge:
            reasoning = (
                f"{asset}: Edge {edge:+.4f} is below the {self.min_edge:.0%} "
                f"minimum threshold — no bet."
            )
            decision = RiskDecision(
                asset=asset,
                direction="NO_EDGE",
                kelly_fraction=0.0,
                recommended_bet_pct=0.0,
                edge_magnitude=round(edge, 6),
                reasoning=reasoning,
            )
            self._log_decision(_log, decision)
            return decision

        # ── 3. Net odds from market price ─────────────────────────────
        #   b = (1 − market_price) / market_price
        #   For UP bets, market_price = market_implied_prob
        #   For DOWN bets, we invert (bet against the UP outcome)
        if edge > 0:
            # Kronos sees more upside than the market
            direction = "UP"
            p = kronos_prob_up
            market_price = market_implied_prob
        else:
            # Kronos sees more downside than the market
            direction = "DOWN"
            p = 1.0 - kronos_prob_up          # prob of DOWN
            market_price = 1.0 - market_implied_prob  # market's DOWN price

        # Guard against division by zero / extreme prices
        market_price = max(0.001, min(0.999, market_price))
        b = (1.0 - market_price) / market_price

        q = 1.0 - p

        # ── 4. Full Kelly ─────────────────────────────────────────────
        #   f* = (b·p − q) / b
        full_kelly = (b * p - q) / b
        full_kelly = max(0.0, full_kelly)     # never negative

        # ── 5. Fractional Kelly ───────────────────────────────────────
        frac_kelly = self.kelly_multiplier * full_kelly

        # ── 6. Hard cap: max_bet_pct ──────────────────────────────────
        bet_pct = min(frac_kelly * 100.0, self.max_bet_pct)

        # ── 7. Arbitrage detection ────────────────────────────────────
        arb_note = ""
        if polymarket_prob is not None and kalshi_prob is not None:
            spread = abs(polymarket_prob - kalshi_prob)
            if spread > self.arb_threshold:
                arb_note = (
                    f" | ARBITRAGE_OPPORTUNITY: Poly={polymarket_prob:.2%} vs "
                    f"Kalshi={kalshi_prob:.2%} (spread={spread:.2%})"
                )

        # ── 8. Build reasoning string ─────────────────────────────────
        prob_source = "avg market"
        if polymarket_prob is not None and kalshi_prob is None:
            prob_source = "Polymarket"
        elif kalshi_prob is not None and polymarket_prob is None:
            prob_source = "Kalshi"

        reasoning = (
            f"{asset}: Kronos P(up)={kronos_prob_up:.2%} vs {prob_source} "
            f"P(up)={market_implied_prob:.2%} → edge={edge:+.2%}. "
            f"Full Kelly={full_kelly:.4f}, "
            f"{self.kelly_multiplier:.0%} frac Kelly={frac_kelly:.4f}, "
            f"capped bet={bet_pct:.1f}% of bankroll."
            f"{arb_note}"
        )

        decision = RiskDecision(
            asset=asset,
            direction=direction,
            kelly_fraction=round(frac_kelly, 6),
            recommended_bet_pct=round(bet_pct, 2),
            edge_magnitude=round(edge, 6),
            reasoning=reasoning,
        )

        self._log_decision(_log, decision)
        return decision

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    @staticmethod
    def _log_decision(logger: Any, d: RiskDecision) -> None:
        """Emit a single, human-scannable log line per decision."""
        logger.info(
            "{asset} | {dir} | Kelly={k:.4f} | Bet={b:.1f}% | Edge={e:+.1%}",
            asset=d.asset,
            dir=d.direction,
            k=d.kelly_fraction,
            b=d.recommended_bet_pct,
            e=d.edge_magnitude,
        )
        if "ARBITRAGE_OPPORTUNITY" in d.reasoning:
            logger.warning("🔔 {reason}", reason=d.reasoning)
        if d.internal_arbitrage:
            logger.warning("⚡ INTERNAL ARB: {arb}", arb=d.internal_arbitrage)

    # ------------------------------------------------------------------
    # Internal horizon arbitrage (assignment scope 6b)
    # ------------------------------------------------------------------
    @staticmethod
    def detect_internal_arbitrage(
        prob_5min: float,
        prob_10min: float,
        prob_15min: float,
        threshold: float = 0.05,
    ) -> Optional[str]:
        """Detect internal arbitrage between time horizons.

        Compares the 15-min directional probability against the three
        individual 5-min step probabilities.  If they disagree (e.g.
        15-min says DOWN but all three 5-min steps say UP), there's an
        internal arbitrage opportunity.

        Parameters
        ----------
        prob_5min, prob_10min, prob_15min:
            P(up) at each horizon from the Kronos model.
        threshold:
            Minimum divergence to flag (default 5%).

        Returns
        -------
        str or None
            Description of the arbitrage signal, or ``None``.
        """
        # Average of the 3 individual 5-min steps
        avg_individual = (prob_5min + prob_10min + prob_15min) / 3.0

        # Check if 15-min (long) disagrees with short-term consensus
        short_up = prob_5min > 0.5 and prob_10min > 0.5
        long_down = prob_15min < 0.5
        short_down = prob_5min < 0.5 and prob_10min < 0.5
        long_up = prob_15min > 0.5

        # Divergence between 15min single-step and the running consensus
        divergence = abs(prob_15min - prob_5min)

        if divergence >= threshold:
            if short_up and long_down:
                return (
                    f"SHORT-LONG DIVERGENCE: 5m={prob_5min:.2%} & "
                    f"10m={prob_10min:.2%} say UP, but "
                    f"15m={prob_15min:.2%} says DOWN "
                    f"(spread={divergence:.2%}). "
                    f"Consider fading the 15m signal."
                )
            elif short_down and long_up:
                return (
                    f"SHORT-LONG DIVERGENCE: 5m={prob_5min:.2%} & "
                    f"10m={prob_10min:.2%} say DOWN, but "
                    f"15m={prob_15min:.2%} says UP "
                    f"(spread={divergence:.2%}). "
                    f"Consider fading the 5m signal."
                )
            else:
                return (
                    f"HORIZON SPREAD: 5m={prob_5min:.2%} vs "
                    f"15m={prob_15min:.2%} "
                    f"(divergence={divergence:.2%}). "
                    f"Monitor for mean reversion."
                )

        return None
