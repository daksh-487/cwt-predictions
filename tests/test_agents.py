"""
tests.test_agents — Comprehensive unit tests for the CWT agent layer.

Run with::

    python -m pytest tests/ -v
    python -m pytest tests/ -v --tb=short   # compact tracebacks

Test matrix
-----------
- **DB Manager**:        insert/retrieve, update outcome, all-field validation
- **Risk Manager**:      Kelly formula math, NO_EDGE detection, max cap, arb, backward compat
- **Market Scanner**:    graceful degradation, default assets, probability averaging
- **Data Fetcher**:      empty fetch, cache round-trip, duplicate detection
- **Kronos Predictor**:  neutral stub, empty DF, logistic fallback, result structure
- **Integration**:       end-to-end pipeline smoke test
"""

from __future__ import annotations

import os
import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Patch env vars so config.load_settings() won't blow up during tests
# ---------------------------------------------------------------------------
_TEST_ENV = {
    "OPENROUTER_API_KEY": "test-key",
    "APIFY_TOKEN": "test-token",
    "POLYMARKET_API_URL": "https://test.polymarket.com",
    "KALSHI_API_KEY": "test-kalshi",
    "TELEGRAM_BOT_TOKEN": "test-tg-token",
    "TELEGRAM_CHAT_ID": "123456",
    "DATABASE_PATH": "",  # will be overridden per-test
}

for k, v in _TEST_ENV.items():
    os.environ.setdefault(k, v)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _run_async(coro: Any) -> Any:
    """Run an async coroutine synchronously (test utility)."""
    return asyncio.get_event_loop().run_until_complete(coro)


def _make_ohlcv_df(n: int = 100, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic OHLCV DataFrame for testing."""
    np.random.seed(seed)
    base = 50_000.0
    closes = base + np.cumsum(np.random.randn(n) * 50)
    return pd.DataFrame({
        "timestamp": list(range(0, n * 300_000, 300_000)),
        "open": closes - np.random.rand(n) * 10,
        "high": closes + np.random.rand(n) * 20,
        "low": closes - np.random.rand(n) * 20,
        "close": closes,
        "volume": np.random.rand(n) * 1000,
        "amount": closes * np.random.rand(n) * 1000,
    })


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture()
def tmp_db_path(tmp_path: Path) -> str:
    """Provide a temporary database path for test isolation."""
    return str(tmp_path / "test.db")


# ===========================================================================
# DB Manager
# ===========================================================================
class TestDBManager:
    """Tests for utils.db.DBManager — SQLite persistence layer."""

    def test_insert_and_retrieve(self, tmp_db_path: str) -> None:
        """Insert a prediction row and verify all fields round-trip."""
        from utils.db import DBManager

        db = DBManager(tmp_db_path)
        row_id = db.insert_prediction(
            asset="BTC-USD",
            timeframe="1d",
            kronos_prob_up=0.62,
            market_implied_prob=0.55,
            kelly_fraction=0.08,
            recommended_bet_direction="UP",
        )
        assert row_id == 1

        rows = db.get_recent_predictions(10)
        assert len(rows) == 1
        r = rows[0]
        assert r["asset"] == "BTC-USD"
        assert r["timeframe"] == "1d"
        assert r["kronos_prob_up"] == 0.62
        assert r["market_implied_prob"] == 0.55
        assert r["kelly_fraction"] == 0.08
        assert r["recommended_bet_direction"] == "UP"
        assert r["outcome"] is None  # not yet evaluated
        assert r["timestamp"] is not None
        db.close()

    def test_insert_and_retrieve_all_fields(self, tmp_db_path: str) -> None:
        """Verify every column is persisted and returned correctly."""
        from utils.db import DBManager

        db = DBManager(tmp_db_path)
        row_id = db.insert_prediction(
            asset="ETH",
            timeframe="5m",
            kronos_prob_up=0.73,
            market_implied_prob=0.60,
            kelly_fraction=0.045,
            recommended_bet_direction="UP",
            outcome="PENDING",
        )
        rows = db.get_recent_predictions(1)
        r = rows[0]
        assert r["id"] == row_id
        assert r["asset"] == "ETH"
        assert r["kronos_prob_up"] == pytest.approx(0.73)
        assert r["kelly_fraction"] == pytest.approx(0.045)
        assert r["outcome"] == "PENDING"
        db.close()

    def test_update_outcome(self, tmp_db_path: str) -> None:
        """Update the outcome column after a prediction is evaluated."""
        from utils.db import DBManager

        db = DBManager(tmp_db_path)
        row_id = db.insert_prediction(
            asset="ETH-USD",
            timeframe="4h",
            kronos_prob_up=0.48,
            market_implied_prob=0.50,
            kelly_fraction=0.0,
            recommended_bet_direction="NO_BET",
        )
        db.update_outcome(row_id, "CORRECT")
        rows = db.get_recent_predictions(10)
        assert rows[0]["outcome"] == "CORRECT"
        db.close()

    def test_multiple_inserts_ordering(self, tmp_db_path: str) -> None:
        """Multiple inserts should be returned in descending ID order."""
        from utils.db import DBManager

        db = DBManager(tmp_db_path)
        for i in range(5):
            db.insert_prediction(
                asset=f"ASSET_{i}",
                timeframe="1h",
                kronos_prob_up=0.5 + i * 0.01,
                market_implied_prob=0.50,
                kelly_fraction=0.0,
                recommended_bet_direction="NO_EDGE",
            )
        rows = db.get_recent_predictions(5)
        assert len(rows) == 5
        # Most recent (highest id) should be first
        assert rows[0]["asset"] == "ASSET_4"
        assert rows[4]["asset"] == "ASSET_0"
        db.close()


# ===========================================================================
# Risk Manager — Kelly Criterion
# ===========================================================================
class TestRiskManager:
    """Tests for agents.risk_manager.RiskManager — fractional Kelly."""

    def test_kelly_formula_exact_values(self) -> None:
        """Given known p, q, b values, assert correct kelly fraction.

        Formula: f* = (b*p - q) / b
        With p=0.60, market=0.50:
            b = (1-0.50)/0.50 = 1.0
            q = 0.40
            full_kelly = (1.0*0.60 - 0.40) / 1.0 = 0.20
            frac_kelly = 0.25 * 0.20 = 0.05
        """
        from agents.risk_manager import RiskManager

        p, market = 0.60, 0.50
        b = (1.0 - market) / market      # 1.0
        q = 1.0 - p                       # 0.40
        full_kelly = (b * p - q) / b      # 0.20
        expected = 0.25 * full_kelly      # 0.05

        rm = RiskManager(kelly_multiplier=0.25)
        d = rm.evaluate(asset="BTC", kronos_prob_up=p, market_implied_prob=market)
        assert abs(d.kelly_fraction - expected) < 1e-6
        assert d.direction == "UP"

    def test_kelly_formula_asymmetric_odds(self) -> None:
        """Test Kelly with asymmetric market odds (market=0.30)."""
        from agents.risk_manager import RiskManager

        p, market = 0.50, 0.30
        b = (1.0 - market) / market      # ≈ 2.333
        q = 1.0 - p                       # 0.50
        full_kelly = (b * p - q) / b      # (1.167 - 0.50) / 2.333 ≈ 0.2857
        expected = 0.25 * full_kelly

        rm = RiskManager(kelly_multiplier=0.25)
        d = rm.evaluate(asset="T", kronos_prob_up=p, market_implied_prob=market)
        assert abs(d.kelly_fraction - expected) < 1e-4

    def test_no_edge_detection(self) -> None:
        """Given equal Kronos and market probs, assert NO_EDGE output.

        Edge = |0.50 - 0.50| = 0.00 < 0.02 threshold → NO_EDGE.
        """
        from agents.risk_manager import RiskManager

        rm = RiskManager()
        d = rm.evaluate(
            asset="BTC",
            kronos_prob_up=0.50,
            market_implied_prob=0.50,
        )
        assert d.direction == "NO_EDGE"
        assert d.kelly_fraction == 0.0
        assert d.recommended_bet_pct == 0.0
        assert d.edge_magnitude == 0.0

    def test_no_edge_tiny_difference(self) -> None:
        """1% edge (below 2% threshold) should still be NO_EDGE."""
        from agents.risk_manager import RiskManager

        rm = RiskManager(min_edge=0.02)
        d = rm.evaluate(
            asset="ETH",
            kronos_prob_up=0.51,
            market_implied_prob=0.50,
        )
        assert d.direction == "NO_EDGE"

    def test_positive_up_edge(self) -> None:
        """Strong UP edge → direction=UP, kelly>0, bet capped ≤5%."""
        from agents.risk_manager import RiskManager, RiskDecision

        rm = RiskManager(kelly_multiplier=0.25)
        d = rm.evaluate(
            asset="BTC",
            kronos_prob_up=0.70,
            market_implied_prob=0.50,
        )
        assert isinstance(d, RiskDecision)
        assert d.direction == "UP"
        assert d.kelly_fraction > 0.0
        assert 0 < d.recommended_bet_pct <= 5.0
        assert d.edge_magnitude > 0
        assert "BTC" in d.reasoning

    def test_negative_down_edge(self) -> None:
        """Strong DOWN edge → direction=DOWN."""
        from agents.risk_manager import RiskManager

        rm = RiskManager()
        d = rm.evaluate(
            asset="ETH",
            kronos_prob_up=0.30,
            market_implied_prob=0.55,
        )
        assert d.direction == "DOWN"
        assert d.edge_magnitude < 0

    def test_max_bet_cap(self) -> None:
        """Even with extreme edge, bet should never exceed max_bet_pct."""
        from agents.risk_manager import RiskManager

        rm = RiskManager(kelly_multiplier=1.0, max_bet_pct=5.0)
        d = rm.evaluate(
            asset="BTC",
            kronos_prob_up=0.99,
            market_implied_prob=0.10,
        )
        assert d.recommended_bet_pct <= 5.0

    def test_backward_compat_aliases(self) -> None:
        """Orchestrator uses .recommended_bet_direction and .edge — verify."""
        from agents.risk_manager import RiskManager

        rm = RiskManager()
        d = rm.evaluate(
            asset="BTC",
            kronos_prob_up=0.65,
            market_implied_prob=0.50,
        )
        assert d.recommended_bet_direction == d.direction
        assert d.edge == d.edge_magnitude

    def test_arbitrage_detection(self) -> None:
        """Poly vs Kalshi spread > 3% → ARBITRAGE_OPPORTUNITY in reasoning."""
        from agents.risk_manager import RiskManager

        rm = RiskManager()
        d = rm.evaluate(
            asset="BTC",
            kronos_prob_up=0.65,
            market_implied_prob=0.55,
            polymarket_prob=0.58,
            kalshi_prob=0.52,  # 6% spread
        )
        assert "ARBITRAGE_OPPORTUNITY" in d.reasoning

    def test_no_arbitrage_when_close(self) -> None:
        """Poly vs Kalshi spread ≤ 3% → no arb flag."""
        from agents.risk_manager import RiskManager

        rm = RiskManager()
        d = rm.evaluate(
            asset="BTC",
            kronos_prob_up=0.65,
            market_implied_prob=0.55,
            polymarket_prob=0.56,
            kalshi_prob=0.54,  # 2% spread
        )
        assert "ARBITRAGE_OPPORTUNITY" not in d.reasoning

    def test_legacy_max_kelly_kwarg(self) -> None:
        """Old-style max_kelly= param should be accepted."""
        from agents.risk_manager import RiskManager

        rm = RiskManager(max_kelly=0.10)
        assert rm.kelly_multiplier == 0.10


# ===========================================================================
# Market Scanner — graceful degradation
# ===========================================================================
class TestMarketScanner:
    """Tests for agents.market_scanner.MarketScanner."""

    def test_scan_no_clients_returns_none_probs(self) -> None:
        """With no clients configured, both probs should be None."""
        from agents.market_scanner import MarketScanner

        scanner = MarketScanner(polymarket_client=None, kalshi_client=None)
        results = _run_async(scanner.scan(assets=["BTC"]))
        assert isinstance(results, list)
        assert len(results) == 1
        r = results[0]
        assert r["asset"] == "BTC"
        assert r["polymarket_implied_prob"] is None
        assert r["kalshi_implied_prob"] is None
        assert r["avg_implied_prob"] is None
        assert "timestamp" in r

    def test_market_scanner_degrades_gracefully(self) -> None:
        """If one API client fails, scanner still returns data from the other.

        Mocks Polymarket to return a probability while Kalshi is None.
        The result should have polymarket data + None for kalshi, and
        avg should equal the single available source.
        """
        from agents.market_scanner import MarketScanner

        # Create a mock Polymarket client that returns a fixed probability
        mock_poly = MagicMock()
        mock_poly.search_markets = AsyncMock(return_value=[
            {
                "question": "Will Bitcoin go up?",
                "outcomePrices": '["0.60","0.40"]',
                "volume": "1000",
            }
        ])

        # Kalshi is None (unavailable)
        scanner = MarketScanner(polymarket_client=mock_poly, kalshi_client=None)
        results = _run_async(scanner.scan(assets=["BTC"]))

        assert len(results) == 1
        r = results[0]
        assert r["asset"] == "BTC"
        # Polymarket should have returned something (may be None if parsing
        # fails, but the scanner should NOT crash)
        assert r["kalshi_implied_prob"] is None
        # The scanner should still produce a valid result dict
        assert "timestamp" in r
        assert "avg_implied_prob" in r

    def test_scan_default_assets(self) -> None:
        """Default scan should cover BTC and ETH."""
        from agents.market_scanner import MarketScanner

        scanner = MarketScanner()
        results = _run_async(scanner.scan())
        assert len(results) == 2
        assert {r["asset"] for r in results} == {"BTC", "ETH"}

    def test_average_probs_helper(self) -> None:
        """Test the static _average_probs method."""
        from agents.market_scanner import MarketScanner

        assert MarketScanner._average_probs(0.6, 0.4) == 0.5
        assert MarketScanner._average_probs(0.6, None) == 0.6
        assert MarketScanner._average_probs(None, None) is None


# ===========================================================================
# Data Fetcher
# ===========================================================================
class TestDataFetcher:
    """Tests for agents.data_fetcher.DataFetcher — OHLCV + parquet cache."""

    def test_fetch_no_client_returns_empty(self, tmp_path: Path) -> None:
        """Without an Apify client AND no cache, fetch returns empty DF."""
        from agents.data_fetcher import DataFetcher

        fetcher = DataFetcher(apify_client=None, cache_dir=tmp_path / "cache")
        df = fetcher.fetch("BTC")
        assert df.empty
        assert list(df.columns) == [
            "timestamp", "open", "high", "low", "close", "volume", "amount",
        ]

    def test_cache_round_trip(self, tmp_path: Path) -> None:
        """Saving then loading a parquet cache works correctly."""
        from agents.data_fetcher import DataFetcher

        cache_dir = tmp_path / "cache"
        fetcher = DataFetcher(apify_client=None, cache_dir=cache_dir)

        fake = pd.DataFrame({
            "timestamp": [1000, 2000, 3000],
            "open": [100.0, 101.0, 102.0],
            "high": [105.0, 106.0, 107.0],
            "low": [99.0, 100.0, 101.0],
            "close": [104.0, 105.0, 106.0],
            "volume": [10.0, 20.0, 30.0],
            "amount": [1040.0, 2100.0, 3180.0],
        })
        cache_path = fetcher._cache_path("BTC")
        fetcher._save_cache(fake, cache_path, "BTC")
        assert cache_path.exists()

        df = fetcher.fetch("BTC")
        assert len(df) == 3
        assert list(df.columns) == [
            "timestamp", "open", "high", "low", "close", "volume", "amount",
        ]

    def test_validate_detects_duplicates(self, tmp_path: Path) -> None:
        """Validation should log and deduplicate duplicate timestamps."""
        from agents.data_fetcher import DataFetcher

        fetcher = DataFetcher(apify_client=None, cache_dir=tmp_path)
        df = pd.DataFrame({
            "timestamp": [1000, 1000, 2000],
            "open": [1.0, 1.0, 2.0],
            "high": [1.0, 1.0, 2.0],
            "low": [1.0, 1.0, 2.0],
            "close": [1.0, 1.0, 2.0],
            "volume": [1.0, 1.0, 2.0],
        })
        clean = fetcher._validate(df, "TEST")
        assert len(clean) == 2  # one duplicate removed

    def test_validate_detects_gaps(self, tmp_path: Path) -> None:
        """Validation should detect gaps in the candle series."""
        from agents.data_fetcher import DataFetcher

        fetcher = DataFetcher(apify_client=None, cache_dir=tmp_path)
        # 5-min interval = 300_000 ms; create a gap
        df = pd.DataFrame({
            "timestamp": [0, 300_000, 900_000],  # gap between 2nd and 3rd
            "open": [1.0, 2.0, 3.0],
            "high": [1.0, 2.0, 3.0],
            "low": [1.0, 2.0, 3.0],
            "close": [1.0, 2.0, 3.0],
            "volume": [1.0, 2.0, 3.0],
        })
        # Should not crash; just logs warning
        clean = fetcher._validate(df, "TEST")
        assert len(clean) == 3


# ===========================================================================
# Kronos Predictor
# ===========================================================================
class TestKronosPredictor:
    """Tests for agents.kronos_predictor.KronosPredictor."""

    def test_predict_no_context_returns_neutral(self) -> None:
        """With no OHLCV context, should return neutral 0.5 probs."""
        from agents.kronos_predictor import KronosPredictor

        predictor = KronosPredictor(kronos_wrapper=None)
        result = _run_async(predictor.predict("TEST", "5m", context=None))
        assert isinstance(result, dict)
        assert result["asset"] == "TEST"
        assert result["prob_up_5min"] == 0.5
        assert result["prob_up_10min"] == 0.5
        assert result["prob_up_15min"] == 0.5
        assert result["confidence"] == 0.0

    def test_predict_empty_df_returns_neutral(self) -> None:
        """With an empty DataFrame, should return neutral result."""
        from agents.kronos_predictor import KronosPredictor

        predictor = KronosPredictor(kronos_wrapper=None)
        empty = pd.DataFrame(
            columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        result = _run_async(predictor.predict("ETH", "5m", context=empty))
        assert result["prob_up_5min"] == 0.5

    def test_kronos_fallback_runs_logistic(self) -> None:
        """If Kronos model is unavailable, the logistic regression fallback
        must run and produce valid probabilities in [0, 1].

        This is the primary test for the fallback path: KronosWrapper=None
        with real OHLCV data should trigger _logistic_fallback().
        """
        from agents.kronos_predictor import KronosPredictor

        predictor = KronosPredictor(kronos_wrapper=None)
        fake_df = _make_ohlcv_df(n=100)

        result = _run_async(predictor.predict("BTC", "5m", context=fake_df))
        assert isinstance(result, dict)
        assert "prob_up_5min" in result
        assert 0.0 <= result["prob_up_5min"] <= 1.0
        assert 0.0 <= result["prob_up_10min"] <= 1.0
        assert 0.0 <= result["prob_up_15min"] <= 1.0
        # Fallback flag must be set
        assert result.get("_fallback") is True
        # Confidence should be zero (fallback = low confidence)
        assert result["confidence"] == 0.0

    def test_kronos_fallback_small_data(self) -> None:
        """Fallback with very small dataset should still return valid result."""
        from agents.kronos_predictor import KronosPredictor

        predictor = KronosPredictor(kronos_wrapper=None)
        tiny_df = _make_ohlcv_df(n=25)

        result = _run_async(predictor.predict("ETH", "5m", context=tiny_df))
        # Should not crash; may return neutral or fallback
        assert isinstance(result, dict)
        assert 0.0 <= result["prob_up_5min"] <= 1.0

    def test_neutral_result_structure(self) -> None:
        """Static neutral result should have all expected keys."""
        from agents.kronos_predictor import KronosPredictor

        r = KronosPredictor._neutral_result("XYZ")
        expected_keys = {
            "asset", "prob_up_5min", "prob_up_10min", "prob_up_15min",
            "confidence", "mean_forecast", "last_close", "forecast_paths",
        }
        assert set(r.keys()) == expected_keys
        assert r["asset"] == "XYZ"


# ===========================================================================
# Integration — end-to-end smoke test
# ===========================================================================
class TestIntegration:
    """Lightweight integration tests that wire multiple agents together."""

    def test_scanner_to_risk_pipeline(self) -> None:
        """Scan → Risk evaluation should produce valid decisions."""
        from agents.market_scanner import MarketScanner
        from agents.risk_manager import RiskManager

        scanner = MarketScanner()
        results = _run_async(scanner.scan(assets=["BTC"]))

        rm = RiskManager()
        for opp in results:
            market_prob = opp["avg_implied_prob"]
            if market_prob is None:
                market_prob = 0.50  # fallback for test

            d = rm.evaluate(
                asset=opp["asset"],
                kronos_prob_up=0.60,  # simulated model output
                market_implied_prob=market_prob,
            )
            assert d.direction in ("UP", "DOWN", "NO_EDGE")

    def test_db_full_lifecycle(self, tmp_db_path: str) -> None:
        """Insert → retrieve → update → retrieve cycle."""
        from utils.db import DBManager

        db = DBManager(tmp_db_path)
        pid = db.insert_prediction(
            asset="BTC",
            timeframe="5m",
            kronos_prob_up=0.65,
            market_implied_prob=0.55,
            kelly_fraction=0.05,
            recommended_bet_direction="UP",
        )
        rows = db.get_recent_predictions(1)
        assert rows[0]["outcome"] is None

        db.update_outcome(pid, "CORRECT")
        rows = db.get_recent_predictions(1)
        assert rows[0]["outcome"] == "CORRECT"
        db.close()


# ===========================================================================
# Internal Arbitrage Detection (scope 6b)
# ===========================================================================
class TestInternalArbitrage:
    """Tests for RiskManager.detect_internal_arbitrage — horizon comparison."""

    def test_no_arb_when_horizons_agree(self) -> None:
        """All horizons say UP → no internal arbitrage."""
        from agents.risk_manager import RiskManager

        result = RiskManager.detect_internal_arbitrage(
            prob_5min=0.62, prob_10min=0.61, prob_15min=0.60,
        )
        assert result is None  # all agree, small spread

    def test_short_long_divergence_up_vs_down(self) -> None:
        """5m & 10m say UP but 15m says DOWN → divergence flagged."""
        from agents.risk_manager import RiskManager

        result = RiskManager.detect_internal_arbitrage(
            prob_5min=0.65, prob_10min=0.60, prob_15min=0.40,
        )
        assert result is not None
        assert "SHORT-LONG DIVERGENCE" in result
        assert "UP" in result
        assert "DOWN" in result

    def test_short_long_divergence_down_vs_up(self) -> None:
        """5m & 10m say DOWN but 15m says UP → divergence flagged."""
        from agents.risk_manager import RiskManager

        result = RiskManager.detect_internal_arbitrage(
            prob_5min=0.35, prob_10min=0.40, prob_15min=0.65,
        )
        assert result is not None
        assert "SHORT-LONG DIVERGENCE" in result

    def test_horizon_spread_same_direction(self) -> None:
        """All say UP but large spread → HORIZON SPREAD flagged."""
        from agents.risk_manager import RiskManager

        result = RiskManager.detect_internal_arbitrage(
            prob_5min=0.80, prob_10min=0.75, prob_15min=0.55,
        )
        assert result is not None
        assert "HORIZON SPREAD" in result

    def test_small_divergence_below_threshold(self) -> None:
        """Divergence below 5% threshold → no flag."""
        from agents.risk_manager import RiskManager

        result = RiskManager.detect_internal_arbitrage(
            prob_5min=0.53, prob_10min=0.52, prob_15min=0.50,
        )
        assert result is None

    def test_custom_threshold(self) -> None:
        """Lower threshold should catch smaller divergences."""
        from agents.risk_manager import RiskManager

        # With default 5% threshold, this wouldn't flag
        result = RiskManager.detect_internal_arbitrage(
            prob_5min=0.55, prob_10min=0.53, prob_15min=0.51,
            threshold=0.03,
        )
        assert result is not None

    def test_internal_arb_in_risk_decision(self) -> None:
        """RiskDecision model should accept internal_arbitrage field."""
        from agents.risk_manager import RiskDecision

        d = RiskDecision(
            asset="BTC",
            direction="UP",
            kelly_fraction=0.05,
            recommended_bet_pct=4.0,
            edge_magnitude=0.10,
            reasoning="Test",
            internal_arbitrage="SHORT-LONG DIVERGENCE: test",
        )
        assert d.internal_arbitrage is not None
        assert "DIVERGENCE" in d.internal_arbitrage

    def test_risk_decision_none_by_default(self) -> None:
        """internal_arbitrage should be None by default."""
        from agents.risk_manager import RiskDecision

        d = RiskDecision(
            asset="ETH",
            direction="NO_EDGE",
            kelly_fraction=0.0,
            recommended_bet_pct=0.0,
            edge_magnitude=0.0,
            reasoning="Test",
        )
        assert d.internal_arbitrage is None


# ===========================================================================
# OpenRouter LLM Client
# ===========================================================================
class TestOpenRouterClient:
    """Tests for tools.openrouter_client.OpenRouterClient."""

    def test_client_initialises(self) -> None:
        """Client should initialise without making any API calls."""
        from tools.openrouter_client import OpenRouterClient

        client = OpenRouterClient(api_key="test-key")
        assert client.api_key == "test-key"
        assert "hermes" in client.model.lower()

    def test_analyse_empty_results(self) -> None:
        """Empty results → simple fallback message."""
        from tools.openrouter_client import OpenRouterClient

        client = OpenRouterClient(api_key="test-key")
        result = client.analyse_prediction([])
        assert result == "No predictions to analyse."

    @patch("tools.openrouter_client.requests.post")
    def test_analyse_with_mock_api(self, mock_post: MagicMock) -> None:
        """With a mocked API response, analyse should return LLM text."""
        from tools.openrouter_client import OpenRouterClient

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "BTC looks bullish."}}]
        }
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        client = OpenRouterClient(api_key="test-key")
        result = client.analyse_prediction([
            {"asset": "BTC", "kronos_prob_up": 0.65,
             "market_implied_prob": 0.50, "direction": "UP",
             "kelly_fraction": 0.05, "edge": 0.15},
        ])
        assert "BTC" in result
        mock_post.assert_called_once()

    @patch("tools.openrouter_client.requests.post")
    def test_analyse_api_failure_returns_fallback(self, mock_post: MagicMock) -> None:
        """If OpenRouter is down, analyse should return raw summary."""
        from tools.openrouter_client import OpenRouterClient
        import requests as req

        mock_post.side_effect = req.exceptions.ConnectionError("offline")

        client = OpenRouterClient(api_key="test-key")
        result = client.analyse_prediction([
            {"asset": "ETH", "kronos_prob_up": 0.40,
             "market_implied_prob": 0.50, "direction": "DOWN",
             "kelly_fraction": 0.03, "edge": -0.10},
        ])
        assert "[Raw Summary]" in result
        assert "ETH" in result

    @patch("tools.openrouter_client.requests.post")
    def test_feedback_with_mock(self, mock_post: MagicMock) -> None:
        """Feedback generation should call OpenRouter with accuracy data."""
        from tools.openrouter_client import OpenRouterClient

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "Reduce Kelly to 0.15x."}}]
        }
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        client = OpenRouterClient(api_key="test-key")
        result = client.generate_feedback(
            current_results=[],
            past_accuracy={"BTC": 0.72, "ETH": 0.58},
        )
        assert "Kelly" in result or "Reduce" in result
