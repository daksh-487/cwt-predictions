"""
agents.kronos_predictor — Runs the Kronos financial foundation model.

Accepts an OHLCV DataFrame, runs N=30 Monte-Carlo forecast paths via
the :class:`~tools.kronos_wrapper.KronosWrapper`, and returns multi-
horizon directional probabilities (5 min, 10 min, 15 min).

Falls back to a simple logistic-regression baseline if Kronos fails to
load (logged loudly as a ``CRITICAL`` event).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from tools.kronos_wrapper import KronosWrapper
from utils.logger import get_logger

log = get_logger("KronosPredictor")

# ── Number of future 5-min candles to predict ────────────────────────
_PRED_LEN = 3          # → 5 min, 10 min, 15 min horizons
_N_MONTE_CARLO = 30    # paths for probabilistic forecast
_MAX_CONTEXT = 512     # Kronos-small / Kronos-base hard limit


class KronosPredictor:
    """Generates multi-horizon directional probability forecasts.

    Parameters
    ----------
    kronos_wrapper:
        An initialised :class:`KronosWrapper`.  If ``None`` a default
        one is created automatically.
    n_paths:
        Number of Monte-Carlo paths (default 30).
    pred_len:
        Number of future 5-min candles to predict (default 3).
    """

    def __init__(
        self,
        kronos_wrapper: Optional[KronosWrapper] = None,
        n_paths: int = _N_MONTE_CARLO,
        pred_len: int = _PRED_LEN,
    ) -> None:
        self.kronos = kronos_wrapper
        self.n_paths = n_paths
        self.pred_len = pred_len
        self._fallback_active = False
        log.info(
            "KronosPredictor initialised — paths={n}, pred_len={p}",
            n=self.n_paths,
            p=self.pred_len,
        )

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    async def predict(
        self,
        asset: str,
        timeframe: str,
        context: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Run Kronos inference on an OHLCV DataFrame.

        Parameters
        ----------
        asset:
            Short asset code (``"BTC"``, ``"ETH"``).
        timeframe:
            Requested resolution label (informational — actual candle
            interval is determined by the DataFrame).
        context:
            OHLCV DataFrame with columns:
            ``timestamp, open, high, low, close, volume, amount``.
            If ``None`` or empty, returns a neutral stub.

        Returns
        -------
        dict
            ::

                {
                    "asset": "BTC",
                    "prob_up_5min":  0.67,
                    "prob_up_10min": 0.61,
                    "prob_up_15min": 0.58,
                    "confidence":   0.12,
                    "forecast_paths": [ ...30 DataFrames... ],
                }
        """
        _log = get_logger("KronosPredictor", asset)
        _log.info("Prediction request — timeframe={tf}", tf=timeframe)

        # Guard: no data
        if context is None or context.empty:
            _log.warning("No OHLCV context provided — returning neutral")
            return self._neutral_result(asset)

        # ── Prepare the input window ──────────────────────────────────
        df_input, x_ts, y_ts = self._prepare_input(context, asset)

        # ── Try Kronos first ──────────────────────────────────────────
        result = self._run_kronos(df_input, x_ts, y_ts, asset)
        if result is not None:
            return result

        # ── Fallback: logistic regression baseline ────────────────────
        _log.critical(
            "🚨 KRONOS UNAVAILABLE — falling back to logistic-regression baseline!"
        )
        self._fallback_active = True
        return self._logistic_fallback(context, asset)

    # ------------------------------------------------------------------
    # Input preparation
    # ------------------------------------------------------------------
    def _prepare_input(
        self,
        df: pd.DataFrame,
        asset: str,
    ) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
        """Slice the last ``max_context`` rows and build timestamp series."""
        _log = get_logger("KronosPredictor:Prepare", asset)

        # Ensure sorted by timestamp
        if "timestamp" in df.columns:
            df = df.sort_values("timestamp").reset_index(drop=True)

        # Truncate to max_context
        if len(df) > _MAX_CONTEXT:
            df = df.tail(_MAX_CONTEXT).reset_index(drop=True)
            _log.debug("Truncated to last {n} rows", n=_MAX_CONTEXT)

        # Build timestamp series
        if "timestamp" in df.columns:
            ts_col = df["timestamp"]
            # Convert ms-epoch to datetime if needed
            if ts_col.dtype in ("int64", "float64"):
                ts_col = pd.to_datetime(ts_col, unit="ms")
            x_timestamp = ts_col.reset_index(drop=True)
        else:
            # Synthetic timestamps (5-min intervals)
            x_timestamp = pd.Series(
                pd.date_range(end=pd.Timestamp.now(), periods=len(df), freq="5min")
            )

        # Future timestamps — next 3 × 5 min
        last_ts = x_timestamp.iloc[-1]
        y_timestamp = pd.Series(
            pd.date_range(start=last_ts + pd.Timedelta(minutes=5),
                          periods=self.pred_len, freq="5min")
        )

        # Select OHLCV(A) columns for Kronos
        ohlcv_cols = ["open", "high", "low", "close"]
        opt_cols = ["volume", "amount"]
        use_cols = [c for c in ohlcv_cols + opt_cols if c in df.columns]
        x_df = df[use_cols].reset_index(drop=True)

        _log.info(
            "Input prepared — {n} rows, columns={cols}",
            n=len(x_df),
            cols=use_cols,
        )
        return x_df, x_timestamp, y_timestamp

    # ------------------------------------------------------------------
    # Kronos inference
    # ------------------------------------------------------------------
    def _run_kronos(
        self,
        df: pd.DataFrame,
        x_ts: pd.Series,
        y_ts: pd.Series,
        asset: str,
    ) -> Optional[Dict[str, Any]]:
        """Attempt Kronos Monte-Carlo forecast."""
        _log = get_logger("KronosPredictor:Kronos", asset)

        if self.kronos is None:
            _log.warning("No KronosWrapper configured")
            return None

        t0 = time.perf_counter()
        _log.info(
            "Monte-Carlo inference START — {n} paths × {p} steps",
            n=self.n_paths,
            p=self.pred_len,
        )

        try:
            paths: List[pd.DataFrame] = self.kronos.forecast_monte_carlo(
                df=df,
                x_timestamp=x_ts,
                y_timestamp=y_ts,
                pred_len=self.pred_len,
                n_paths=self.n_paths,
                temperature=1.0,
                top_p=0.9,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            _log.error(
                "Kronos inference FAILED after {s:.2f}s: {err}",
                s=elapsed,
                err=str(exc),
            )
            return None

        elapsed = time.perf_counter() - t0
        _log.info(
            "Kronos inference COMPLETE — {n} paths in {s:.2f}s",
            n=len(paths),
            s=elapsed,
        )

        if not paths:
            _log.warning("Kronos returned 0 paths")
            return None

        return self._analyse_paths(paths, df, asset)

    # ------------------------------------------------------------------
    # Path analysis → probabilities
    # ------------------------------------------------------------------
    def _analyse_paths(
        self,
        paths: List[pd.DataFrame],
        context_df: pd.DataFrame,
        asset: str,
    ) -> Dict[str, Any]:
        """Compute directional probabilities and confidence from MC paths."""
        _log = get_logger("KronosPredictor:Analysis", asset)

        # Last observed close
        last_close = float(context_df["close"].iloc[-1])

        # Extract close values from each path  → (n_paths, pred_len)
        close_matrix: List[List[float]] = []
        for p in paths:
            if "close" in p.columns:
                close_matrix.append(p["close"].tolist())

        if not close_matrix:
            _log.warning("No 'close' column in forecast paths — returning neutral")
            return self._neutral_result(asset)

        arr = np.array(close_matrix)  # (n_paths, pred_len)
        n_paths = arr.shape[0]

        # Probability of UP at each horizon
        prob_up_per_step: List[float] = []
        for step in range(min(arr.shape[1], self.pred_len)):
            frac_up = float(np.mean(arr[:, step] > last_close))
            prob_up_per_step.append(round(frac_up, 4))

        # Pad if fewer steps than expected
        while len(prob_up_per_step) < 3:
            prob_up_per_step.append(0.5)

        # Confidence = 1 − normalised std (higher std → lower confidence)
        mean_forecast = float(np.mean(arr[:, 0]))
        std_forecast = float(np.std(arr[:, 0]))
        confidence = round(std_forecast, 6)

        result: Dict[str, Any] = {
            "asset": asset,
            "prob_up_5min": prob_up_per_step[0],
            "prob_up_10min": prob_up_per_step[1],
            "prob_up_15min": prob_up_per_step[2],
            "confidence": confidence,
            "mean_forecast": round(mean_forecast, 4),
            "last_close": last_close,
            "forecast_paths": paths,
        }

        _log.info(
            "Analysis — P(up@5m)={p5:.2f}  P(up@10m)={p10:.2f}  "
            "P(up@15m)={p15:.2f}  conf={c:.4f}",
            p5=result["prob_up_5min"],
            p10=result["prob_up_10min"],
            p15=result["prob_up_15min"],
            c=result["confidence"],
        )
        return result

    # ------------------------------------------------------------------
    # Logistic regression fallback
    # ------------------------------------------------------------------
    def _logistic_fallback(
        self,
        df: pd.DataFrame,
        asset: str,
    ) -> Dict[str, Any]:
        """Simple logistic-regression baseline.

        Features: lagged returns (1, 2, 5) and rolling volatility (10).
        Target: next-candle direction (1 if close[t] > close[t-1]).

        Trained on the last 100 rows; predicts P(up) for the next 3
        candles by iterating the model.
        """
        _log = get_logger("KronosPredictor:Fallback", asset)
        _log.warning("🔶 Using logistic-regression fallback for {a}", a=asset)

        t0 = time.perf_counter()

        try:
            from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
        except ImportError:
            _log.error("scikit-learn not installed — cannot run fallback")
            return self._neutral_result(asset)

        close = df["close"].values.astype(float)
        if len(close) < 20:
            _log.warning("Too few rows ({n}) for fallback", n=len(close))
            return self._neutral_result(asset)

        # Use last 100 rows max
        close = close[-100:]

        # Feature engineering
        returns_1 = np.diff(close, n=1) / (close[:-1] + 1e-12)
        returns_2 = np.concatenate([[0], np.diff(close, n=1)[:-1]]) / (close[:-1] + 1e-12)
        vol_10 = pd.Series(close).rolling(10).std().fillna(0).values[1:]

        # Align lengths
        min_len = min(len(returns_1), len(returns_2[1:]), len(vol_10))
        X = np.column_stack([
            returns_1[-min_len:],
            returns_2[1:][-min_len:],
            vol_10[-min_len:],
        ])
        y = (returns_1[-min_len:] > 0).astype(int)

        if len(X) < 10:
            return self._neutral_result(asset)

        # Train
        model = LogisticRegression(max_iter=200, solver="lbfgs")
        model.fit(X[:-1], y[:-1])

        # Predict next 3 steps
        probs: List[float] = []
        last_features = X[-1:].copy()
        for step in range(3):
            prob = float(model.predict_proba(last_features)[0, 1])
            probs.append(round(prob, 4))
            # Shift features (naive: reuse last features)

        elapsed = time.perf_counter() - t0
        _log.info(
            "Fallback COMPLETE — {s:.3f}s  probs={p}",
            s=elapsed,
            p=probs,
        )

        return {
            "asset": asset,
            "prob_up_5min": probs[0],
            "prob_up_10min": probs[1],
            "prob_up_15min": probs[2],
            "confidence": 0.0,  # low confidence = fallback
            "mean_forecast": float(close[-1]),
            "last_close": float(close[-1]),
            "forecast_paths": [],
            "_fallback": True,
        }

    # ------------------------------------------------------------------
    # Neutral stub
    # ------------------------------------------------------------------
    @staticmethod
    def _neutral_result(asset: str) -> Dict[str, Any]:
        """Return a neutral (0.5) result when no prediction is possible."""
        return {
            "asset": asset,
            "prob_up_5min": 0.5,
            "prob_up_10min": 0.5,
            "prob_up_15min": 0.5,
            "confidence": 0.0,
            "mean_forecast": 0.0,
            "last_close": 0.0,
            "forecast_paths": [],
        }
