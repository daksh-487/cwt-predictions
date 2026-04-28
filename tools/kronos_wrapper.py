"""
tools.kronos_wrapper — Interface to the Kronos financial foundation model.

On first use, clones ``https://github.com/shiyu-coder/Kronos`` into
``vendor/Kronos`` (if not already present), adds it to ``sys.path``, then
loads:

    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    model     = Kronos.from_pretrained("NeoQuasar/Kronos-small")

Models are cached locally by HuggingFace Hub.

All operations are timed and logged via Loguru.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from utils.logger import get_logger

log = get_logger("KronosWrapper")

# ── Paths ─────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_VENDOR_DIR = _PROJECT_ROOT / "vendor"
_KRONOS_DIR = _VENDOR_DIR / "Kronos"

# ── HuggingFace model identifiers ────────────────────────────────────
_TOKENIZER_HF = "NeoQuasar/Kronos-Tokenizer-base"
_MODEL_HF = "NeoQuasar/Kronos-small"


def _ensure_kronos_repo() -> Path:
    """Clone the Kronos repo into ``vendor/Kronos`` if not present.

    Returns the path to the cloned repo.
    """
    if _KRONOS_DIR.exists() and (_KRONOS_DIR / "model" / "__init__.py").exists():
        log.debug("Kronos repo already present at {p}", p=_KRONOS_DIR)
        return _KRONOS_DIR

    _VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    repo_url = "https://github.com/shiyu-coder/Kronos.git"
    log.info("Cloning Kronos repo → {dir} …", dir=_KRONOS_DIR)

    t0 = time.perf_counter()
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(_KRONOS_DIR)],
            check=True,
            capture_output=True,
            text=True,
        )
        elapsed = time.perf_counter() - t0
        log.info("Kronos cloned ✓ ({s:.1f}s)", s=elapsed)
    except FileNotFoundError:
        log.error("git is not installed — cannot clone Kronos repo")
        raise RuntimeError("git is required to clone the Kronos repo")
    except subprocess.CalledProcessError as exc:
        log.error("git clone failed: {err}", err=exc.stderr.strip())
        raise RuntimeError(f"Failed to clone Kronos: {exc.stderr.strip()}")

    return _KRONOS_DIR


def _add_kronos_to_path() -> None:
    """Add the Kronos repo root to ``sys.path`` so ``from model import …``
    resolves to the vendored code."""
    kronos_str = str(_KRONOS_DIR)
    if kronos_str not in sys.path:
        sys.path.insert(0, kronos_str)
        log.debug("Added {p} to sys.path", p=kronos_str)


class KronosWrapper:
    """Loads the Kronos financial foundation model and exposes a
    ``forecast()`` method for OHLCV DataFrames.

    The model is lazy-loaded on the first call to avoid slow import
    times at startup.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        max_context: int = 512,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_context = max_context
        self._predictor: Any = None
        self._loaded = False
        log.info(
            "KronosWrapper configured — device={d}, max_context={mc}",
            d=self.device,
            mc=self.max_context,
        )

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------
    def _load(self) -> bool:
        """Clone repo (if needed), import, and load models.

        Returns ``True`` on success, ``False`` on failure.
        """
        if self._loaded:
            return self._predictor is not None

        self._loaded = True  # prevent repeated attempts
        t0 = time.perf_counter()

        try:
            _ensure_kronos_repo()
            _add_kronos_to_path()

            log.info("Importing Kronos model classes …")
            from model import Kronos, KronosTokenizer, KronosPredictor as _KP

            log.info("Loading tokenizer from {hf} …", hf=_TOKENIZER_HF)
            tokenizer = KronosTokenizer.from_pretrained(_TOKENIZER_HF)

            log.info("Loading model from {hf} …", hf=_MODEL_HF)
            model = Kronos.from_pretrained(_MODEL_HF)

            self._predictor = _KP(model, tokenizer, max_context=self.max_context)

            elapsed = time.perf_counter() - t0
            log.info("Kronos fully loaded ✓ ({s:.1f}s)", s=elapsed)
            return True

        except Exception as exc:
            elapsed = time.perf_counter() - t0
            log.error(
                "Kronos load FAILED after {s:.1f}s: {err}",
                s=elapsed,
                err=str(exc),
            )
            self._predictor = None
            return False

    # ------------------------------------------------------------------
    # Public: single-run forecast
    # ------------------------------------------------------------------
    def forecast(
        self,
        df: pd.DataFrame,
        x_timestamp: pd.Series,
        y_timestamp: pd.Series,
        pred_len: int = 3,
        sample_count: int = 30,
        temperature: float = 1.0,
        top_p: float = 0.9,
    ) -> Optional[pd.DataFrame]:
        """Run a single Kronos prediction.

        Parameters
        ----------
        df:
            Historical OHLCV DataFrame (at minimum: open, high, low, close).
        x_timestamp:
            Timestamps aligned with *df*.
        y_timestamp:
            Future timestamps to predict.
        pred_len:
            Number of future steps.
        sample_count:
            Monte-Carlo samples (paths) for probabilistic output.
        temperature:
            Sampling temperature.
        top_p:
            Nucleus-sampling probability.

        Returns
        -------
        pd.DataFrame | None
            Predicted OHLCV DataFrame, or ``None`` on failure.
        """
        if not self._load():
            return None

        t0 = time.perf_counter()
        log.info(
            "Kronos predict START — rows={n}, pred_len={p}, samples={s}",
            n=len(df),
            p=pred_len,
            s=sample_count,
        )

        try:
            pred_df = self._predictor.predict(
                df=df,
                x_timestamp=x_timestamp,
                y_timestamp=y_timestamp,
                pred_len=pred_len,
                T=temperature,
                top_p=top_p,
                sample_count=sample_count,
            )
            elapsed = time.perf_counter() - t0
            log.info("Kronos predict COMPLETE — {s:.2f}s", s=elapsed)
            return pred_df

        except Exception as exc:
            elapsed = time.perf_counter() - t0
            log.error(
                "Kronos predict FAILED after {s:.2f}s: {err}",
                s=elapsed,
                err=str(exc),
            )
            return None

    # ------------------------------------------------------------------
    # Public: batch forecast (N Monte-Carlo paths)
    # ------------------------------------------------------------------
    def forecast_monte_carlo(
        self,
        df: pd.DataFrame,
        x_timestamp: pd.Series,
        y_timestamp: pd.Series,
        pred_len: int = 3,
        n_paths: int = 30,
        temperature: float = 1.0,
        top_p: float = 0.9,
    ) -> List[pd.DataFrame]:
        """Generate *n_paths* independent forecast paths.

        Each call to ``predict()`` with ``sample_count=1`` produces one
        deterministic path given the stochastic sampling.  We call it
        *n_paths* times and return all paths.

        Uses ``predict_batch()`` when available for GPU parallelism.
        """
        if not self._load():
            return []

        t0 = time.perf_counter()
        log.info(
            "Monte-Carlo START — {n} paths, pred_len={p}",
            n=n_paths,
            p=pred_len,
        )

        paths: List[pd.DataFrame] = []

        # Try batch approach: feed the same series N times
        try:
            df_list = [df.copy() for _ in range(n_paths)]
            x_ts_list = [x_timestamp.copy() for _ in range(n_paths)]
            y_ts_list = [y_timestamp.copy() for _ in range(n_paths)]

            result_list = self._predictor.predict_batch(
                df_list=df_list,
                x_timestamp_list=x_ts_list,
                y_timestamp_list=y_ts_list,
                pred_len=pred_len,
                T=temperature,
                top_p=top_p,
                sample_count=1,
                verbose=False,
            )
            paths = result_list
            elapsed = time.perf_counter() - t0
            log.info(
                "Monte-Carlo (batch) COMPLETE — {n} paths in {s:.2f}s",
                n=len(paths),
                s=elapsed,
            )

        except Exception as batch_exc:
            log.warning(
                "predict_batch failed ({err}), falling back to sequential",
                err=str(batch_exc),
            )
            # Fallback: sequential predictions
            for i in range(n_paths):
                pred = self.forecast(
                    df=df,
                    x_timestamp=x_timestamp,
                    y_timestamp=y_timestamp,
                    pred_len=pred_len,
                    sample_count=1,
                    temperature=temperature,
                    top_p=top_p,
                )
                if pred is not None:
                    paths.append(pred)

            elapsed = time.perf_counter() - t0
            log.info(
                "Monte-Carlo (sequential) COMPLETE — {n}/{t} paths in {s:.2f}s",
                n=len(paths),
                t=n_paths,
                s=elapsed,
            )

        return paths
