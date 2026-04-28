"""
tools.openrouter_client — LLM reasoning via OpenRouter API.

Provides an LLM-powered analysis layer that interprets raw prediction
data and generates human-readable trading insights.  Uses the OpenAI-
compatible OpenRouter API with a configurable free model.

Usage::

    client = OpenRouterClient(api_key="sk-or-v1-...")
    insight = client.analyse_prediction(prediction_data)
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

import requests

from utils.logger import get_logger

log = get_logger("OpenRouterClient")

_OPENROUTER_BASE = "https://openrouter.ai/api/v1"
_DEFAULT_MODEL = "nousresearch/hermes-3-llama-3.1-405b:free"
_FALLBACK_MODELS = [
    "nousresearch/hermes-3-llama-3.1-405b:free",
    "meta-llama/llama-3.1-8b-instruct:free",
    "mistralai/mistral-7b-instruct:free",
]


class OpenRouterClient:
    """LLM client for OpenRouter — generates trading insights.

    Parameters
    ----------
    api_key:
        OpenRouter API key (from ``OPENROUTER_API_KEY`` env var).
    model:
        Model identifier (default: Hermes 3 free tier).
    """

    def __init__(
        self,
        api_key: str,
        model: str = _DEFAULT_MODEL,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/cwt-predictions",
            "X-Title": "CWT Predictions Agent",
        }
        log.info(
            "OpenRouterClient initialised — model={m}",
            m=self.model,
        )

    def _chat_completion(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> Optional[str]:
        """Send a chat completion request to OpenRouter.

        Returns the assistant's text response, or ``None`` on failure.
        """
        t0 = time.perf_counter()
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        try:
            resp = requests.post(
                f"{_OPENROUTER_BASE}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=30,
            )
            elapsed = time.perf_counter() - t0
            log.info(
                "OpenRouter API → {status} ({s:.1f}s)",
                status=resp.status_code,
                s=elapsed,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

        except requests.exceptions.RequestException as exc:
            elapsed = time.perf_counter() - t0
            log.error(
                "OpenRouter request FAILED after {s:.1f}s: {err}",
                s=elapsed,
                err=str(exc),
            )
            return None
        except (KeyError, IndexError) as exc:
            log.error("Unexpected OpenRouter response shape: {err}", err=str(exc))
            return None

    # ------------------------------------------------------------------
    # Public: Analyse a prediction cycle
    # ------------------------------------------------------------------
    def analyse_prediction(
        self,
        results: List[Dict[str, Any]],
    ) -> str:
        """Ask the LLM to interpret a batch of prediction results.

        Parameters
        ----------
        results:
            List of per-asset result dicts from the orchestrator.

        Returns
        -------
        str
            LLM-generated trading insight (or a fallback message).
        """
        if not results:
            return "No predictions to analyse."

        # Build a concise summary for the LLM
        summary_lines: List[str] = []
        for r in results:
            line = (
                f"- {r.get('asset', '?')}: "
                f"Kronos P(up)={r.get('kronos_prob_up', 0):.2%}, "
                f"Market P(up)={r.get('market_implied_prob', 0):.2%}, "
                f"Direction={r.get('direction', '?')}, "
                f"Kelly={r.get('kelly_fraction', 0):.4f}, "
                f"Edge={r.get('edge', 0):+.2%}"
            )
            # Add multi-horizon detail if available
            detail = r.get("prediction_detail", {})
            if detail:
                line += (
                    f", P(up@5m)={detail.get('prob_up_5min', '?')}, "
                    f"P(up@10m)={detail.get('prob_up_10min', '?')}, "
                    f"P(up@15m)={detail.get('prob_up_15min', '?')}"
                )
            summary_lines.append(line)

        summary = "\n".join(summary_lines)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are Hermes, a quantitative crypto trading analyst. "
                    "Analyse the following prediction cycle results. "
                    "Identify: (1) strongest signals, (2) any internal arbitrage "
                    "between time horizons, (3) risk warnings, (4) recommended "
                    "actions. Be concise — max 150 words."
                ),
            },
            {
                "role": "user",
                "content": f"Prediction cycle results:\n{summary}",
            },
        ]

        response = self._chat_completion(messages)
        if response is None:
            log.warning("LLM analysis unavailable — returning raw summary")
            return f"[Raw Summary]\n{summary}"

        log.info("LLM insight generated ✓")
        return response

    def generate_feedback(
        self,
        current_results: List[Dict[str, Any]],
        past_accuracy: Dict[str, float],
    ) -> str:
        """Generate a feedback assessment comparing predictions to outcomes.

        Parameters
        ----------
        current_results:
            Latest cycle results.
        past_accuracy:
            Dict of ``{asset: accuracy_pct}`` from historical evaluations.

        Returns
        -------
        str
            LLM-generated calibration feedback.
        """
        acc_lines = [f"- {a}: {v:.1%} accuracy" for a, v in past_accuracy.items()]
        acc_summary = "\n".join(acc_lines) if acc_lines else "No historical data yet."

        messages = [
            {
                "role": "system",
                "content": (
                    "You are Hermes, a prediction calibration analyst. "
                    "Based on the model's past accuracy and current predictions, "
                    "suggest Kelly fraction adjustments and confidence levels. "
                    "Be data-driven and concise — max 100 words."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Past prediction accuracy:\n{acc_summary}\n\n"
                    f"Current cycle: {len(current_results)} predictions made."
                ),
            },
        ]

        response = self._chat_completion(messages, max_tokens=256)
        return response or "[Feedback unavailable — LLM offline]"
