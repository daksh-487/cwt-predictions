# ============================================================
#  CWT Predictions — Makefile
# ============================================================
# Usage:
#   make setup     Install dependencies + create .env
#   make run       Run continuous 5-min prediction loop
#   make once      Run a single prediction cycle
#   make backtest  Run on cached historical data
#   make test      Run the full test suite
#   make dashboard Launch the FastAPI monitoring dashboard
#   make lint      Basic syntax check
#   make clean     Remove caches and build artifacts
# ============================================================

.PHONY: setup run once backtest test dashboard lint clean

# Default Python — override with `make PYTHON=python3.11 …`
PYTHON ?= python

# ── Setup ────────────────────────────────────────────────────
setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install pytest
	@if not exist .env ( copy .env.example .env & echo Created .env from .env.example — fill in your API keys! )

# ── Run modes ────────────────────────────────────────────────
run:
	$(PYTHON) main.py --loop

once:
	$(PYTHON) main.py --once

backtest:
	$(PYTHON) main.py --backtest

# ── Testing ──────────────────────────────────────────────────
test:
	$(PYTHON) -m pytest tests/ -v --tb=short

# ── Dashboard ────────────────────────────────────────────────
dashboard:
	$(PYTHON) -m uvicorn dashboard.app:app --host 0.0.0.0 --port 8000 --reload

# ── Lint ─────────────────────────────────────────────────────
lint:
	$(PYTHON) -m py_compile main.py
	$(PYTHON) -m py_compile agents/orchestrator.py
	$(PYTHON) -m py_compile agents/market_scanner.py
	$(PYTHON) -m py_compile agents/data_fetcher.py
	$(PYTHON) -m py_compile agents/kronos_predictor.py
	$(PYTHON) -m py_compile agents/risk_manager.py
	$(PYTHON) -m py_compile tools/apify_client.py
	$(PYTHON) -m py_compile tools/kronos_wrapper.py
	$(PYTHON) -m py_compile utils/logger.py
	$(PYTHON) -m py_compile utils/db.py
	$(PYTHON) -m py_compile utils/config.py
	@echo All files compiled OK

# ── Clean ────────────────────────────────────────────────────
clean:
	@if exist __pycache__ rmdir /s /q __pycache__
	@if exist .pytest_cache rmdir /s /q .pytest_cache
	@if exist logs rmdir /s /q logs
	@if exist vendor rmdir /s /q vendor
	@echo Cleaned build artifacts
