# 🚀 CWT Predictions

**An autonomous multi-agent pipeline that scans prediction markets (Polymarket & Kalshi), fetches real-time Binance OHLCV data, generates probabilistic price forecasts with the Kronos financial foundation model, and sizes positions using fractional Kelly Criterion — all running on a 5-minute loop with LLM-powered analysis via OpenRouter and Telegram trade alerts.**

CWT Predictions bridges the gap between prediction-market mispricing and quantitative forecasting. The pipeline discovers tradeable opportunities where Kronos's directional probability diverges from market-implied odds, detects both cross-market arbitrage (Polymarket vs Kalshi) and internal horizon arbitrage (5-min vs 15-min signals), computes edge-aware position sizes capped at 5% of bankroll, and uses the Hermes-3 LLM (via OpenRouter) to generate intelligent trading insights and feedback.

---

## 📸 Dashboard Preview

![CWT Predictions Dashboard](docs/dashboard.png)

> Live glassmorphic dashboard at `http://localhost:8000` — stat cards, donut chart, activity bars, and auto-refreshing predictions table.

---

## 🏗️ Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                    ORCHESTRATOR (Hermes Framework)                      │
│  5-min schedule │ OpenRouter LLM │ Telegram alerts │ Feedback loop     │
└───────┬──────────┬──────────┬──────────┬──────────┬───────────────────┘
        │          │          │          │          │
   ┌────▼───┐ ┌────▼────┐ ┌──▼──────┐ ┌─▼──────┐ ┌▼─────────┐
   │ Market │ │  Data   │ │ Kronos  │ │  Risk  │ │ OpenRouter│
   │Scanner │ │ Fetcher │ │Predictor│ │Manager │ │   LLM    │
   └────┬───┘ └────┬────┘ └────┬────┘ └───┬────┘ └──────────┘
        │          │           │           │
 ┌──────┴─────┐ ┌──┴───┐  ┌───┴────┐  ┌──┴──────────────┐
 │Polymarket  │ │Apify │  │Kronos  │  │Fractional Kelly │
 │  + Kalshi  │ │  +   │  │Model   │  │  f* = (bp-q)/b  │
 │   APIs     │ │Binance│  │(HF Hub)│  │  × 0.25 cap 5% │
 └────────────┘ └──────┘  └────────┘  │+ Internal Arb   │
                                       │+ Cross-Mkt Arb  │
                                       └─────────────────┘
```

### Agent Responsibilities

| # | Agent | Module | Role |
|---|-------|--------|------|
| 1 | **Market Scanner** | `agents/market_scanner.py` | Scans Polymarket & Kalshi concurrently for crypto markets; extracts implied probabilities |
| 2 | **Data Fetcher** | `agents/data_fetcher.py` | Fetches 1000×5min OHLCV candles via Apify / Binance REST fallback; parquet cache |
| 3 | **Kronos Predictor** | `agents/kronos_predictor.py` | Runs 30 Monte-Carlo paths → P(up) at 5/10/15 min; logistic regression fallback |
| 4 | **Risk Manager** | `agents/risk_manager.py` | Fractional Kelly (0.25×), 5% max bet, 2% edge gate, cross-market + internal arb |
| 5 | **Orchestrator** | `agents/orchestrator.py` | Hermes tool registration, parallel fetch, LLM analysis, feedback loop, Telegram |

### Technology Stack

| Requirement | Implementation |
|---|---|
| **Language** | Python 3.10+ |
| **Framework** | [Hermes Agent](https://github.com/nousresearch/hermes-agent) — tool registration + memory |
| **LLM Provider** | [OpenRouter](https://openrouter.ai) — `nousresearch/hermes-3-llama-3.1-405b:free` |
| **Data Scraping** | [Apify](https://apify.com) + Binance REST fallback |
| **Forecasting** | [Kronos](https://github.com/shiyu-coder/Kronos) (HuggingFace) |
| **Risk Sizing** | Fractional Kelly Criterion with Pydantic output schema |

---

## ⚡ Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/your-org/cwt-predictions.git
cd cwt-predictions
```

### 2. Install Dependencies

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

pip install -r requirements.txt
pip install pytest  # for tests
```

Or with Make: `make setup`

### 3. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env`:
```env
OPENROUTER_API_KEY=sk-or-v1-xxxx
APIFY_TOKEN=apify_api_xxxx
POLYMARKET_API_URL=https://gamma-api.polymarket.com
KALSHI_API_KEY=your-kalshi-key
TELEGRAM_BOT_TOKEN=123456:ABC-DEF
TELEGRAM_CHAT_ID=987654321
DATABASE_PATH=data/cwt_predictions.db
```

### 4. Run the Pipeline

```bash
# Single cycle (test everything works)
python main.py --once

# Continuous 5-minute loop (production)
python main.py --loop

# Backtest on cached historical data
python main.py --backtest
```

### 5. Run Tests

```bash
python -m pytest tests/ -v
# 43 tests covering all agents, Kelly math, arbitrage, OpenRouter, etc.
```

### 6. Launch Dashboard

```bash
python -m uvicorn dashboard.app:app --host 0.0.0.0 --port 8000 --reload
# Visit http://localhost:8000 for the live UI
# Visit http://localhost:8000/docs for the Swagger API
```

---

## 🔑 Getting Free API Keys

### OpenRouter (LLM Provider — Required)
1. Sign up at [openrouter.ai](https://openrouter.ai)
2. Navigate to **API Keys** in the dashboard
3. Create a new key — free tier includes Hermes-3, Llama, Mistral models
4. Set `OPENROUTER_API_KEY=sk-or-v1-...`

### Apify (Data Scraping — Required)
1. Sign up at [apify.com](https://apify.com)
2. Go to **Settings → Integrations → API Tokens**
3. Create a Personal API Token (free plan: $5/month credits)
4. Set `APIFY_TOKEN=apify_api_...`

### Polymarket (No Key Needed)
- Polymarket's Gamma API is **public and free**
- Default: `POLYMARKET_API_URL=https://gamma-api.polymarket.com`

### Kalshi (Trading API)
1. Sign up at [kalshi.com](https://kalshi.com)
2. Navigate to **Settings → API Keys**
3. Generate a new API key pair
4. Set `KALSHI_API_KEY=your-key`

### Telegram Bot (Notifications)
1. Message [@BotFather](https://t.me/BotFather) on Telegram
2. Send `/newbot` and follow the prompts
3. Copy the bot token → `TELEGRAM_BOT_TOKEN`
4. Get your chat_id → `TELEGRAM_CHAT_ID`

---

## 📊 Example Output

```
╔══════════════════════════════════════════════════════════╗
║  🚀  CWT Predictions Pipeline  v1.0.0                  ║
║  Kronos × Kelly × Prediction Markets                   ║
╠══════════════════════════════════════════════════════════╣
║  Mode:       LOOP                                      ║
║  API Keys (masked):                                    ║
║    OPENROUTER    : ********v1-a3Bf                      ║
║    APIFY_TOKEN   : ********k7Xm                        ║
║    KALSHI_API_KEY: ********9dPq                         ║
╚══════════════════════════════════════════════════════════╝

═══ Pipeline cycle #1 START ═══  assets=['BTC', 'ETH']  tf=5m

INFO | MarketScanner  | BTC | Scan result — poly=0.5400, kalshi=0.5200, avg=0.5300
INFO | MarketScanner  | ETH | Scan result — poly=0.4800, kalshi=None, avg=0.4800
INFO | DataFetcher    | BTC | Parallel fetch COMPLETE — 2 assets in 4.2s
INFO | KronosPredictor| BTC | P(up@5m)=0.62 P(up@10m)=0.58 P(up@15m)=0.42
WARN | Orchestrator   | BTC | ⚡ SHORT-LONG DIVERGENCE: 5m=62.00% & 10m=58.00%
                              say UP, but 15m=42.00% says DOWN (spread=20.00%)
INFO | RiskManager    | BTC | BTC | UP | Kelly=0.0450 | Bet=4.5% | Edge=+9.0%
INFO | KronosPredictor| ETH | 🔶 Using logistic-regression fallback
INFO | RiskManager    | ETH | ETH | NO_EDGE | Kelly=0.0000 | Bet=0.0% | Edge=+1.2%

🧠 LLM Insight (Hermes-3 via OpenRouter):
   "BTC shows strong short-term bullish momentum but 15m horizon
    diverges — consider partial position. ETH lacks edge. Monitor
    the internal arbitrage between 5m and 15m signals."

🚨 Telegram alert sent — BTC UP signal

═══ Pipeline cycle #1 END ═══  2 predictions | 14.3s
⏰ Scheduler armed — running every 5 minutes
```

---

## 🔬 Scale Features

### 1. Cross-Market Arbitrage Detection
When Polymarket and Kalshi implied probabilities diverge by >3%, the system flags `ARBITRAGE_OPPORTUNITY`. Buy on the cheaper market, sell on the more expensive one.

### 2. Internal Horizon Arbitrage (Scope 6b)
Compares the 15-min P(up) against individual 5-min step predictions:
- **SHORT-LONG DIVERGENCE** — 5m & 10m say UP, 15m says DOWN (or vice versa)
- **HORIZON SPREAD** — Same direction but large spread suggests mean reversion
- Useful for position timing: enter on the 5m signal, hedge on the 15m reversal

### 3. Multi-Asset Support
Add any asset in 2 steps:
1. Add Binance symbol to `ASSET_SYMBOL_MAP` in `tools/apify_client.py`
2. Add Polymarket search term to `_POLY_SEARCH_TERMS` in `agents/market_scanner.py`

### 4. LLM-Powered Insights (OpenRouter + Hermes-3)
After each prediction cycle, the Hermes-3 LLM (via OpenRouter free tier):
- Interprets cross-asset signals and identifies strongest opportunities
- Analyzes internal arbitrage between time horizons
- Generates calibration feedback based on past prediction accuracy
- Suggests Kelly fraction adjustments as data accumulates

### 5. Dashboard (User Visibility)
Live HTML dashboard at `http://localhost:8000/`:
- Real-time stat cards (UP/DOWN/NO_EDGE counts)
- Auto-refreshing predictions table (every 30s)
- REST API for programmatic access (`/api/predictions`, `/api/stats`)

### 6. Feedback Loop
Each cycle evaluates previous predictions against actual outcomes, updating the `outcome` column in SQLite. Over time, this builds a calibration dataset that the LLM uses to suggest Kelly multiplier adjustments.

---

## 📁 Project Structure

```
cwt-predictions/
├── agents/
│   ├── __init__.py
│   ├── market_scanner.py         # 1. Polymarket + Kalshi scanner
│   ├── data_fetcher.py           # 2. Apify/Binance OHLCV + parquet cache
│   ├── kronos_predictor.py       # 3. Kronos model + logistic fallback
│   ├── risk_manager.py           # 4. Kelly + cross-mkt + internal arb
│   └── orchestrator.py           # 5. Hermes loop + OpenRouter LLM
├── tools/
│   ├── __init__.py
│   ├── polymarket_client.py      # Gamma API client
│   ├── kalshi_client.py          # Kalshi v2 API client
│   ├── apify_client.py           # Apify SDK + Binance REST
│   ├── kronos_wrapper.py         # Kronos model loader
│   └── openrouter_client.py      # OpenRouter LLM (Hermes-3)
├── utils/
│   ├── __init__.py
│   ├── logger.py                 # Loguru structured logging
│   ├── db.py                     # SQLite predictions table
│   └── config.py                 # .env validation
├── dashboard/
│   └── app.py                    # FastAPI + live HTML dashboard
├── tests/
│   └── test_agents.py            # 43 pytest unit tests
├── data/cache/                   # Parquet cache (auto-created)
├── logs/                         # Rotating logs (auto-created)
├── vendor/Kronos/                # Kronos repo (auto-cloned)
├── .env.example
├── requirements.txt
├── Makefile
├── README.md
└── main.py                       # CLI: --once | --loop | --backtest
```

---

## 🧪 Test Coverage

```
43 passed — covering:
  DB Manager           (4 tests)  — CRUD, field validation, ordering
  Risk Manager         (11 tests) — Kelly math, NO_EDGE, caps, arbitrage
  Market Scanner       (4 tests)  — graceful degradation, mocked APIs
  Data Fetcher         (4 tests)  — cache round-trip, validation
  Kronos Predictor     (5 tests)  — fallback baseline, edge cases
  Internal Arbitrage   (8 tests)  — horizon divergence, thresholds
  OpenRouter LLM       (5 tests)  — mocked API, failure fallback
  Integration          (2 tests)  — end-to-end pipeline smoke test
```

---

## 🎥 Video Demo Instructions

1. **Setup**: Ensure all API keys in `.env`, run `pip install -r requirements.txt`
2. **Record** your terminal with [asciinema](https://asciinema.org) or OBS
3. **Demo flow**:
   ```bash
   python main.py --help              # Show CLI options
   python -m pytest tests/ -v         # Show 43 tests passing
   python main.py --once              # Run one full cycle
   python -m uvicorn dashboard.app:app --port 8000 &  # Start dashboard
   # Open http://localhost:8000 in browser to show the live UI
   python main.py --loop              # Start continuous loop, Ctrl+C after 1 cycle
   ```

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
