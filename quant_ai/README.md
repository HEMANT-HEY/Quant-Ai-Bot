# QUANT AI — Institutional Forex Trading & Market Intelligence Platform

> **Safety Notice**: QUANT AI defaults to `DEMO_AUTO` with `QUANT_AI_LIVE_TRADING_ENABLED=false`. Martingale and grid loss-recovery strategies are permanently disabled in code. Never enable live capital execution until you have validated walk-forward out-of-sample performance on real broker history and completed extended Demo forward-testing.

---

## Overview

**QUANT AI** is a modular, research-driven Forex analysis, backtesting, risk-governance, and MetaTrader 5 execution platform built with **Python 3.11**, **FastAPI**, **React + TypeScript + Tailwind CSS**, **TradingView Lightweight Charts**, and **SQLAlchemy + Alembic**.

### Core Design Principles

- **Strict Anti-Repainting & Timestamp Causality**: Every candle scanner, technical indicator, Smart Money Concept (SMC) detector, regime classifier, and entry rule evaluates strictly closed/historical bars available at the analysis timestamp.
- **`NO_TRADE` as a First-Class Decision**: Signals are rejected when spread limits, tick freshness, news-event blackouts, regime incompatibility, minimum Risk:Reward (`>= 1.5` default), or portfolio risk budgets are violated.
- **Risk Engine Authority**: Portfolio risk limits (per-trade risk, daily loss cap, total drawdown cap, max simultaneous trades, aggregate risk cap) override AI and strategy outputs before any order can be sent.
- **Execution Verification**: Orders sent via the MetaTrader 5 Python IPC bridge are never assumed filled without inspecting `order_send` retcodes, broker deal/order IDs, and resulting open positions.
- **No Fabricated Numbers**: The dashboard never invents account balances, equity curves, win rates, or backtest metrics. When MT5 is disconnected or no trades/backtests exist, the UI displays honest disconnected/empty states.

---

## Dashboard Screenshots

All screenshots below were captured directly from the running QUANT AI production web dashboard (`http://127.0.0.1:8000`) with MT5 disconnected in `DEMO_AUTO` mode (`WS: LIVE`).

### 1. Institutional Overview (`/?page=overview`)

Displays real-time MT5 connectivity status, trading authorization badge, emergency stop state, monitored Forex pairs (`EURUSD`, `GBPUSD`, `USDJPY`, `USDCHF`, `USDCAD`, `AUDUSD`, `NZDUSD`), honest AI engine status (`RULES_ENGINE_ACTIVE_NO_TRAINED_ML`), and real TradeJournal summary metrics.

![Institutional Overview](docs/screenshots/01-overview.png)

### 2. Strategy Management (`/?page=strategies`)

Interactive control panel for the **9 strategy modules** (*Trend Following*, *Trend Pullback*, *Momentum Continuation*, *Breakout and Retest*, *Support/Resistance Reversal*, *Liquidity Sweep Reversal*, *Order Block Retest*, *FVG Retest*, and *Range Trading*), showing compatible market regimes, minimum R:R, and spread caps.

![Strategy Settings](docs/screenshots/02-strategies.png)

### 3. Risk Management & Safety Locks (`/?page=risk`)

Enforces portfolio risk limits (`0.25%` risk per trade, `1%` max daily loss, `5%` max total drawdown, `2` max simultaneous trades, `0.5%` max aggregate risk, `1.5` min R:R, `2.5` max spread pips, `10s` max tick age), a one-click **Emergency Stop**, and permanent **Martingale / Grid Loss-Recovery** locks.

![Risk Management](docs/screenshots/03-risk-management.png)

### 4. MetaTrader 5 Terminal Connection (`/?page=mt5`)

Connects or disconnects the local Windows MetaTrader 5 desktop terminal (`terminal64.exe`) using write-only demo credentials in memory/env without ever persisting or returning passwords in API responses.

![MT5 Terminal Connection](docs/screenshots/04-mt5-connection.png)

### 5. Walk-Forward Backtesting Engine (`/?page=backtesting`)

Runs chronological In-Sample / Out-of-Sample backtests with realistic transaction costs (spread in pips, commission `$`/lot, slippage in pips) strictly against live/historical MT5 broker data.

![Walk-Forward Backtesting Engine](docs/screenshots/05-backtesting.png)

---

## Architecture & Directory Structure

```text
quant_ai/
├── ai/                   # Feature engineering, model training, Platt calibration & versioning
├── analysis/             # 39-pattern candlestick engine, scanner, indicators, SMC, S/R, regime, sessions, news filter
├── backend/              # FastAPI REST API + WebSocket stream (/ws/stream) + QuantAIService
├── backtesting/          # Transaction-cost backtest engine, walk-forward OOS, Monte Carlo simulation
├── data/                 # Local SQLite database directory (quant_ai.db)
├── database/             # SQLAlchemy models, Alembic migrations, persistent TradeJournal
├── docs/screenshots/     # Captured dashboard UI screenshots
├── execution/            # Order lifecycle manager, duplicate prevention, BE/trailing/partial exits
├── frontend/             # React 18 + TypeScript + Tailwind CSS + Vite + Lightweight Charts UI (17 views)
├── logs/                 # Rotating JSON & structured system logs
├── models/               # Saved AI/ML model artifacts & metadata (gitignored/empty until trained)
├── mt5/                  # MetaTrader 5 Python IPC connector, account, market data, positions, executor
├── notifications/        # Telegram Bot alerting service
├── risk/                 # Position sizing, drawdown/daily loss circuit breakers, spread & tick guards
├── strategies/           # 9 rule-based strategy modules + unified trading decision engine
├── tests/                # 9 unit & integration test suites (pytest)
├── .env.example          # Environment variable template (copy to .env)
├── alembic.ini           # Alembic migration config
├── config.py             # Pydantic settings & safety validation
├── DEPLOYMENT.md         # Full deployment, Windows VPS & live-checklist guide
├── Dockerfile            # Container build for FastAPI + built frontend
├── docker-compose.yml    # PostgreSQL + Redis + QUANT AI API stack
├── main.py               # Unified CLI entrypoint (--check-mt5, --scan-candles, --run-demo-cycle, --demo-loop, --serve-api)
├── pyproject.toml        # Package metadata & pytest configuration
└── requirements.txt      # Pinned Python runtime dependencies
```

---

## Dashboard Views (18 Modules)

You can navigate via the left sidebar or directly via URL query parameters (`http://127.0.0.1:8000/?page=<id>`):

| Page ID | View | Purpose |
| :--- | :--- | :--- |
| `overview` | Overview | Real MT5 account state, P&L, AI/execution governance badges, symbol universe |
| `charts` | Live Market Charts | Interactive candlestick chart via TradingView Lightweight Charts |
| `intelligence` | AI Analysis | Unified market direction, regime, trend strength, bullish/bearish factors, `NO_TRADE` conditions |
| `signals` | BUY / SELL Signals | Real-time strategy & risk-filtered trade proposals with rejection explanations |
| `candlesticks` | Candlestick Scanner | Multi-symbol / multi-timeframe pattern detection with ratios & confirmation rules |
| `smc` | SMC Analysis | BOS, CHoCH, Order Blocks, Fair Value Gaps (FVG), and liquidity sweeps |
| `strategies` | Strategy Settings | Enable/disable the 9 strategies and inspect regime/filter compatibility |
| `risk` | Risk Management | Edit conservative risk limits, inspect hardcoded safety locks, trigger Emergency Stop |
| `positions` | Open Positions | Live MT5 demo positions with floating P&L, SL/TP, and close controls |
| `trades` | Trade History | Persistent SQLAlchemy/Alembic `TradeJournal` history |
| `backtesting` | Backtesting Reports | Walk-forward In-Sample / Out-of-Sample & transaction-cost reports |
| `ai` | AI Performance | Model calibration metrics, active model version, and training status |
| `mt5` | MT5 Connection | Connect/disconnect Windows `terminal64.exe` demo session |
| `calendar` | Economic Calendar | Upcoming high-impact news events and blackout windows |
| `logs` | System Logs | Live operational, execution, and error logs |
| `telegram` | Telegram Settings | Configure bot alerts and send test notifications |
| `settings` | General Settings | Trading mode inspection (`DEMO_AUTO` / `SIGNAL_ONLY`) & platform parameters |
| `about` | About Us | Full usage guide, system workflow & all platform features (in Hindi) |

---

## Prerequisites

- **OS**: Windows 10/11 (x64) for native MetaTrader 5 Python IPC integration
- **MetaTrader 5 Desktop Terminal** (`terminal64.exe`): Required on the same Windows host (the mobile iOS/Android MT5 app cannot be accessed directly by the Python `MetaTrader5` package, though both connect to the same broker account)
- **Python**: 3.11+
- **Node.js**: 20+ (only required if modifying or rebuilding `frontend/`)

---

## Quickstart (Windows PowerShell)

### 1. Environment Setup

```powershell
cd e:\forex\quant_ai
Copy-Item .env.example .env
```

Edit `.env` with your **Demo** account settings (never commit `.env` to version control). Default database is local SQLite (`sqlite:///./data/quant_ai.db`).

### 2. Initialize Database Schema

```powershell
cd e:\forex\quant_ai
.\.venv\Scripts\alembic.exe upgrade head
```

*(Fresh setups can install Python dependencies into `.venv` using `pip install -r requirements.txt` or `uv pip install -r requirements.txt`.)*

### 3. Build Frontend Bundle (if modified)

```powershell
cd e:\forex\quant_ai\frontend
npm install
npm run build
```

### 4. Start the Web Dashboard + FastAPI + WebSocket Server

```powershell
cd e:\forex\quant_ai
.\.venv\Scripts\python.exe -m quant_ai.main --serve-api
```

Open `http://127.0.0.1:8000` in your browser.

---

## Connecting MetaTrader 5 (Including XM Demo Accounts)

Because the official `MetaTrader5` Python library communicates via local Windows IPC with **MetaTrader 5 Desktop (`terminal64.exe`)**, connecting an account you created on the XM 360 / MT5 mobile app works in two steps:

1. **Install MetaTrader 5 Desktop on Windows** (download MT5 from your broker or MetaQuotes) and sign in with your **existing Demo Login ID, Password, and Broker Server** (e.g., `XMGlobal-MT5 ...`).
2. **Enable Algorithmic Trading** inside MT5 Desktop:
   - `Tools -> Options -> Expert Advisors`
   - Check **Allow algorithmic trading**
3. **Connect from QUANT AI**:
   - Either populate `MT5_TERMINAL_PATH`, `MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER` in `.env` and verify via:
     ```powershell
     .\.venv\Scripts\python.exe -m quant_ai.main --check-mt5
     ```
   - Or open **MT5 Connection** (`http://127.0.0.1:8000/?page=mt5`) in the dashboard and connect interactively.

Once connected, any trade executed in Demo mode on Windows immediately mirrors in your mobile MT5 app logged into the same account.

---

## CLI Entrypoints

```powershell
cd e:\forex\quant_ai

# Verify MetaTrader 5 terminal & account connection
.\.venv\Scripts\python.exe -m quant_ai.main --check-mt5

# Run multi-pair / multi-timeframe candlestick pattern scanner
.\.venv\Scripts\python.exe -m quant_ai.main --scan-candles

# Execute a single analysis + risk + verified demo execution cycle
.\.venv\Scripts\python.exe -m quant_ai.main --run-demo-cycle

# Start continuous automated DEMO loop (default 60s interval)
.\.venv\Scripts\python.exe -m quant_ai.main --demo-loop --interval-seconds 60

# Start FastAPI backend + built React dashboard on 127.0.0.1:8000
.\.venv\Scripts\python.exe -m quant_ai.main --serve-api
```

---

## Running Tests

Run the full automated test suite across MT5 integration, 39 candlestick patterns, indicators, SMC/market intelligence, risk governance, strategies/backtesting, execution lifecycle, AI/Monte Carlo, and FastAPI endpoints:

```powershell
cd e:\forex\quant_ai
.\.venv\Scripts\pytest.exe -v
```

---

## Docker Services (API, PostgreSQL & Redis)

For containerized backend + PostgreSQL + Redis deployment, see [`DEPLOYMENT.md`](DEPLOYMENT.md) and [`docker-compose.yml`](docker-compose.yml):

```powershell
cd e:\forex\quant_ai
docker compose up -d --build
```

*(Note: MetaTrader 5 `terminal64.exe` execution must still run natively on a Windows host because MetaQuotes' Python IPC bridge does not support Linux containers.)*

---

## Risk & Accuracy Disclaimer

- QUANT AI does **not** guarantee trading profits or fixed win-rate accuracy. Historical or synthetic backtests are never a guarantee of future broker performance.
- Real-world profitability depends on broker spreads, slippage, swap rates, latency, market regime shifts, and disciplined Demo forward-testing before risking capital.
- Live capital execution remains disabled by default and requires three explicit opt-in configuration safeguards (`QUANT_AI_TRADING_MODE=LIVE_AUTO`, `QUANT_AI_LIVE_TRADING_ENABLED=true`, `QUANT_AI_LIVE_TRADING_CONFIRMATION=I_UNDERSTAND_LIVE_TRADING_RISK`). See [`DEPLOYMENT.md`](DEPLOYMENT.md) for the complete pre-live verification checklist.

