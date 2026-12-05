# QUANT AI — Deployment & Operations Guide

> **Safety Notice**: QUANT AI defaults to `DEMO_AUTO` mode with `QUANT_AI_LIVE_TRADING_ENABLED=false`. Never enable live capital execution until you have completed extended demo forward-testing, verified broker execution constraints, and confirmed risk limits.

---

## 1. Windows 11 Local Development Setup

### Prerequisites
- Windows 11 (x64)
- MetaTrader 5 desktop terminal (`terminal64.exe`) logged into a **Broker Demo Account** with **Algo Trading** enabled (`Tools -> Options -> Expert Advisors -> Allow algorithmic trading`)
- Python 3.11+ (configured in `e:\forex\quant_ai\.venv`)
- Node.js 20+ (only needed when modifying `frontend/`)

### Environment Configuration
1. Copy the template:
   ```powershell
   cd e:\forex\quant_ai
   Copy-Item .env.example .env
   ```
2. Edit `.env` with your MT5 demo credentials (never commit `.env` or hardcode passwords):
   ```dotenv
   QUANT_AI_TRADING_MODE=DEMO_AUTO
   QUANT_AI_LIVE_TRADING_ENABLED=false
   MT5_TERMINAL_PATH=C:\Program Files\MetaTrader 5\terminal64.exe
   MT5_LOGIN=YOUR_DEMO_LOGIN
   MT5_PASSWORD=YOUR_DEMO_PASSWORD
   MT5_SERVER=MetaQuotes-Demo
   ```
3. Verify MT5 Demo Connectivity:
   ```powershell
   .\.venv\Scripts\python.exe -m quant_ai.main --check-mt5
   ```

---

## 2. Database Migrations (SQLite / PostgreSQL)

For local development, SQLite (`sqlite:///./data/quant_ai.db`) is enabled by default.
To run Alembic migrations against SQLite or PostgreSQL (`QUANT_AI_DATABASE_URL`):
```powershell
cd e:\forex\quant_ai
.\.venv\Scripts\alembic.exe upgrade head
```

---

## 3. Running QUANT AI

### A. Web Dashboard + FastAPI Backend + WebSockets
```powershell
cd e:\forex\quant_ai
.\.venv\Scripts\python.exe -m quant_ai.main --serve-api
```
Open `http://127.0.0.1:8000` in your browser.

For frontend UI development with hot reload:
```powershell
cd e:\forex\quant_ai\frontend
npm run dev
```

### B. Automated MT5 Demo Bot
Run a single verification cycle:
```powershell
.\.venv\Scripts\python.exe -m quant_ai.main --run-demo-cycle
```
Run continuous DEMO monitoring & execution loop (60-second interval):
```powershell
.\.venv\Scripts\python.exe -m quant_ai.main --demo-loop --interval-seconds 60
```

---

## 4. Continuous Operation on a Windows VPS

Because the official `MetaTrader5` Python IPC bridge requires the Windows MT5 desktop terminal running on the same Windows host:
1. Provision a Windows Server / Windows 11 VPS near your broker's trade server.
2. Install MetaTrader 5 (`terminal64.exe`) and log into your Demo account (enable *Save password* and *Allow algorithmic trading*).
3. Clone/deploy `quant_ai/`, create `.venv`, install `requirements.txt`, and run `alembic upgrade head`.
4. Register two supervised Windows services (via **NSSM** or **Windows Task Scheduler** at startup, restarting on failure):
   - Service 1: `terminal64.exe /portable`
   - Service 2: `quant_ai\.venv\Scripts\python.exe -m quant_ai.main --serve-api`
   - Service 3: `quant_ai\.venv\Scripts\python.exe -m quant_ai.main --demo-loop --interval-seconds 60`
5. Configure Telegram notifications (`TELEGRAM_ENABLED=true`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`) for instant alerts on disconnections, executions, SL modifications, risk limits, and emergency shutdowns.

---

## 5. Docker Services (PostgreSQL, Redis & API)

PostgreSQL, Redis, and the FastAPI + built React dashboard can run via Docker Compose (`quant_ai/docker-compose.yml`):
```powershell
docker compose up -d --build
```
*(Keep MT5 Demo execution running natively on the Windows host pointing `QUANT_AI_DATABASE_URL` to the PostgreSQL container.)*

---

## 6. Live Trading Authorization Checklist (Disabled by Default)

Live trading is locked behind **three independent safeguards**:
1. `QUANT_AI_TRADING_MODE=LIVE_AUTO`
2. `QUANT_AI_LIVE_TRADING_ENABLED=true`
3. `QUANT_AI_LIVE_TRADING_CONFIRMATION=I_UNDERSTAND_LIVE_TRADING_RISK`

Before ever enabling live execution:
- Verify all unit and integration tests pass (`pytest -v`).
- Confirm positive out-of-sample walk-forward & Monte Carlo results on real broker history after full transaction costs.
- Run at least 2–4 weeks of clean unattended **Demo** operation with reconciled trade journal logs.
- Verify emergency stop and daily/total drawdown limits function as expected.

