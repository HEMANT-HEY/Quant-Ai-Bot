"""Automated tests for QUANT AI FastAPI REST endpoints and WebSocket stream."""

from __future__ import annotations

from fastapi.testclient import TestClient

from quant_ai.backend import QuantAIService, create_app
from quant_ai.config import AppSettings, TradingMode
from quant_ai.database import TradeJournalRepository
from quant_ai.tests.test_execution_integration import RealisticDemoMT5Backend


def test_backend_disconnected_state_never_fabricates_metrics(tmp_path):
    settings = AppSettings(
        trading_mode=TradingMode.DEMO_AUTO,
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
    )
    svc = QuantAIService(settings=settings, mt5_backend=None)
    client = TestClient(create_app(svc))

    r_ov = client.get("/api/overview")
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert ov["mt5_connected"] is False
    assert ov["account"] is None
    assert ov["win_rate_pct"] is None
    assert ov["profit_factor"] is None
    assert ov["open_trades_count"] == 0

    # Market chart and Open Positions require connected MT5 -> clean 503 error
    r_chart = client.get("/api/market/chart?symbol=EURUSD&timeframe=H1")
    assert r_chart.status_code == 503

    r_pos = client.get("/api/positions")
    assert r_pos.status_code == 503

    # Built React SPA index served when frontend/dist exists
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "QUANT AI" in r_root.text


def test_backend_all_dashboard_endpoints_and_websocket(tmp_path):
    settings = AppSettings(
        trading_mode=TradingMode.DEMO_AUTO,
        symbols=["EURUSD", "GBPUSD"],
        database_url=f"sqlite:///{(tmp_path / 'test_live.db').as_posix()}",
    )
    backend = RealisticDemoMT5Backend(bullish=True)
    svc = QuantAIService(
        settings=settings,
        mt5_backend=backend,
        journal=TradeJournalRepository(settings.database_url),
    )
    client = TestClient(create_app(svc))

    # Overview & MT5 status
    ov = client.get("/api/overview").json()
    assert ov["mt5_connected"] is True
    assert ov["account"]["login"] == 12345678
    assert ov["account"]["is_demo"] is True

    # Chart, Intelligence, SMC, Candlestick Scanner, Signals
    chart = client.get("/api/market/chart?symbol=EURUSD&timeframe=H1&count=80")
    assert chart.status_code == 200
    assert len(chart.json()["candles"]) > 10
    assert "ema_20" in chart.json()["overlays"]

    intel = client.get("/api/intelligence?symbol=EURUSD")
    assert intel.status_code == 200
    assert "market_regime" in intel.json()
    assert "no_trade_conditions" in intel.json()

    smc = client.get("/api/smc?symbol=EURUSD&timeframe=H1")
    assert smc.status_code == 200
    assert "order_blocks" in smc.json()

    scan = client.get("/api/candlesticks/scan?symbols=EURUSD&timeframes=M15,H1")
    assert scan.status_code == 200
    assert scan.json()["orders_generated"] == 0

    sigs = client.get("/api/signals?symbol=EURUSD")
    assert sigs.status_code == 200
    assert len(sigs.json()["decisions"]) == 1

    # Strategies & Risk & Emergency Stop
    strats = client.get("/api/strategies").json()
    assert len(strats) == 9
    toggled = client.put("/api/strategies/Range%20Trading", json={"enabled": False})
    assert toggled.status_code == 200
    assert next(s for s in toggled.json() if s["strategy_name"] == "Range Trading")["enabled"] is False

    risk_up = client.put("/api/risk", json={"risk_per_trade_pct": 0.2})
    assert risk_up.status_code == 200
    assert risk_up.json()["settings"]["risk_per_trade_pct"] == 0.2
    assert risk_up.json()["settings"]["martingale_enabled"] is False

    es = client.post("/api/emergency-stop", json={"reason": "API test stop", "close_positions": False})
    assert es.status_code == 200
    assert es.json()["emergency_stop_active"] is True

    es_reset = client.post("/api/emergency-stop/reset")
    assert es_reset.status_code == 200
    assert es_reset.json()["emergency_stop_active"] is False

    # Backtest runs strictly on connected MT5 history; synthetic fixture is rejected
    bt_rejected = client.post(
        "/api/backtest/run",
        json={
            "symbol": "EURUSD",
            "timeframe": "M15",
            "data_source": "SYNTHETIC_VALIDATION_FIXTURE",
            "bars": 200,
        },
    )
    assert bt_rejected.status_code == 400

    bt = client.post(
        "/api/backtest/run",
        json={
            "symbol": "EURUSD",
            "timeframe": "M15",
            "data_source": "MT5_BROKER_HISTORY",
            "bars": 200,
        },
    )
    assert bt.status_code == 200
    assert bt.json()["data_source"] == "MT5_BROKER_HISTORY"
    assert len(client.get("/api/backtest/reports").json()) == 1

    # AI Performance, Telegram, Logs, Trades, Positions
    ai = client.get("/api/ai/performance").json()
    assert ai["ml_inference_active"] is False

    tg = client.put("/api/telegram", json={"enabled": False, "chat_id": "12345"})
    assert tg.status_code == 200
    assert tg.json()["chat_id"] == "12345"

    logs = client.get("/api/logs").json()
    assert len(logs["audit_logs"]) >= 1

    assert client.get("/api/trades").status_code == 200
    assert client.get("/api/positions").status_code == 200

    # WebSocket real-time stream
    with client.websocket_connect("/ws/stream") as ws:
        hello = ws.receive_json()
        assert hello["event"] == "overview_snapshot"
        assert hello["data"]["mt5_connected"] is True
        ws.send_text("ping")
        pong = ws.receive_json()
        assert pong["event"] == "pong"


def test_autonomous_24x7_reconnect_and_demo_cycle(tmp_path):
    settings = AppSettings(
        trading_mode=TradingMode.DEMO_AUTO,
        symbols=["EURUSD"],
        auto_connect_mt5=True,
        auto_demo_loop=True,
        demo_loop_interval_seconds=60,
        database_url=f"sqlite:///{(tmp_path / 'test_24x7.db').as_posix()}",
    )
    backend = RealisticDemoMT5Backend(bullish=True)
    svc = QuantAIService(
        settings=settings,
        mt5_backend=backend,
        journal=TradeJournalRepository(settings.database_url),
    )

    # Simulate transient disconnect -> watchdog reconnects non-fatally
    svc.connector.disconnect()
    assert svc.connector.check_health().connected is False
    assert svc.ensure_mt5_connected_nonfatal() is True
    assert svc.connector.check_health().connected is True

    outcome = svc.run_autonomous_demo_cycle()
    assert svc.last_loop_run_utc is not None
    assert svc.last_loop_error is None
    assert outcome["mode"] == "DEMO_AUTO"

    with TestClient(create_app(svc)) as client:
        h = client.get("/api/health").json()
        assert h["auto_connect_mt5"] is True
        assert h["auto_demo_loop"] is True
        assert h["last_loop_run_utc"] is not None


