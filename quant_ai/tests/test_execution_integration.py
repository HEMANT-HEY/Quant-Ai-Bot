"""End-to-end integration tests for DemoOrderManager, OrderValidator, Reconciliation & DB Audit."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from quant_ai.config import AppSettings, MT5Settings, RiskSettings, Timeframe, TradingMode
from quant_ai.database import TradeJournalRepository
from quant_ai.execution import DemoOrderManager
from quant_ai.mt5.connector import MT5Connector
from quant_ai.tests.test_mt5_phase1 import FakeMT5Backend
from quant_ai.tests.test_strategies_backtest import _build_multi_tf_trend_data


class RealisticDemoMT5Backend(FakeMT5Backend):
    """Extends FakeMT5Backend with full multi-timeframe rates & live price updates."""

    def __init__(self, bullish: bool = True) -> None:
        super().__init__()
        self.t0 = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
        self.tf_data = _build_multi_tf_trend_data(self.t0, m15_bars=320, bullish=bullish)
        self.tf_map = {
            16388: Timeframe.H4,
            16385: Timeframe.H1,
            15: Timeframe.M15,
            5: Timeframe.M5,
        }
        # Also match MetaTrader5 module integer constants if imported
        try:
            import MetaTrader5 as mt5  # type: ignore

            self.tf_map = {
                int(mt5.TIMEFRAME_H4): Timeframe.H4,
                int(mt5.TIMEFRAME_H1): Timeframe.H1,
                int(mt5.TIMEFRAME_M15): Timeframe.M15,
                int(mt5.TIMEFRAME_M5): Timeframe.M5,
            }
        except ImportError:
            pass

        last_m15 = self.tf_data[Timeframe.M15].iloc[-1]
        self.current_bid = float(last_m15["close"])
        self.current_ask = round(self.current_bid + 0.00011, 5)
        self.current_tick_time = datetime.now(timezone.utc)

    def symbol_info_tick(self, symbol: str):
        return SimpleNamespace(
            bid=self.current_bid,
            ask=self.current_ask,
            last=self.current_bid,
            volume_real=10.0,
            time=int(self.current_tick_time.timestamp()),
        )

    def copy_rates_from_pos(self, symbol: str, timeframe: int, start_pos: int, count: int):
        tf = self.tf_map.get(timeframe, Timeframe.M15)
        df = self.tf_data[tf].tail(count)
        records = []
        for _, r in df.iterrows():
            records.append(
                {
                    "time": int(r["time"].timestamp()),
                    "open": float(r["open"]),
                    "high": float(r["high"]),
                    "low": float(r["low"]),
                    "close": float(r["close"]),
                    "tick_volume": int(r["tick_volume"]),
                    "spread": int(r["spread"]),
                    "real_volume": 0,
                }
            )
        return records

    def order_send(self, request: dict):
        res = super().order_send(request)
        # Support partial closing volume in FakeMT5Backend
        if res is not None and request.get("action") == 1 and "position" in request:
            # super() removed full position; no-op if full close
            pass
        return res


def test_demo_order_manager_end_to_end_cycle_monitoring_reconciliation_and_shutdown(monkeypatch):
    # Ensure `now_utc` inside run_cycle aligns with the active market hours of the fixture
    backend = RealisticDemoMT5Backend(bullish=True)
    last_bar_close = backend.tf_data[Timeframe.M15]["time"].iloc[-1].to_pydatetime() + timedelta(minutes=15)
    backend.current_tick_time = last_bar_close

    class _FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return last_bar_close if tz else last_bar_close.replace(tzinfo=None)

    monkeypatch.setattr("quant_ai.execution.order_manager.datetime", _FrozenDatetime)

    settings = AppSettings(
        trading_mode=TradingMode.DEMO_AUTO,
        live_trading_enabled=False,
        symbols=["EURUSD"],
        risk=RiskSettings(risk_per_trade_pct=0.25, min_risk_reward=1.5),
    )
    connector = MT5Connector(MT5Settings(login=12345678, server="MetaQuotes-Demo"), backend=backend)
    connector.connect()

    journal = TradeJournalRepository("sqlite:///:memory:")
    manager = DemoOrderManager(settings=settings, connector=connector, journal=journal)

    # 1. Run Cycle 1 -> validates, places BUY order on DEMO, reconciles, logs to DB
    report1 = manager.run_cycle()
    assert report1.account_mode == "DEMO"
    assert report1.reconciled_clean is True
    assert len(report1.symbol_outcomes) == 1
    outcome1 = report1.symbol_outcomes[0]
    assert outcome1.decision_action == "BUY"
    assert outcome1.executed is True
    assert outcome1.execution_result is not None
    assert outcome1.execution_result.reconciled is True
    assert outcome1.execution_result.position_ticket == 9001

    open_db = journal.get_open_trades()
    assert len(open_db) == 1
    trade = open_db[0]
    assert trade.status == "OPEN"
    assert trade.position_ticket == 9001

    # 2. Run Cycle 2 immediately -> duplicate position prevented!
    report2 = manager.run_cycle()
    assert report2.symbol_outcomes[0].executed is False
    assert len(backend.positions) == 1

    # 3. Advance price to +1.5R -> position monitoring triggers SL breakeven/trailing update
    risk_dist = abs(trade.entry_price - trade.initial_sl)
    backend.positions[0].price_current = trade.entry_price + 1.5 * risk_dist
    backend.positions[0].profit = 37.5
    actions = manager.monitor_open_positions(now_utc=last_bar_close + timedelta(minutes=30))
    assert any("BREAKEVEN" in a or "TRAILING_SL" in a or "Partial close" in a for a in actions)

    # 4. Simulate terminal disconnect + safe reconnection
    backend.terminal_connected = False

    def _restore_init(**kwargs):
        backend.initialized = True
        backend.terminal_connected = True
        return True

    backend.initialize = _restore_init  # type: ignore[method-assign]
    report3 = manager.run_cycle()
    assert report3.account_mode == "DEMO"

    # 5. Simulate external TP hit (position disappears from MT5) -> reconciliation marks CLOSED
    backend.positions.clear()
    sync_rep = manager.reconciler.sync()
    assert len(sync_rep.missing_in_mt5) == 1
    assert journal.get_open_trades() == []
    all_trades = journal.get_all_trades()
    assert all_trades[0].status == "CLOSED"

    # 6. Emergency shutdown halts all subsequent cycles
    manager.emergency_shutdown("Daily test emergency stop", close_open_positions=True)
    report4 = manager.run_cycle()
    assert report4.emergency_stop_active is True
    assert report4.symbol_outcomes == []

    # Print real audit log & cycle report for verification
    audits = journal.get_audit_logs(limit=20)
    assert any(a.event_type == "ORDER_EXECUTED" for a in audits)
    assert any(a.event_type == "EMERGENCY_SHUTDOWN" for a in audits)
    print("\n--- DEMO CYCLE REPORT ---")
    print(report1.model_dump_json(indent=2))
    print("--- AUDIT TRAIL (latest -> oldest) ---")
    for a in reversed(audits):
        print(f"[{a.severity}] {a.event_type} | {a.symbol or '-'} | {a.message}")


def test_demo_order_manager_refuses_live_account_and_live_mode():
    settings_live = AppSettings(
        trading_mode=TradingMode.LIVE_AUTO,
        live_trading_enabled=True,
        live_trading_confirmation="I_UNDERSTAND_LIVE_TRADING_RISK",
    )
    backend = RealisticDemoMT5Backend()
    connector = MT5Connector(MT5Settings(), backend=backend)
    connector.connect()

    with pytest.raises(PermissionError, match="LIVE_AUTO"):
        DemoOrderManager(settings=settings_live, connector=connector)

    # Even with DEMO_AUTO settings, if MT5 terminal is logged into a REAL account -> blocked!
    settings_demo = AppSettings(trading_mode=TradingMode.DEMO_AUTO)
    backend.account_trade_mode = 2  # REAL
    mgr = DemoOrderManager(
        settings=settings_demo,
        connector=connector,
        journal=TradeJournalRepository("sqlite:///:memory:"),
    )
    with pytest.raises(PermissionError, match="LIVE/REAL account"):
        mgr.run_cycle()

