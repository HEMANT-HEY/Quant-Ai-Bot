"""Phase 1 unit tests for configuration safety and MT5 connector/account/executor."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from quant_ai.config import AppSettings, MT5Settings, RiskSettings, Timeframe, TradingMode
from quant_ai.logging_config import redact_secrets
from quant_ai.mt5.account import AccountService
from quant_ai.mt5.connector import MT5ConnectionError, MT5Connector
from quant_ai.mt5.executor import MT5Executor, round_volume_down
from quant_ai.mt5.market_data import MarketDataService, parse_allowed_filling_modes
from quant_ai.mt5.models import AccountTradeMode, FillingMode, OrderSide
from quant_ai.mt5.positions import LocalTradeRecord, PositionService


class FakeMT5Backend:
    """Deterministic in-memory MT5 backend for testing Phase 1 edge cases."""

    def __init__(self) -> None:
        self.initialized = False
        self.terminal_connected = True
        self.trade_allowed = True
        self.account_trade_mode = 0  # 0=DEMO, 2=REAL
        self.login_id = 12345678
        self.server = "MetaQuotes-Demo"
        self.fail_initialize = False
        self.fail_login = False
        self.order_send_returns_none = False
        self.order_send_retcode = 10009
        self.order_check_retcode = 0
        self.positions: list[SimpleNamespace] = []
        self.orders: list[SimpleNamespace] = []
        self.last_error_tuple = (0, "Success")
        self.submitted_requests: list[dict] = []

    def initialize(self, **kwargs) -> bool:
        if self.fail_initialize:
            self.last_error_tuple = (-10003, "IPC initialize failed")
            return False
        self.initialized = True
        return True

    def login(self, **kwargs) -> bool:
        if self.fail_login:
            self.last_error_tuple = (-6, "Authorization failed")
            return False
        self.login_id = kwargs.get("login", self.login_id)
        self.server = kwargs.get("server", self.server)
        return True

    def shutdown(self) -> None:
        self.initialized = False

    def last_error(self) -> tuple[int, str]:
        return self.last_error_tuple

    def terminal_info(self):
        if not self.initialized:
            return None
        return SimpleNamespace(
            connected=self.terminal_connected,
            trade_allowed=self.trade_allowed,
            build=4620,
            company="MetaQuotes Ltd.",
            path="C:/Program Files/MetaTrader 5",
        )

    def account_info(self):
        if not self.initialized:
            return None
        return SimpleNamespace(
            login=self.login_id,
            name="QUANT AI Demo",
            server=self.server,
            currency="USD",
            leverage=100,
            balance=10000.0,
            equity=10000.0,
            margin=0.0,
            margin_free=10000.0,
            margin_level=0.0,
            profit=0.0,
            trade_allowed=True,
            trade_expert=True,
            trade_mode=self.account_trade_mode,
        )

    def symbol_select(self, symbol: str, enable: bool = True) -> bool:
        return symbol in {"EURUSD", "GBPUSD", "USDJPY"}

    def symbol_info(self, symbol: str):
        if symbol not in {"EURUSD", "GBPUSD", "USDJPY"}:
            return None
        return SimpleNamespace(
            name=symbol,
            description=f"{symbol} spot",
            digits=5,
            point=0.00001,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
            trade_contract_size=100000.0,
            trade_tick_size=0.00001,
            trade_tick_value=1.0,
            trade_tick_value_profit=1.0,
            trade_tick_value_loss=1.0,
            trade_stops_level=20,
            trade_freeze_level=0,
            spread=12,
            spread_float=True,
            trade_mode=4,
            filling_mode=3,  # FOK | IOC
            visible=True,
            currency_base=symbol[:3],
            currency_profit=symbol[3:],
            currency_margin=symbol[:3],
        )

    def symbol_info_tick(self, symbol: str):
        now_ts = int(datetime.now(timezone.utc).timestamp())
        return SimpleNamespace(
            bid=1.10000,
            ask=1.10012,
            last=1.10006,
            volume_real=10.0,
            time=now_ts,
        )

    def copy_rates_from_pos(self, symbol: str, timeframe: int, start_pos: int, count: int):
        base = 1700000000
        return [
            {
                "time": base + i * 300,
                "open": 1.1000 + i * 0.0001,
                "high": 1.1005 + i * 0.0001,
                "low": 1.0995 + i * 0.0001,
                "close": 1.1002 + i * 0.0001,
                "tick_volume": 100 + i,
                "spread": 12,
                "real_volume": 0,
            }
            for i in range(count)
        ]

    def copy_rates_range(self, symbol: str, timeframe: int, date_from, date_to):
        return self.copy_rates_from_pos(symbol, timeframe, 1, 5)

    def copy_ticks_from(self, symbol: str, date_from, count: int, flags: int):
        return []

    def positions_get(self, **kwargs):
        symbol = kwargs.get("symbol")
        if symbol:
            return [p for p in self.positions if p.symbol == symbol]
        return list(self.positions)

    def orders_get(self, **kwargs):
        return list(self.orders)

    def order_check(self, request: dict):
        return SimpleNamespace(
            retcode=self.order_check_retcode,
            comment="Done" if self.order_check_retcode == 0 else "Invalid request",
            balance=10000.0,
            equity=10000.0,
            margin=110.0,
            margin_free=9890.0,
            margin_level=9090.9,
        )

    def order_calc_profit(self, action: int, symbol: str, volume: float, price_open: float, price_close: float):
        return (price_close - price_open) * volume * 100000.0

    def order_send(self, request: dict):
        self.submitted_requests.append(request)
        if self.order_send_returns_none:
            self.last_error_tuple = (-2, "Network timeout")
            return None
        if self.order_send_retcode != 10009:
            return SimpleNamespace(
                retcode=self.order_send_retcode,
                comment="Rejected by broker",
                order=0,
                deal=0,
                price=0.0,
                volume=0.0,
            )
        if request["action"] == 1 and "position" not in request:
            ticket = 9001 + len(self.positions)
            self.positions.append(
                SimpleNamespace(
                    ticket=ticket,
                    symbol=request["symbol"],
                    type=request["type"],
                    volume=request["volume"],
                    price_open=request["price"],
                    price_current=request["price"],
                    sl=request["sl"],
                    tp=request["tp"],
                    profit=0.0,
                    swap=0.0,
                    commission=0.0,
                    magic=request["magic"],
                    comment=request["comment"],
                    time=int(datetime.now(timezone.utc).timestamp()),
                )
            )
            return SimpleNamespace(
                retcode=10009,
                comment="Request executed",
                order=ticket,
                deal=ticket + 100,
                price=request["price"],
                volume=request["volume"],
            )
        if request["action"] == 6:
            for p in self.positions:
                if p.ticket == request["position"]:
                    p.sl = request["sl"]
                    p.tp = request["tp"]
            return SimpleNamespace(retcode=10009, comment="SLTP updated")
        if request["action"] == 1 and "position" in request:
            updated = []
            for p in self.positions:
                if p.ticket == request["position"]:
                    rem = round(p.volume - request["volume"], 8)
                    if rem > 1e-6:
                        p.volume = rem
                        updated.append(p)
                else:
                    updated.append(p)
            self.positions = updated
            return SimpleNamespace(
                retcode=10009,
                comment="Closed",
                order=8888,
                deal=8889,
                price=request["price"],
                volume=request["volume"],
            )
        return None


def test_default_config_enforces_demo_and_no_gambling():
    settings = AppSettings()
    assert settings.trading_mode == TradingMode.DEMO_AUTO
    assert settings.live_trading_enabled is False
    assert settings.risk.martingale_enabled is False
    assert settings.risk.grid_recovery_enabled is False
    assert settings.risk.risk_per_trade_pct == 0.25


def test_live_mode_blocked_without_explicit_confirmation():
    with pytest.raises(ValueError, match="LIVE_AUTO mode is blocked"):
        AppSettings(trading_mode=TradingMode.LIVE_AUTO, live_trading_enabled=False)

    with pytest.raises(ValueError, match="explicit confirmation string"):
        AppSettings(
            trading_mode=TradingMode.LIVE_AUTO,
            live_trading_enabled=True,
            live_trading_confirmation="YES",
        )


def test_secret_redaction_masks_passwords_and_tokens():
    masked = redact_secrets("password=SuperSecret123 token:abc999")
    assert "SuperSecret123" not in masked
    assert "abc999" not in masked
    assert "***REDACTED***" in masked


def test_connector_connect_reconnect_and_disconnection():
    backend = FakeMT5Backend()
    mt5_cfg = MT5Settings(
        login=12345678,
        password=SecretStr("demo-pass"),
        server="MetaQuotes-Demo",
    )
    connector = MT5Connector(mt5_cfg, backend=backend)

    health = connector.connect()
    assert health.connected is True
    assert health.terminal_connected is True

    # Simulate sudden disconnection -> ensure_connected recovers cleanly
    backend.terminal_connected = False
    backend.fail_initialize = False

    def _restore_on_init(**kwargs):
        backend.initialized = True
        backend.terminal_connected = True
        return True

    backend.initialize = _restore_on_init  # type: ignore[method-assign]
    recovered = connector.ensure_connected()
    assert recovered.connected is True


def test_connector_raises_when_terminal_unavailable():
    backend = FakeMT5Backend()
    backend.fail_initialize = True
    connector = MT5Connector(MT5Settings(), backend=backend)
    with pytest.raises(MT5ConnectionError):
        connector.connect()


def test_account_service_blocks_real_account_in_demo_mode():
    backend = FakeMT5Backend()
    backend.account_trade_mode = 2  # REAL
    connector = MT5Connector(MT5Settings(), backend=backend)
    connector.connect()
    svc = AccountService(connector)

    snap = svc.get_account_snapshot()
    assert snap.trade_mode == AccountTradeMode.REAL
    assert snap.is_demo is False

    with pytest.raises(PermissionError, match="LIVE/REAL account"):
        svc.verify_trading_mode_alignment(TradingMode.DEMO_AUTO, live_trading_enabled=False)


def test_market_data_specs_ticks_and_candles():
    backend = FakeMT5Backend()
    connector = MT5Connector(MT5Settings(), backend=backend)
    connector.connect()
    mds = MarketDataService(connector)

    spec = mds.get_symbol_specification("EURUSD")
    assert spec.volume_min == 0.01
    assert spec.stops_level == 20
    assert FillingMode.FOK in spec.allowed_filling_modes
    assert FillingMode.IOC in spec.allowed_filling_modes

    tick = mds.get_tick("EURUSD")
    assert tick.bid == 1.10000
    assert tick.ask == 1.10012
    assert tick.spread_pips == pytest.approx(1.2, abs=0.01)

    df = mds.get_ohlc_candles("EURUSD", Timeframe.M15, count=10, completed_only=True)
    assert len(df) == 10
    assert list(df.columns)[:5] == ["time", "open", "high", "low", "close"]

    assert parse_allowed_filling_modes(0) == [FillingMode.RETURN]


def test_executor_places_modifies_reconciles_and_closes_order():
    backend = FakeMT5Backend()
    connector = MT5Connector(MT5Settings(), backend=backend)
    connector.connect()
    mds = MarketDataService(connector)
    pos_svc = PositionService(connector)
    executor = MT5Executor(connector, mds, pos_svc, magic_number=20261205)

    # Reject missing SL
    with pytest.raises(ValueError, match="without a valid stop-loss"):
        executor.place_market_order("EURUSD", OrderSide.BUY, 0.10, sl=0.0, tp=1.1050)

    # Reject SL violating stops_level (20 points = 0.00020)
    with pytest.raises(ValueError, match="stops_level"):
        executor.place_market_order("EURUSD", OrderSide.BUY, 0.10, sl=1.10005, tp=1.1050)

    # Valid BUY order
    res = executor.place_market_order(
        "EURUSD", OrderSide.BUY, 0.105, sl=1.0980, tp=1.1040, client_order_id="cid-001"
    )
    assert res.success is True
    assert res.reconciled is True
    assert res.volume == 0.10  # rounded down to volume_step 0.01
    assert res.position_ticket == 9001

    # Idempotent duplicate call must NOT send another order_send
    prev_requests = len(backend.submitted_requests)
    dup = executor.place_market_order(
        "EURUSD", OrderSide.BUY, 0.10, sl=1.0980, tp=1.1040, client_order_id="cid-001"
    )
    assert dup.success is True
    assert dup.position_ticket == 9001
    assert len(backend.submitted_requests) == prev_requests

    # Reconcile local record with live MT5
    reconcile = pos_svc.reconcile(
        [
            LocalTradeRecord(
                client_order_id="cid-001",
                position_ticket=9001,
                symbol="EURUSD",
                side=OrderSide.BUY,
                volume=0.10,
                sl=1.0980,
                tp=1.1040,
                magic=20261205,
            )
        ],
        magic=20261205,
    )
    assert reconcile.is_clean is True

    # Modify SL/TP
    mod = executor.modify_position_sl_tp(9001, new_sl=1.0990, new_tp=1.1060)
    assert mod.success is True

    # Close position
    closed = executor.close_position(9001, reason="take_profit")
    assert closed.success is True
    assert pos_svc.get_open_positions(magic=20261205) == []


def test_executor_handles_uncertain_order_send_none():
    backend = FakeMT5Backend()
    backend.order_send_returns_none = True
    connector = MT5Connector(MT5Settings(), backend=backend)
    connector.connect()
    mds = MarketDataService(connector)
    pos_svc = PositionService(connector)
    executor = MT5Executor(connector, mds, pos_svc)

    res = executor.place_market_order("EURUSD", OrderSide.BUY, 0.10, sl=1.0980, tp=1.1040)
    assert res.success is False
    assert res.uncertain is True
    assert res.reconciled is False


def test_round_volume_down_bounds():
    backend = FakeMT5Backend()
    connector = MT5Connector(MT5Settings(), backend=backend)
    connector.connect()
    spec = MarketDataService(connector).get_symbol_specification("EURUSD")

    assert round_volume_down(0.005, spec) == 0.0
    assert round_volume_down(0.129, spec) == 0.12
    assert round_volume_down(500.0, spec) == 100.0

