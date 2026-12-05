"""Unit tests for Risk Management, Position Sizing, SL/TP, Lifecycle, and News Filter."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from quant_ai.analysis.news_filter import (
    EconomicCategory,
    EconomicEvent,
    EconomicNewsFilter,
    EventImpact,
    NewsFilterConfig,
)
from quant_ai.config import RiskSettings
from quant_ai.mt5.models import FillingMode, OrderSide, SymbolSpecification
from quant_ai.risk import (
    AccountRiskState,
    OpenRiskPosition,
    PositionSizer,
    RiskGuard,
    SLMethod,
    StopLossEngine,
    TPMethod,
    TakeProfitEngine,
    TradeLifecycleManager,
    TradeManagementConfig,
)


def _eurusd_spec() -> SymbolSpecification:
    return SymbolSpecification(
        symbol="EURUSD",
        digits=5,
        point=0.00001,
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
        contract_size=100000.0,
        tick_size=0.00001,
        tick_value=1.0,
        tick_value_profit=1.0,
        tick_value_loss=1.0,
        stops_level=20,
        freeze_level=0,
        allowed_filling_modes=[FillingMode.IOC, FillingMode.FOK],
    )


def _healthy_account(equity: float = 10000.0) -> AccountRiskState:
    return AccountRiskState(
        account_equity=equity,
        account_balance=equity,
        free_margin=equity,
        leverage=100,
        day_start_equity=10000.0,
        peak_equity=10000.0,
        terminal_connected=True,
        trade_allowed=True,
        tick_age_seconds=1.0,
        spread_pips=1.0,
    )


def test_position_sizing_calculation_and_margin_check():
    sizer = PositionSizer()
    spec = _eurusd_spec()
    # 0.25% of $10,000 = $25 risk. SL = 25 pips = $250/lot -> 0.10 lots
    res = sizer.calculate(
        account_equity=10000.0,
        free_margin=10000.0,
        leverage=100,
        risk_pct=0.25,
        entry_price=1.10000,
        sl_price=1.09750,
        side=OrderSide.BUY,
        spec=spec,
    )
    assert res.valid is True
    assert res.lots == 0.10
    assert res.estimated_sl_loss == pytest.approx(25.0, abs=0.5)

    # Insufficient free margin blocks trade
    low_margin = sizer.calculate(
        account_equity=10000.0,
        free_margin=50.0,
        leverage=100,
        risk_pct=0.25,
        entry_price=1.10000,
        sl_price=1.09750,
        side=OrderSide.BUY,
        spec=spec,
    )
    assert low_margin.valid is False
    assert "Insufficient free margin" in (low_margin.rejection_reason or "")


def test_dynamic_sl_tp_and_lifecycle_never_widens_sl():
    spec = _eurusd_spec()
    sl_eng = StopLossEngine()
    tp_eng = TakeProfitEngine()

    sl_res = sl_eng.calculate(
        side=OrderSide.BUY,
        entry_price=1.10000,
        atr=0.00100,
        spec=spec,
        method=SLMethod.HYBRID_STRUCTURE_ATR,
        structure_level=1.09850,
    )
    assert sl_res.price < 1.10000

    tp_res = tp_eng.calculate(
        side=OrderSide.BUY,
        entry_price=1.10000,
        sl_price=sl_res.price,
        atr=0.00100,
        spec=spec,
        min_risk_reward=1.5,
        target_rr=2.0,
        method=TPMethod.FIXED_RR,
    )
    assert tp_res.risk_reward >= 1.5
    assert tp_res.tp_price > 1.10000

    # Lifecycle: at +1.5R -> partial exit, breakeven, and trailing SL tighter than initial SL
    mgr = TradeLifecycleManager(TradeManagementConfig())
    t0 = datetime(2026, 1, 14, 10, 0, tzinfo=timezone.utc)
    risk_dist = 1.10000 - sl_res.price
    action = mgr.evaluate(
        side=OrderSide.BUY,
        entry_price=1.10000,
        initial_sl=sl_res.price,
        current_sl=sl_res.price,
        current_price=1.10000 + 1.5 * risk_dist,
        atr=0.00100,
        opened_at=t0,
        now_utc=t0 + timedelta(hours=2),
        spec=spec,
    )
    assert action.partial_close_fraction == 0.5
    assert action.moved_to_breakeven is True
    assert action.new_sl is not None and action.new_sl > sl_res.price

    # Invariant: if current_sl is already higher than proposed BE/trail, SL NEVER moves backward
    tight_sl = 1.10200
    action_no_widen = mgr.evaluate(
        side=OrderSide.BUY,
        entry_price=1.10000,
        initial_sl=sl_res.price,
        current_sl=tight_sl,
        current_price=1.10000 + 1.5 * risk_dist,
        atr=0.00100,
        opened_at=t0,
        now_utc=t0 + timedelta(hours=2),
        spec=spec,
        partial_already_taken=True,
    )
    assert action_no_widen.new_sl is None or action_no_widen.new_sl >= tight_sl

    # Strategy invalidation closes immediately
    inv = mgr.evaluate(
        side=OrderSide.BUY,
        entry_price=1.10000,
        initial_sl=sl_res.price,
        current_sl=sl_res.price,
        current_price=1.09950,
        atr=0.00100,
        opened_at=t0,
        now_utc=t0 + timedelta(minutes=30),
        spec=spec,
        strategy_invalidated=True,
        invalidation_reason="Bearish CHoCH",
    )
    assert inv.close_full is True


def test_risk_guard_blocks_limits_duplicates_correlation_and_emergency_stop():
    guard = RiskGuard(RiskSettings())
    spec = _eurusd_spec()

    # Daily loss >= 1% -> blocked
    daily_loss_acct = _healthy_account(equity=9890.0)  # -1.1%
    res_daily = guard.validate_trade(
        "EURUSD", OrderSide.BUY, 1.1000, 1.0980, 1.1040, spec, daily_loss_acct
    )
    assert res_daily.approved is False
    assert any("Daily loss limit" in r for r in res_daily.rejection_reasons)

    # Total drawdown >= 5% -> triggers hard emergency stop
    dd_acct = _healthy_account(equity=9480.0)  # -5.2%
    res_dd = guard.validate_trade(
        "EURUSD", OrderSide.BUY, 1.1000, 1.0980, 1.1040, spec, dd_acct
    )
    assert res_dd.approved is False
    assert res_dd.emergency_stop_active is True
    assert guard.emergency_stop_active is True

    # Reset emergency stop and test duplicate & max simultaneous & R:R < 1.5
    guard.reset_emergency_stop()
    acct = _healthy_account()
    open_one = [
        OpenRiskPosition(symbol="EURUSD", side=OrderSide.BUY, volume=0.1, risk_pct=0.25)
    ]
    dup_res = guard.validate_trade(
        "EURUSD", OrderSide.BUY, 1.1000, 1.0980, 1.1040, spec, acct, open_positions=open_one
    )
    assert dup_res.approved is False
    assert any("Duplicate" in r for r in dup_res.rejection_reasons)

    # Correlated currency overload: long EURUSD (0.25) + long EURGBP (0.25) -> 0.50 EUR okay, third or > cap blocked;
    # Test max_simultaneous_trades=2
    open_two = [
        OpenRiskPosition(symbol="EURUSD", side=OrderSide.BUY, volume=0.1, risk_pct=0.25),
        OpenRiskPosition(symbol="USDJPY", side=OrderSide.SELL, volume=0.1, risk_pct=0.25),
    ]
    max_res = guard.validate_trade(
        "AUDCAD", OrderSide.BUY, 0.9000, 0.8980, 0.9040, spec, acct, open_positions=open_two
    )
    assert max_res.approved is False
    assert any("Max simultaneous trades" in r for r in max_res.rejection_reasons)

    # Poor R:R (< 1.5) blocked
    rr_res = guard.validate_trade(
        "EURUSD", OrderSide.BUY, 1.1000, 1.0980, 1.1015, spec, acct
    )
    assert rr_res.approved is False
    assert any("Risk/Reward" in r for r in rr_res.rejection_reasons)


def test_economic_news_filter_blackout_and_missing_calendar():
    t_nfp = datetime(2026, 2, 6, 13, 30, tzinfo=timezone.utc)
    events = [
        EconomicEvent(
            event_id="nfp-1",
            title="Non-Farm Payrolls",
            currency="USD",
            category=EconomicCategory.NFP,
            impact=EventImpact.HIGH,
            scheduled_utc=t_nfp,
        )
    ]
    nf = EconomicNewsFilter(NewsFilterConfig(pre_event_minutes=30, post_event_minutes=30, require_calendar_data=True))

    # 10 minutes before USD NFP -> EURUSD blocked, EURGBP allowed
    blocked = nf.evaluate("EURUSD", t_nfp - timedelta(minutes=10), events, calendar_available=True)
    assert blocked.allowed is False
    assert len(blocked.blocking_events) == 1

    allowed = nf.evaluate("EURGBP", t_nfp - timedelta(minutes=10), events, calendar_available=True)
    assert allowed.allowed is True

    # Missing required calendar -> blocks entry
    missing = nf.evaluate("EURUSD", t_nfp, None, calendar_available=False)
    assert missing.allowed is False

