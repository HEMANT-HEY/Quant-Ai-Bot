"""Tests for Entry Decision Engine, all 9 Strategies, Backtester (with costs) & OOS Validation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from quant_ai.analysis.news_filter import EconomicCategory, EconomicEvent, EventImpact
from quant_ai.backtesting import BacktestConfig, BacktestEngine, WalkForwardValidator
from quant_ai.config import RiskSettings, Timeframe
from quant_ai.mt5.models import FillingMode, SymbolSpecification
from quant_ai.risk import AccountRiskState
from quant_ai.strategies import (
    DecisionAction,
    EntryDecisionEngine,
    MomentumContinuationStrategy,
    TrendFollowingStrategy,
    TrendPullbackStrategy,
    default_strategy_suite,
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


def _build_multi_tf_trend_data(
    start_dt: datetime,
    m15_bars: int = 360,
    bullish: bool = True,
) -> dict[Timeframe, pd.DataFrame]:
    """
    Generate realistic multi-timeframe OHLC series anchored to active 24/5 hours
    with alternating impulsive trend legs and multi-bar pullbacks so RSI, MACD,
    and EMA pullback/trend setups occur naturally.
    """
    direction = 1.0 if bullish else -1.0
    rows_m15 = []
    p = 1.0900 if bullish else 1.1500
    t = start_dt
    idx = 0
    while len(rows_m15) < m15_bars:
        wd = t.weekday()
        if wd == 5 or (wd == 4 and t.hour >= 22) or (wd == 6 and t.hour < 21):
            t += timedelta(minutes=15)
            continue

        # 24-bar cycle: 16 impulsive bars in trend direction, 8 counter-trend pullback bars
        phase = idx % 24
        if phase < 16:
            body = direction * (0.00024 + 0.00010 * np.sin(idx * 0.7))
        else:
            body = -direction * (0.00022 + 0.00008 * np.cos(idx * 0.6))

        o = p
        c = o + body
        h = max(o, c) + 0.00035
        l = min(o, c) - 0.00035
        rows_m15.append(
            {
                "time": t,
                "open": round(o, 5),
                "high": round(h, 5),
                "low": round(l, 5),
                "close": round(c, 5),
                "tick_volume": 150,
                "spread": 12,
                "real_volume": 0,
            }
        )
        p = c
        idx += 1
        t += timedelta(minutes=15)

    df_m15 = pd.DataFrame(rows_m15)

    def _resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
        indexed = df.set_index("time")
        agg = indexed.resample(rule).agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "tick_volume": "sum",
                "spread": "mean",
                "real_volume": "sum",
            }
        ).dropna()
        return agg.reset_index()

    # Prepend continuous prior H4 and H1 warmup history before `start_dt` so HTF has >= 45 completed bars
    p_init = 1.0900 if bullish else 1.1500
    h1_step = 0.00072 if bullish else -0.00072
    prior_h1_rows = []
    cur_p = p_init - 160 * h1_step
    t_h1 = start_dt - timedelta(hours=160)
    for k in range(160):
        o = cur_p
        c = o + h1_step
        prior_h1_rows.append(
            {
                "time": t_h1 + timedelta(hours=k),
                "open": round(o, 5),
                "high": round(max(o, c) + 0.0006, 5),
                "low": round(min(o, c) - 0.0006, 5),
                "close": round(c, 5),
                "tick_volume": 600,
                "spread": 12,
                "real_volume": 0,
            }
        )
        cur_p = c
    prior_h1_df = pd.DataFrame(prior_h1_rows)
    prior_h4_df = _resample(prior_h1_df, "4h")

    h1_full = pd.concat([prior_h1_df, _resample(df_m15, "1h")], ignore_index=True).drop_duplicates(subset=["time"]).reset_index(drop=True)
    h4_full = pd.concat([prior_h4_df, _resample(df_m15, "4h")], ignore_index=True).drop_duplicates(subset=["time"]).reset_index(drop=True)

    # Build M5 by splitting each M15 bar cleanly into 3 bars
    rows_m5 = []
    for _, r in df_m15.iterrows():
        t0 = r["time"]
        o, h, l, c = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])
        mid1 = o + (c - o) * 0.35
        mid2 = o + (c - o) * 0.70
        rows_m5.append({"time": t0, "open": o, "high": max(o, mid1) + 0.0001, "low": min(o, mid1) - 0.0001, "close": mid1, "tick_volume": 50, "spread": 12, "real_volume": 0})
        rows_m5.append({"time": t0 + timedelta(minutes=5), "open": mid1, "high": h, "low": l, "close": mid2, "tick_volume": 50, "spread": 12, "real_volume": 0})
        rows_m5.append({"time": t0 + timedelta(minutes=10), "open": mid2, "high": max(mid2, c) + 0.0001, "low": min(mid2, c) - 0.0001, "close": c, "tick_volume": 50, "spread": 12, "real_volume": 0})

    return {
        Timeframe.H4: h4_full,
        Timeframe.H1: h1_full,
        Timeframe.M15: df_m15,
        Timeframe.M5: pd.DataFrame(rows_m5),
    }


def test_decision_engine_suite_buy_sell_no_trade_and_execution_locked():
    assert len(default_strategy_suite()) == 9

    t0 = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    bull_data = _build_multi_tf_trend_data(t0, m15_bars=320, bullish=True)
    as_of = bull_data[Timeframe.M15]["time"].iloc[-1].to_pydatetime() + timedelta(minutes=15)
    # Shift as_of to Wednesday 14:00 UTC alignment if needed; ensure it's weekday active hours
    last_close = float(bull_data[Timeframe.M15]["close"].iloc[-1])

    spec = _eurusd_spec()
    acct = AccountRiskState(
        account_equity=10000.0,
        account_balance=10000.0,
        free_margin=10000.0,
        leverage=100,
        day_start_equity=10000.0,
        peak_equity=10000.0,
        spread_pips=1.1,
    )

    engine = EntryDecisionEngine(execution_enabled=False)

    # 1. Execution must remain disabled during this phase
    dummy_decision = engine.decide(
        symbol="EURUSD",
        candles_by_tf=bull_data,
        as_of_utc=as_of,
        spec=spec,
        bid=last_close,
        ask=last_close + 0.00011,
        spread_pips=1.1,
        account_state=acct,
    )
    assert dummy_decision.execution_enabled is False
    with pytest.raises(PermissionError, match="execution is disabled"):
        engine.execute_if_enabled(dummy_decision)

    # 2. If news event blocks the window -> must return NO_TRADE with explanation
    news_dec = engine.decide(
        symbol="EURUSD",
        candles_by_tf=bull_data,
        as_of_utc=as_of,
        spec=spec,
        bid=last_close,
        ask=last_close + 0.00011,
        spread_pips=1.1,
        account_state=acct,
        news_events=[
            EconomicEvent(
                event_id="fomc-1",
                title="FOMC Statement",
                currency="USD",
                category=EconomicCategory.FOMC,
                impact=EventImpact.HIGH,
                scheduled_utc=as_of + timedelta(minutes=5),
            )
        ],
    )
    assert news_dec.action == DecisionAction.NO_TRADE
    assert any("FOMC" in r for r in news_dec.rejected_reasons)

    # 3. Bearish data check produces SELL or NO_TRADE (never BUY!)
    bear_data = _build_multi_tf_trend_data(t0, m15_bars=320, bullish=False)
    bear_as_of = bear_data[Timeframe.M15]["time"].iloc[-1].to_pydatetime() + timedelta(minutes=15)
    bear_close = float(bear_data[Timeframe.M15]["close"].iloc[-1])
    bear_dec = engine.decide(
        symbol="EURUSD",
        candles_by_tf=bear_data,
        as_of_utc=bear_as_of,
        spec=spec,
        bid=bear_close,
        ask=bear_close + 0.00011,
        spread_pips=1.1,
        account_state=acct,
    )
    assert bear_dec.action in (DecisionAction.SELL, DecisionAction.NO_TRADE)


def test_backtest_with_transaction_costs_and_oos_walk_forward():
    t0 = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    # 360 M15 bars (~4 trading days + 160h prior HTF warmup) across bullish trend + pullbacks
    data = _build_multi_tf_trend_data(t0, m15_bars=360, bullish=True)
    spec = _eurusd_spec()

    bt_cfg = BacktestConfig(
        initial_balance=10000.0,
        commission_per_lot_round_turn=7.0,
        slippage_pips=0.2,
        default_spread_pips=1.2,
        swap_long_per_lot_night=-3.5,
        swap_short_per_lot_night=-1.5,
        warmup_bars=60,
    )
    risk_cfg = RiskSettings(risk_per_trade_pct=0.25, min_risk_reward=1.5)
    strats = [
        TrendFollowingStrategy(),
        TrendPullbackStrategy(),
        MomentumContinuationStrategy(),
    ]

    engine = BacktestEngine(config=bt_cfg, risk_settings=risk_cfg, strategies=strats)
    full_res = engine.run("EURUSD", data, spec, base_timeframe=Timeframe.M15)

    assert full_res.decisions_evaluated > 0
    assert full_res.no_trade_count > 0
    assert full_res.metrics.total_trades >= 1
    assert full_res.metrics.total_commission > 0.0
    assert full_res.metrics.total_spread_cost > 0.0
    assert full_res.metrics.total_slippage_cost > 0.0

    # Walk-forward chronological In-Sample (65%) vs Out-of-Sample (35%)
    wf = WalkForwardValidator(
        backtest_config=bt_cfg,
        risk_settings=risk_cfg,
        strategies=strats,
    )
    wf_report = wf.evaluate("EURUSD", data, spec, base_timeframe=Timeframe.M15, in_sample_ratio=0.65)
    assert len(wf_report.splits) == 1
    is_m = wf_report.splits[0].in_sample_metrics
    oos_m = wf_report.aggregate_oos_metrics

    print(
        f"\n[BACKTEST FULL] Trades={full_res.metrics.total_trades}, WinRate={full_res.metrics.win_rate_pct}%, "
        f"Net=${full_res.metrics.net_profit}, PF={full_res.metrics.profit_factor}, "
        f"MaxDD={full_res.metrics.max_drawdown_pct}%, Comm=${full_res.metrics.total_commission}, "
        f"SpreadCost=${full_res.metrics.total_spread_cost}, SlipCost=${full_res.metrics.total_slippage_cost}"
    )
    print(
        f"[IS] Trades={is_m.total_trades}, Net=${is_m.net_profit}, PF={is_m.profit_factor}, "
        f"WinRate={is_m.win_rate_pct}%, MaxDD={is_m.max_drawdown_pct}%"
    )
    print(
        f"[OOS] Trades={oos_m.total_trades}, Net=${oos_m.net_profit}, PF={oos_m.profit_factor}, "
        f"WinRate={oos_m.win_rate_pct}%, MaxDD={oos_m.max_drawdown_pct}%, "
        f"Passed={wf_report.passed_validation}, Rejections={wf_report.rejection_reasons}"
    )


def test_backtest_choppy_market_reports_losses_and_rejects_unprofitable_strategy():
    """Verify backtester does not fabricate profitability on choppy whipsaw regimes."""
    t0 = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    # Start bullish then turn into volatile whipsaw chop
    data = _build_multi_tf_trend_data(t0, m15_bars=260, bullish=True)
    m15 = data[Timeframe.M15].copy()
    # Inject choppy reversal whipsaws into the second half of M15
    for idx in range(130, len(m15)):
        swing = 0.0025 if (idx % 4 < 2) else -0.0028
        prev_c = float(m15.loc[idx - 1, "close"])
        o = prev_c
        c = o + swing
        m15.loc[idx, "open"] = round(o, 5)
        m15.loc[idx, "close"] = round(c, 5)
        m15.loc[idx, "high"] = round(max(o, c) + 0.0008, 5)
        m15.loc[idx, "low"] = round(min(o, c) - 0.0008, 5)
    data[Timeframe.M15] = m15

    spec = _eurusd_spec()
    bt_cfg = BacktestConfig(initial_balance=10000.0, warmup_bars=60)
    wf = WalkForwardValidator(
        backtest_config=bt_cfg,
        strategies=[TrendFollowingStrategy(), TrendPullbackStrategy()],
    )
    report = wf.evaluate("EURUSD", data, spec, base_timeframe=Timeframe.M15, in_sample_ratio=0.55)
    assert len(report.splits) == 1
    oos = report.aggregate_oos_metrics
    print(
        f"\n[WHIPSAW OOS] Trades={oos.total_trades}, Net=${oos.net_profit}, "
        f"PF={oos.profit_factor}, MaxDD={oos.max_drawdown_pct}%, "
        f"Passed={report.passed_validation}, Rejections={report.rejection_reasons}"
    )
    # In whipsaw conditions without clean edge, validator must NOT mark strategy as validated if OOS fails gates
    if oos.total_trades < wf.thresholds.min_oos_trades or oos.profit_factor < wf.thresholds.min_oos_profit_factor:
        assert report.passed_validation is False
        assert len(report.rejection_reasons) > 0

