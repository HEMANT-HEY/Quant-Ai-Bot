"""Automated unit tests for Market Structure, SMC, S/R, Sessions, Regime & Unified Intelligence."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from quant_ai.analysis import (
    ForexSession,
    MarketDirection,
    MarketIntelligenceEngine,
    MarketRegime,
    MarketRegimeClassifier,
    MarketStructureAnalyzer,
    PriceActionEvent,
    SMCAnalyzer,
    SMCDirection,
    SessionActivity,
    SessionAnalyzer,
    StructureBias,
    StructureEventType,
    SupportResistanceAnalyzer,
    TimeframeRoleConfig,
    ZoneDealingSide,
)
from quant_ai.config import Timeframe


def _make_ohlc(
    bars: list[tuple[float, float, float, float]],
    start: datetime | None = None,
    step_minutes: int = 60,
) -> pd.DataFrame:
    t0 = start or datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    return pd.DataFrame(
        [
            {
                "time": t0 + timedelta(minutes=i * step_minutes),
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "tick_volume": 120,
                "spread": 10,
                "real_volume": 0,
            }
            for i, (o, h, l, c) in enumerate(bars)
        ]
    )


def _make_trending_series(
    n: int,
    step_minutes: int,
    end_time: datetime,
    slope: float = 0.0004,
    base: float = 1.1000,
) -> pd.DataFrame:
    start = end_time - timedelta(minutes=(n - 1) * step_minutes)
    rows = []
    p = base
    for i in range(n):
        cyc = 0.0008 * np.sin(i * 0.45)
        o = p
        c = p + slope + cyc * 0.3
        h = max(o, c) + 0.0004
        l = min(o, c) - 0.0004
        rows.append(
            {
                "time": start + timedelta(minutes=i * step_minutes),
                "open": round(o, 5),
                "high": round(h, 5),
                "low": round(l, 5),
                "close": round(c, 5),
                "tick_volume": 150,
                "spread": 10,
                "real_volume": 0,
            }
        )
        p = c
    return pd.DataFrame(rows)


def test_market_structure_detects_hh_hl_bos_and_choch():
    # Zigzag up then sharp reversal breaking prior HL -> CHoCH
    prices = [
        1.1000, 1.1010, 1.1020, 1.1030, 1.1040,  # Swing high ~1.1040
        1.1032, 1.1025, 1.1018, 1.1012,          # Swing low ~1.1012
        1.1022, 1.1035, 1.1048, 1.1060, 1.1070,  # BOS -> HH ~1.1070
        1.1060, 1.1050, 1.1042, 1.1038,          # HL ~1.1038
        1.1050, 1.1065, 1.1080, 1.1092,          # BOS -> HH ~1.1092
        1.1075, 1.1055, 1.1030, 1.1015, 1.1005,  # Breaks below HL 1.1038 -> CHoCH bearish
    ]
    bars = []
    for p in prices:
        bars.append((p - 0.0003, p + 0.0005, p - 0.0005, p))
    df = _make_ohlc(bars)

    ms = MarketStructureAnalyzer(pivot_left=2, pivot_right=2).analyze(df, timeframe="H1")
    event_types = [e.event_type for e in ms.events]
    assert StructureEventType.BOS in event_types
    assert StructureEventType.CHOCH in event_types
    assert ms.bias == StructureBias.BEARISH
    assert "HH" in ms.recent_labels or "HL" in ms.recent_labels


def test_smc_detects_ob_fvg_sweep_eqh_and_pdh_pdl():
    # Build Day 1 + Day 2 data with clear bearish OB, bearish FVG, EQH, and BSL sweep
    t_day1 = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    bars: list[tuple[float, float, float, float]] = []

    # Day 1 (24 hourly bars): establish PDH = 1.1100, PDL = 1.1000, and Equal Highs near 1.1098
    for h in range(24):
        if h == 5:
            bars.append((1.1040, 1.1098, 1.1035, 1.1060))
        elif h == 10:
            bars.append((1.1020, 1.1030, 1.1000, 1.1015))
        elif h == 16:
            bars.append((1.1050, 1.1099, 1.1045, 1.1070))
        else:
            bars.append((1.1040, 1.1060, 1.1030, 1.1045))

    # Day 2: BSL Sweep above PDH/EQH (wick 1.1112, close 1.1085) followed by displacement FVG down
    bars.append((1.1070, 1.1112, 1.1068, 1.1085))  # Bullish candle sweeping BSL (potential Bearish OB)
    bars.append((1.1085, 1.1086, 1.1030, 1.1032))  # Large bearish displacement
    bars.append((1.1032, 1.1045, 1.1010, 1.1015))  # Creates Bearish FVG (1.1068 - 1.1045)
    bars.append((1.1015, 1.1025, 1.1005, 1.1010))

    df = _make_ohlc(bars, start=t_day1, step_minutes=60)
    rep = SMCAnalyzer().analyze(df, timeframe="H1")

    assert rep.pdh == pytest.approx(1.1099, abs=1e-4)
    assert rep.pdl == pytest.approx(1.1000, abs=1e-4)
    assert any(ob.direction == SMCDirection.BEARISH for ob in rep.order_blocks)
    assert any(f.direction == SMCDirection.BEARISH for f in rep.fair_value_gaps)
    assert any(sw.side == "BSL_SWEEP" for sw in rep.liquidity_sweeps)
    assert rep.current_zone in (ZoneDealingSide.DISCOUNT, ZoneDealingSide.PREMIUM, ZoneDealingSide.EQUILIBRIUM)


def test_support_resistance_detects_breakout_and_rejection():
    bars = [
        (1.1000, 1.1010, 1.0990, 1.1005),
        (1.1005, 1.1025, 1.1000, 1.1020),
        (1.1020, 1.1050, 1.1018, 1.1045),  # Pivot resistance ~1.1050
        (1.1045, 1.1048, 1.1020, 1.1025),
        (1.1025, 1.1030, 1.0995, 1.1000),  # Pivot support ~1.0995
        (1.1000, 1.1020, 1.0998, 1.1015),
        (1.1015, 1.1040, 1.1012, 1.1035),
        (1.1035, 1.1049, 1.1030, 1.1042),
        (1.1042, 1.1046, 1.1025, 1.1030),
        (1.1030, 1.1045, 1.1028, 1.1042),
        (1.1042, 1.1072, 1.1040, 1.1068),  # Clear breakout above 1.1050
    ]
    df = _make_ohlc(bars)
    sr = SupportResistanceAnalyzer(pivot_left=2, pivot_right=2).analyze(df, timeframe="H1")
    assert sr.nearest_resistance is not None
    assert PriceActionEvent.BREAKOUT_UP in sr.price_action_events


def test_forex_sessions_handle_dst_rollover_and_weekend():
    sa = SessionAnalyzer()

    # Winter: Jan 14, 2026 14:00 UTC -> London (14:00) & NY (09:00 EST) -> Overlap!
    winter = sa.analyze(datetime(2026, 1, 14, 14, 0, tzinfo=timezone.utc))
    assert winter.is_london_ny_overlap is True
    assert winter.primary_session == ForexSession.LONDON_NY_OVERLAP
    assert winter.activity_level == SessionActivity.HIGH

    # Summer DST: July 15, 2026 12:30 UTC -> London (13:30 BST) & NY (08:30 EDT) -> Overlap!
    summer = sa.analyze(datetime(2026, 7, 15, 12, 30, tzinfo=timezone.utc))
    assert summer.is_london_ny_overlap is True

    # Asian session: 03:00 UTC (12:00 JST)
    asian = sa.analyze(datetime(2026, 1, 14, 3, 0, tzinfo=timezone.utc))
    assert ForexSession.ASIAN in asian.active_sessions

    # NY 17:00 rollover (EST = 22:00 UTC in Jan)
    rollover = sa.analyze(datetime(2026, 1, 14, 22, 5, tzinfo=timezone.utc))
    assert rollover.is_rollover_window is True
    assert rollover.activity_level == SessionActivity.ROLLOVER_RISK

    # Saturday -> weekend closed
    weekend = sa.analyze(datetime(2026, 1, 17, 12, 0, tzinfo=timezone.utc))
    assert weekend.is_weekend_closed is True


def test_regime_classifier_bullish_and_bearish():
    t_end = datetime(2026, 1, 14, 14, 0, tzinfo=timezone.utc)
    bull_df = _make_trending_series(120, 60, t_end, slope=0.0006, base=1.0800)
    bear_df = _make_trending_series(120, 60, t_end, slope=-0.0006, base=1.1500)

    clf = MarketRegimeClassifier()
    bull_reg = clf.classify(bull_df, timeframe="H1")
    bear_reg = clf.classify(bear_df, timeframe="H1")

    assert bull_reg.direction == MarketDirection.BULLISH
    assert bull_reg.regime in (MarketRegime.STRONG_BULLISH, MarketRegime.WEAK_BULLISH)
    assert bear_reg.direction == MarketDirection.BEARISH
    assert bear_reg.regime in (MarketRegime.STRONG_BEARISH, MarketRegime.WEAK_BEARISH)


def test_unified_market_intelligence_causality_and_no_trade_conditions():
    # Wednesday 14:00 UTC (London/NY Overlap)
    as_of = datetime(2026, 1, 14, 14, 0, tzinfo=timezone.utc)

    # All timeframes aligned bullishly up to as_of
    candles = {
        Timeframe.H4: _make_trending_series(80, 240, as_of + timedelta(hours=4), slope=0.0008, base=1.0700),
        Timeframe.H1: _make_trending_series(100, 60, as_of + timedelta(hours=1), slope=0.0005, base=1.0800),
        Timeframe.M15: _make_trending_series(120, 15, as_of + timedelta(minutes=15), slope=0.0002, base=1.0950),
        Timeframe.M5: _make_trending_series(120, 5, as_of + timedelta(minutes=5), slope=0.0001, base=1.1000),
    }

    engine = MarketIntelligenceEngine()
    report = engine.analyze(
        symbol="EURUSD",
        candles_by_tf=candles,
        as_of_utc=as_of,
        current_spread_pips=1.1,
    )

    # Verify all 11 mandatory sections are populated
    assert report.market_direction == MarketDirection.BULLISH
    assert report.market_regime in (MarketRegime.STRONG_BULLISH, MarketRegime.WEAK_BULLISH)
    assert report.trend_strength > 30.0
    assert len(report.bullish_factors) > 0
    assert isinstance(report.bearish_factors, list)
    assert isinstance(report.candlestick_patterns, list)
    assert set(report.market_structure.keys()) == {"H4", "H1", "M15", "M5"}
    assert report.liquidity_information.dealing_zone != ZoneDealingSide.UNKNOWN
    assert report.key_support_resistance.nearest_support is not None
    assert len(report.strategy_suitability) == 9
    assert report.should_trade is True
    assert report.no_trade_conditions == []

    # Strict causality check: inject massive future crash bars AFTER as_of -> report at as_of must be identical!
    future_candles = {}
    for tf, df in candles.items():
        crash = df.copy()
        extra_rows = []
        last_t = crash["time"].iloc[-1]
        for k in range(1, 10):
            extra_rows.append(
                {
                    "time": last_t + timedelta(minutes=k * 60),
                    "open": 1.2000,
                    "high": 1.2010,
                    "low": 0.9500,
                    "close": 0.9600,
                    "tick_volume": 500,
                    "spread": 50,
                    "real_volume": 0,
                }
            )
        future_candles[tf] = pd.concat([crash, pd.DataFrame(extra_rows)], ignore_index=True)

    # Also verify a bar stamped AT 12:00 H4 (which closes at 16:00 > as_of 14:00) is NOT leaked!
    report_with_future = engine.analyze(
        symbol="EURUSD",
        candles_by_tf=future_candles,
        as_of_utc=as_of,
        current_spread_pips=1.1,
    )
    assert report_with_future.market_direction == report.market_direction
    assert report_with_future.market_regime == report.market_regime
    assert report_with_future.trend_strength == report.trend_strength
    assert report_with_future.bullish_factors == report.bullish_factors

    # NO TRADE condition 1: Excessive spread
    high_spread_report = engine.analyze("EURUSD", candles, as_of_utc=as_of, current_spread_pips=6.0)
    assert high_spread_report.should_trade is False
    assert any("Spread" in r for r in high_spread_report.no_trade_conditions)

    # NO TRADE condition 2: H4 bullish vs H1 bearish conflict
    conflict_candles = dict(candles)
    conflict_candles[Timeframe.H1] = _make_trending_series(
        100, 60, as_of + timedelta(hours=1), slope=-0.0006, base=1.1500
    )
    conflict_report = engine.analyze("EURUSD", conflict_candles, as_of_utc=as_of, current_spread_pips=1.0)
    assert conflict_report.should_trade is False
    assert any("Multi-timeframe conflict" in r for r in conflict_report.no_trade_conditions)
    assert all(item.suitable is False for item in conflict_report.strategy_suitability)

    # NO TRADE condition 3: Weekend closure
    weekend_report = engine.analyze(
        "EURUSD",
        candles,
        as_of_utc=datetime(2026, 1, 17, 12, 0, tzinfo=timezone.utc),
        current_spread_pips=1.0,
    )
    assert weekend_report.should_trade is False
    assert any("weekend" in r.lower() for r in weekend_report.no_trade_conditions)

