"""Unit tests for the QUANT AI causal Technical Indicator & Volatility engines."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from quant_ai.analysis.indicators import IndicatorEngine
from quant_ai.analysis.volatility import VolatilityAnalyzer, VolatilityState


def _make_trend_df(
    n: int = 240,
    start_price: float = 1.1000,
    drift: float = 0.0002,
    start_dt: datetime | None = None,
    step_minutes: int = 60,
) -> pd.DataFrame:
    t0 = start_dt or datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    rows = []
    p = start_price
    for i in range(n):
        wave = 0.0004 * np.sin(i * 0.35)
        o = p
        c = max(0.5, o + drift + wave * 0.25)
        h = max(o, c) + 0.0005
        l = min(o, c) - 0.0005
        rows.append(
            {
                "time": t0 + timedelta(minutes=i * step_minutes),
                "open": round(o, 6),
                "high": round(h, 6),
                "low": round(l, 6),
                "close": round(c, 6),
                "tick_volume": 100 + (i % 50),
                "spread": 10,
                "real_volume": 0,
            }
        )
        p = c
    return pd.DataFrame(rows)


def test_all_indicators_computed_and_bounded():
    df = _make_trend_df(n=240, drift=0.0003)
    engine = IndicatorEngine()
    snap = engine.latest_snapshot(df)

    # Trend MAs ordered in steady uptrend
    assert snap.ema_9 is not None and snap.ema_20 is not None and snap.ema_50 is not None
    assert snap.ema_100 is not None and snap.ema_200 is not None
    assert snap.sma_20 is not None and snap.sma_50 is not None and snap.sma_200 is not None
    assert snap.ema_9 > snap.ema_50 > snap.ema_200

    # Momentum
    assert snap.rsi_14 is not None and 0.0 <= snap.rsi_14 <= 100.0
    assert snap.macd is not None and snap.macd_signal is not None and snap.macd_hist is not None
    assert snap.stoch_k is not None and 0.0 <= snap.stoch_k <= 100.0
    assert snap.stoch_d is not None and 0.0 <= snap.stoch_d <= 100.0
    assert snap.cci is not None
    assert snap.williams_r is not None and -100.0 <= snap.williams_r <= 0.0

    # Volatility & Trend strength
    assert snap.atr_14 is not None and snap.atr_14 > 0.0
    assert snap.bb_upper is not None and snap.bb_middle is not None and snap.bb_lower is not None
    assert snap.bb_upper > snap.bb_middle > snap.bb_lower
    assert snap.bb_width is not None and snap.bb_width > 0.0
    assert snap.stddev is not None and snap.stddev > 0.0
    assert snap.historical_volatility is not None and snap.historical_volatility > 0.0
    assert snap.adx is not None and snap.plus_di is not None and snap.minus_di is not None
    assert snap.plus_di > snap.minus_di

    # VWAP, Pivots, Fibonacci
    assert snap.session_vwap is not None
    assert snap.pivot_pp is not None and snap.pivot_r1 is not None and snap.pivot_s1 is not None
    assert snap.pivot_r2 > snap.pivot_r1 > snap.pivot_pp > snap.pivot_s1 > snap.pivot_s2
    assert "ret_0.618" in snap.fib_levels and "ext_1.618" in snap.fib_levels


def test_indicator_causality_and_flat_edge_cases():
    df = _make_trend_df(n=80, drift=0.0002)
    engine = IndicatorEngine()
    prefix_snap = engine.latest_snapshot(df.iloc[:60])

    # Modify future bars dramatically -> indicator values at bar 59 must be identical
    mutated = df.copy()
    mutated.loc[60:, ["open", "high", "low", "close"]] *= 2.0
    computed_mutated = engine.compute(mutated)
    assert float(computed_mutated.iloc[59]["rsi_14"]) == pytest.approx(prefix_snap.rsi_14, rel=1e-9)
    assert float(computed_mutated.iloc[59]["ema_20"]) == pytest.approx(prefix_snap.ema_20, rel=1e-9)

    # Pure flat candles edge case (no NaN/ZeroDivision crash)
    t0 = datetime(2026, 2, 1, 0, 0, tzinfo=timezone.utc)
    flat = pd.DataFrame(
        [
            {"time": t0 + timedelta(hours=i), "open": 1.1, "high": 1.1, "low": 1.1, "close": 1.1}
            for i in range(30)
        ]
    )
    flat_snap = engine.latest_snapshot(flat)
    assert flat_snap.rsi_14 == 50.0
    assert flat_snap.atr_14 == 0.0


def test_volatility_analyzer_detects_expansion():
    df = _make_trend_df(n=100, drift=0.0001)
    # Inject high-volatility spike bars at the tail
    for i in range(92, 100):
        df.loc[i, "high"] = df.loc[i, "close"] + 0.0150
        df.loc[i, "low"] = df.loc[i, "close"] - 0.0150

    vol = VolatilityAnalyzer(lookback=100).analyze(df)
    assert vol.state in (VolatilityState.HIGH, VolatilityState.EXTREME)
    assert vol.is_expanding is True
    assert vol.atr_percentile >= 75.0

