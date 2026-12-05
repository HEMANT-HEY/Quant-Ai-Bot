"""Comprehensive unit tests for all 39 candlestick patterns, context, non-repainting, and scanner."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from quant_ai.analysis import (
    ALL_PATTERN_NAMES,
    CandlestickConfig,
    CandlestickEngine,
    CandlestickScanner,
    ConfirmationStatus,
    PatternDirection,
    SRContext,
    TrendContext,
    format_scan_table,
    scan_report_to_records,
)
from quant_ai.config import Timeframe


def _make_df(
    candles: list[tuple[float, float, float, float]],
    start: datetime | None = None,
    step_minutes: int = 60,
) -> pd.DataFrame:
    t0 = start or datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    rows = []
    for idx, (o, h, l, c) in enumerate(candles):
        rows.append(
            {
                "time": t0 + timedelta(minutes=idx * step_minutes),
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
            }
        )
    return pd.DataFrame(rows)


def _downtrend_prefix(n: int = 12, start_price: float = 1.1200, step: float = 0.0010) -> list[tuple[float, float, float, float]]:
    bars = []
    p = start_price
    for _ in range(n):
        o = p
        c = p - step
        h = o + 0.0002
        l = c - 0.0002
        bars.append((round(o, 5), round(h, 5), round(l, 5), round(c, 5)))
        p = c
    return bars


def _uptrend_prefix(n: int = 12, start_price: float = 1.0800, step: float = 0.0010) -> list[tuple[float, float, float, float]]:
    bars = []
    p = start_price
    for _ in range(n):
        o = p
        c = p + step
        h = c + 0.0002
        l = o - 0.0002
        bars.append((round(o, 5), round(h, 5), round(l, 5), round(c, 5)))
        p = c
    return bars


def _sideways_prefix(n: int = 12, mid: float = 1.1000) -> list[tuple[float, float, float, float]]:
    bars = []
    for i in range(n):
        if i % 2 == 0:
            bars.append((mid - 0.0003, mid + 0.0005, mid - 0.0005, mid + 0.0003))
        else:
            bars.append((mid + 0.0003, mid + 0.0005, mid - 0.0005, mid - 0.0003))
    return bars


def _find(signals, name: str):
    return [s for s in signals if s.pattern_name == name]


# ----------------------------------------------------------------------
# 1. Single-Candle Patterns (13)
# ----------------------------------------------------------------------
def test_single_candle_doji_variants():
    engine = CandlestickEngine(CandlestickConfig(deduplicate_overlapping=False))
    base = _sideways_prefix()

    # Standard Doji
    df_doji = _make_df(base + [(1.1000, 1.1006, 1.0994, 1.10005)])
    sigs = _find(engine.detect_patterns(df_doji, "EURUSD", "H1"), "Doji")
    assert sigs and sigs[-1].direction == PatternDirection.NEUTRAL

    # Dragonfly Doji
    df_dfly = _make_df(base + [(1.1005, 1.10055, 1.0990, 1.1005)])
    sigs = _find(engine.detect_patterns(df_dfly, "EURUSD", "H1"), "Dragonfly Doji")
    assert sigs and sigs[-1].direction == PatternDirection.BULLISH
    assert sigs[-1].metrics.lower_wick_ratio >= 0.65

    # Gravestone Doji
    df_grave = _make_df(base + [(1.0995, 1.1010, 1.09945, 1.0995)])
    sigs = _find(engine.detect_patterns(df_grave, "EURUSD", "H1"), "Gravestone Doji")
    assert sigs and sigs[-1].direction == PatternDirection.BEARISH
    assert sigs[-1].metrics.upper_wick_ratio >= 0.65

    # Long-Legged Doji
    df_ll = _make_df(base + [(1.1000, 1.1010, 1.0990, 1.10005)])
    sigs = _find(engine.detect_patterns(df_ll, "EURUSD", "H1"), "Long-Legged Doji")
    assert sigs and sigs[-1].direction == PatternDirection.NEUTRAL


def test_hammer_vs_hanging_man_and_inverted_hammer_vs_shooting_star():
    engine = CandlestickEngine(CandlestickConfig(deduplicate_overlapping=False))
    down = _downtrend_prefix()
    up = _uptrend_prefix()

    # Identical lower-wick candle: Hammer in downtrend, Hanging Man in uptrend
    hammer_bar_down = (1.1078, 1.1082, 1.1050, 1.1081)
    df_hammer = _make_df(down + [hammer_bar_down])
    sigs_h = engine.detect_patterns(df_hammer)
    assert _find(sigs_h, "Hammer")
    assert not _find(sigs_h, "Hanging Man")
    assert _find(sigs_h, "Hammer")[-1].direction == PatternDirection.BULLISH
    assert _find(sigs_h, "Hammer")[-1].preceding_trend == TrendContext.DOWNTREND

    hammer_bar_up = (1.0920, 1.0924, 1.0890, 1.0923)
    df_hang = _make_df(up + [hammer_bar_up])
    sigs_hm = engine.detect_patterns(df_hang)
    assert _find(sigs_hm, "Hanging Man")
    assert not _find(sigs_hm, "Hammer")
    assert _find(sigs_hm, "Hanging Man")[-1].direction == PatternDirection.BEARISH
    assert _find(sigs_hm, "Hanging Man")[-1].preceding_trend == TrendContext.UPTREND

    # Identical upper-wick candle: Inverted Hammer in downtrend, Shooting Star in uptrend
    inv_bar_down = (1.1075, 1.1105, 1.1074, 1.1079)
    df_inv = _make_df(down + [inv_bar_down])
    sigs_ih = engine.detect_patterns(df_inv)
    assert _find(sigs_ih, "Inverted Hammer")
    assert not _find(sigs_ih, "Shooting Star")
    assert _find(sigs_ih, "Inverted Hammer")[-1].direction == PatternDirection.BULLISH

    star_bar_up = (1.0920, 1.0955, 1.0919, 1.0924)
    df_star = _make_df(up + [star_bar_up])
    sigs_ss = engine.detect_patterns(df_star)
    assert _find(sigs_ss, "Shooting Star")
    assert not _find(sigs_ss, "Inverted Hammer")
    assert _find(sigs_ss, "Shooting Star")[-1].direction == PatternDirection.BEARISH


def test_marubozu_pin_bars_and_spinning_top():
    engine = CandlestickEngine(CandlestickConfig(deduplicate_overlapping=False))
    base = _sideways_prefix()

    # Bullish & Bearish Marubozu
    df_bm = _make_df(base + [(1.1000, 1.1021, 1.0999, 1.1020)])
    assert _find(engine.detect_patterns(df_bm), "Bullish Marubozu")[-1].direction == PatternDirection.BULLISH

    df_sm = _make_df(base + [(1.1020, 1.1021, 1.0999, 1.1000)])
    assert _find(engine.detect_patterns(df_sm), "Bearish Marubozu")[-1].direction == PatternDirection.BEARISH

    # Bullish & Bearish Pin Bars
    df_bpin = _make_df(base + [(1.1008, 1.1012, 1.0980, 1.1011)])
    assert _find(engine.detect_patterns(df_bpin), "Bullish Pin Bar")[-1].direction == PatternDirection.BULLISH

    df_spin = _make_df(base + [(1.0992, 1.1020, 1.0988, 1.0990)])
    assert _find(engine.detect_patterns(df_spin), "Bearish Pin Bar")[-1].direction == PatternDirection.BEARISH

    # Spinning Top
    df_st = _make_df(base + [(1.0998, 1.1010, 1.0988, 1.1002)])
    assert _find(engine.detect_patterns(df_st), "Spinning Top")[-1].direction == PatternDirection.NEUTRAL


# ----------------------------------------------------------------------
# 2. Two-Candle Patterns (14)
# ----------------------------------------------------------------------
def test_two_candle_patterns_all_14():
    engine = CandlestickEngine(CandlestickConfig(deduplicate_overlapping=False))
    down = _downtrend_prefix()
    up = _uptrend_prefix()
    side = _sideways_prefix()

    # Bullish Engulfing
    df = _make_df(down + [(1.1080, 1.1082, 1.1070, 1.1072), (1.1070, 1.1088, 1.1068, 1.1086)])
    assert _find(engine.detect_patterns(df), "Bullish Engulfing")[-1].direction == PatternDirection.BULLISH

    # Bearish Engulfing
    df = _make_df(up + [(1.0920, 1.0932, 1.0918, 1.0930), (1.0932, 1.0934, 1.0914, 1.0916)])
    assert _find(engine.detect_patterns(df), "Bearish Engulfing")[-1].direction == PatternDirection.BEARISH

    # Bullish Harami
    df = _make_df(down + [(1.1080, 1.1082, 1.1058, 1.1060), (1.1065, 1.1074, 1.1064, 1.1072)])
    assert _find(engine.detect_patterns(df), "Bullish Harami")[-1].direction == PatternDirection.BULLISH

    # Bearish Harami
    df = _make_df(up + [(1.0920, 1.0942, 1.0918, 1.0940), (1.0935, 1.0936, 1.0926, 1.0928)])
    assert _find(engine.detect_patterns(df), "Bearish Harami")[-1].direction == PatternDirection.BEARISH

    # Piercing Line
    df = _make_df(down + [(1.1080, 1.1082, 1.1058, 1.1060), (1.1055, 1.1076, 1.1053, 1.1074)])
    assert _find(engine.detect_patterns(df), "Piercing Line")[-1].direction == PatternDirection.BULLISH

    # Dark Cloud Cover
    df = _make_df(up + [(1.0920, 1.0942, 1.0918, 1.0940), (1.0945, 1.0947, 1.0924, 1.0926)])
    assert _find(engine.detect_patterns(df), "Dark Cloud Cover")[-1].direction == PatternDirection.BEARISH

    # Tweezer Top & Bottom
    df = _make_df(up + [(1.0920, 1.0935, 1.0918, 1.0932), (1.0932, 1.09352, 1.0919, 1.0921)])
    assert _find(engine.detect_patterns(df), "Tweezer Top")[-1].direction == PatternDirection.BEARISH

    df = _make_df(down + [(1.1080, 1.1082, 1.1065, 1.1068), (1.1068, 1.1081, 1.10652, 1.1079)])
    assert _find(engine.detect_patterns(df), "Tweezer Bottom")[-1].direction == PatternDirection.BULLISH

    # Bullish & Bearish Kicker
    df = _make_df(side + [(1.1005, 1.1006, 1.0989, 1.0990), (1.1007, 1.1026, 1.1006, 1.1024)])
    assert _find(engine.detect_patterns(df), "Bullish Kicker")[-1].direction == PatternDirection.BULLISH

    df = _make_df(side + [(1.0990, 1.1006, 1.0989, 1.1005), (1.0988, 1.0989, 1.0970, 1.0972)])
    assert _find(engine.detect_patterns(df), "Bearish Kicker")[-1].direction == PatternDirection.BEARISH

    # Inside Bar & Outside Bar
    df = _make_df(side + [(1.1000, 1.1020, 1.0980, 1.1010), (1.1005, 1.1015, 1.0990, 1.1002)])
    assert _find(engine.detect_patterns(df), "Inside Bar")[-1].direction == PatternDirection.NEUTRAL

    df = _make_df(side + [(1.1000, 1.1008, 1.0992, 1.1004), (1.0990, 1.1020, 1.0985, 1.1018)])
    assert _find(engine.detect_patterns(df), "Outside Bar")[-1].direction == PatternDirection.BULLISH

    # Matching Low & Matching High
    df = _make_df(down + [(1.1080, 1.1082, 1.1060, 1.1061), (1.1072, 1.1074, 1.10602, 1.10611)])
    assert _find(engine.detect_patterns(df), "Matching Low")[-1].direction == PatternDirection.BULLISH

    df = _make_df(up + [(1.0920, 1.0940, 1.0918, 1.0939), (1.0928, 1.09402, 1.0926, 1.09391)])
    assert _find(engine.detect_patterns(df), "Matching High")[-1].direction == PatternDirection.BEARISH


# ----------------------------------------------------------------------
# 3. Three-Candle Patterns (12)
# ----------------------------------------------------------------------
def test_three_candle_patterns_all_12():
    engine = CandlestickEngine(CandlestickConfig(deduplicate_overlapping=False))
    down = _downtrend_prefix()
    up = _uptrend_prefix()
    side = _sideways_prefix()

    # Morning Star & Morning Doji Star
    df_ms = _make_df(
        down
        + [
            (1.1080, 1.1082, 1.1058, 1.1060),
            (1.1056, 1.1060, 1.1052, 1.1058),
            (1.1060, 1.1081, 1.1059, 1.1078),
        ]
    )
    assert _find(engine.detect_patterns(df_ms), "Morning Star")[-1].direction == PatternDirection.BULLISH

    df_mds = _make_df(
        down
        + [
            (1.1080, 1.1082, 1.1058, 1.1060),
            (1.1055, 1.1060, 1.1050, 1.10555),
            (1.1060, 1.1081, 1.1059, 1.1078),
        ]
    )
    assert _find(engine.detect_patterns(df_mds), "Morning Doji Star")[-1].direction == PatternDirection.BULLISH

    # Evening Star & Evening Doji Star
    df_es = _make_df(
        up
        + [
            (1.0920, 1.0942, 1.0918, 1.0940),
            (1.0943, 1.0948, 1.0940, 1.0941),
            (1.0939, 1.0940, 1.0919, 1.0922),
        ]
    )
    assert _find(engine.detect_patterns(df_es), "Evening Star")[-1].direction == PatternDirection.BEARISH

    df_eds = _make_df(
        up
        + [
            (1.0920, 1.0942, 1.0918, 1.0940),
            (1.0944, 1.0950, 1.0940, 1.09445),
            (1.0939, 1.0940, 1.0919, 1.0922),
        ]
    )
    assert _find(engine.detect_patterns(df_eds), "Evening Doji Star")[-1].direction == PatternDirection.BEARISH

    # Three White Soldiers & Three Black Crows
    df_tws = _make_df(
        side
        + [
            (1.1000, 1.1016, 1.0999, 1.1014),
            (1.1010, 1.1026, 1.1009, 1.1024),
            (1.1020, 1.1038, 1.1019, 1.1036),
        ]
    )
    assert _find(engine.detect_patterns(df_tws), "Three White Soldiers")[-1].direction == PatternDirection.BULLISH

    df_tbc = _make_df(
        side
        + [
            (1.1000, 1.1001, 1.0984, 1.0986),
            (1.0990, 1.0991, 1.0974, 1.0976),
            (1.0980, 1.0981, 1.0962, 1.0964),
        ]
    )
    assert _find(engine.detect_patterns(df_tbc), "Three Black Crows")[-1].direction == PatternDirection.BEARISH

    # Three Inside Up & Three Inside Down
    df_tiu = _make_df(
        down
        + [
            (1.1080, 1.1082, 1.1058, 1.1060),
            (1.1065, 1.1074, 1.1064, 1.1072),
            (1.1073, 1.1088, 1.1071, 1.1086),
        ]
    )
    assert _find(engine.detect_patterns(df_tiu), "Three Inside Up")[-1].direction == PatternDirection.BULLISH

    df_tid = _make_df(
        up
        + [
            (1.0920, 1.0942, 1.0918, 1.0940),
            (1.0935, 1.0936, 1.0926, 1.0928),
            (1.0927, 1.0929, 1.0912, 1.0914),
        ]
    )
    assert _find(engine.detect_patterns(df_tid), "Three Inside Down")[-1].direction == PatternDirection.BEARISH

    # Three Outside Up & Three Outside Down
    df_tou = _make_df(
        down
        + [
            (1.1080, 1.1082, 1.1070, 1.1072),
            (1.1070, 1.1088, 1.1068, 1.1086),
            (1.1086, 1.1100, 1.1084, 1.1098),
        ]
    )
    assert _find(engine.detect_patterns(df_tou), "Three Outside Up")[-1].direction == PatternDirection.BULLISH

    df_tod = _make_df(
        up
        + [
            (1.0920, 1.0932, 1.0918, 1.0930),
            (1.0932, 1.0934, 1.0914, 1.0916),
            (1.0916, 1.0918, 1.0902, 1.0904),
        ]
    )
    assert _find(engine.detect_patterns(df_tod), "Three Outside Down")[-1].direction == PatternDirection.BEARISH

    # Abandoned Baby (Bullish & Bearish true-gap island)
    df_bab = _make_df(
        down
        + [
            (1.1080, 1.1082, 1.1058, 1.1060),
            (1.1045, 1.1050, 1.1040, 1.10455),
            (1.1055, 1.1080, 1.1054, 1.1078),
        ]
    )
    assert _find(engine.detect_patterns(df_bab), "Abandoned Baby")[-1].direction == PatternDirection.BULLISH

    df_beb = _make_df(
        up
        + [
            (1.0920, 1.0942, 1.0918, 1.0940),
            (1.0955, 1.0960, 1.0950, 1.09555),
            (1.0945, 1.0946, 1.0920, 1.0922),
        ]
    )
    assert _find(engine.detect_patterns(df_beb), "Abandoned Baby")[-1].direction == PatternDirection.BEARISH

    # Three Line Strike (Bullish & Bearish)
    df_btls = _make_df(
        side
        + [
            (1.1010, 1.1012, 1.0998, 1.1000),
            (1.1000, 1.1002, 1.0988, 1.0990),
            (1.0990, 1.0992, 1.0978, 1.0980),
            (1.0978, 1.1018, 1.0976, 1.1015),
        ]
    )
    assert _find(engine.detect_patterns(df_btls), "Three Line Strike")[-1].direction == PatternDirection.BULLISH

    df_stls = _make_df(
        side
        + [
            (1.0990, 1.1002, 1.0988, 1.1000),
            (1.1000, 1.1012, 1.0998, 1.1010),
            (1.1010, 1.1022, 1.1008, 1.1020),
            (1.1022, 1.1024, 1.0982, 1.0985),
        ]
    )
    assert _find(engine.detect_patterns(df_stls), "Three Line Strike")[-1].direction == PatternDirection.BEARISH


def test_every_specified_pattern_name_is_registered():
    assert len(ALL_PATTERN_NAMES) == 39


# ----------------------------------------------------------------------
# 4. Confirmation, S/R Context, Deduplication, Non-Repainting & Edge Cases
# ----------------------------------------------------------------------
def test_confirmation_transitions_pending_confirmed_invalidated():
    engine = CandlestickEngine(CandlestickConfig(deduplicate_overlapping=False))
    down = _downtrend_prefix()
    hammer = (1.1078, 1.1082, 1.1050, 1.1081)

    # Without follow-up bar -> PENDING
    s_pending = _find(engine.detect_patterns(_make_df(down + [hammer])), "Hammer")[-1]
    assert s_pending.confirmation_status == ConfirmationStatus.PENDING
    assert s_pending.standalone_order_allowed is False

    # Bullish close above hammer high -> CONFIRMED
    s_conf = _find(
        engine.detect_patterns(_make_df(down + [hammer, (1.1081, 1.1095, 1.1079, 1.1092)])),
        "Hammer",
    )[-1]
    assert s_conf.confirmation_status == ConfirmationStatus.CONFIRMED
    assert s_conf.confirmed_at is not None

    # Close below hammer low -> INVALIDATED
    s_inv = _find(
        engine.detect_patterns(_make_df(down + [hammer, (1.1078, 1.1080, 1.1040, 1.1042)])),
        "Hammer",
    )[-1]
    assert s_inv.confirmation_status == ConfirmationStatus.INVALIDATED


def test_causal_sr_context_and_non_repainting():
    engine = CandlestickEngine()
    # Build a confirmed swing low around 1.0950 well before a Hammer retesting 1.0951
    bars = [
        (1.0980, 1.0985, 1.0975, 1.0978),
        (1.0978, 1.0980, 1.0965, 1.0968),
        (1.0968, 1.0970, 1.0958, 1.0960),
        (1.0960, 1.0962, 1.0950, 1.0955),  # Swing low at index 3 = 1.0950
        (1.0955, 1.0970, 1.0954, 1.0968),
        (1.0968, 1.0982, 1.0965, 1.0980),
        (1.0980, 1.0992, 1.0978, 1.0990),
    ] + _downtrend_prefix(n=8, start_price=1.0990, step=0.0005)
    # Last price is ~1.0950; hammer tests 1.0950 support!
    hammer_at_sup = (1.0954, 1.0955, 1.0949, 1.09545)
    df_prefix = _make_df(bars + [hammer_at_sup])
    df_extended = _make_df(bars + [hammer_at_sup] + _uptrend_prefix(n=5, start_price=1.0955))

    sigs_before = engine.detect_patterns(df_prefix, "EURUSD", "H1")
    sigs_after = engine.detect_patterns(df_extended, "EURUSD", "H1")

    hammer_before = _find(sigs_before, "Hammer")[-1]
    hammer_after = [s for s in _find(sigs_after, "Hammer") if s.bar_index == hammer_before.bar_index][0]

    assert hammer_before.sr_context in (SRContext.AT_SUPPORT, SRContext.NEAR_BOTH)
    # Non-repainting: historical detection fields are invariant when future bars arrive
    assert hammer_before.pattern_name == hammer_after.pattern_name
    assert hammer_before.direction == hammer_after.direction
    assert hammer_before.preceding_trend == hammer_after.preceding_trend
    assert hammer_before.sr_context == hammer_after.sr_context
    assert hammer_before.strength_score == hammer_after.strength_score


def test_deduplication_and_forming_bar_and_zero_range_edges():
    engine = CandlestickEngine(CandlestickConfig(deduplicate_overlapping=True))
    base = _sideways_prefix()

    # Dragonfly Doji should subsume generic Doji on the same bar
    df_dfly = _make_df(base + [(1.1005, 1.10055, 1.0990, 1.1005)])
    last_bar_sigs = [s.pattern_name for s in engine.detect_patterns(df_dfly) if s.bar_index == len(df_dfly) - 1]
    assert "Dragonfly Doji" in last_bar_sigs
    assert "Doji" not in last_bar_sigs

    # Forming bar exclusion prevents repainting on live incomplete bar
    df_form = _make_df(base + [(1.1000, 1.1021, 1.0999, 1.1020)])
    df_form["is_forming"] = False
    df_form.loc[df_form.index[-1], "is_forming"] = True
    sigs_form = engine.detect_patterns(df_form, completed_only=True)
    assert all(s.bar_index < len(df_form) - 1 for s in sigs_form)

    # Zero-range flat candles must not divide by zero or emit signals
    df_flat = _make_df([(1.1000, 1.1000, 1.1000, 1.1000)] * 15)
    assert engine.detect_patterns(df_flat) == []


# ----------------------------------------------------------------------
# 5. Multi-Pair & Multi-Timeframe Candlestick Scanner
# ----------------------------------------------------------------------
class FakeOHLCProvider:
    def get_ohlc_candles(self, symbol: str, timeframe: Timeframe, count: int = 200, completed_only: bool = True) -> pd.DataFrame:
        if symbol == "NZDUSD":
            raise RuntimeError("Simulated feed unavailable")
        bars = _downtrend_prefix() + [
            (1.1078, 1.1082, 1.1050, 1.1081),
            (1.1081, 1.1095, 1.1079, 1.1092),
        ]
        return _make_df(bars)


def test_candlestick_scanner_scans_pairs_timeframes_and_never_orders():
    scanner = CandlestickScanner(FakeOHLCProvider())
    symbols = ["EURUSD", "GBPUSD", "USDJPY", "NZDUSD"]
    timeframes = [Timeframe.M15, Timeframe.H1]

    report = scanner.scan(symbols=symbols, timeframes=timeframes, candle_count=50, recent_bars_only=5)
    assert report.orders_generated == 0
    assert report.total_signals > 0
    assert "NZDUSD:M15" in report.errors
    assert "NZDUSD:H1" in report.errors
    assert all(s.standalone_order_allowed is False for s in report.signals)

    table = format_scan_table(report)
    assert "QUANT AI Candlestick Scanner" in table
    assert "OrdersGenerated=0" in table
    assert "Hammer" in table

    records = scan_report_to_records(report)
    assert len(records) == report.total_signals
    assert records[0]["standalone_order_allowed"] is False

