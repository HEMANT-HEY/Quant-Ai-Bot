"""Causal candle metrics, preceding trend, ATR, and support/resistance context."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from quant_ai.analysis.candle_models import CandleMetrics, SRContext, TrendContext


def compute_candle_metrics_df(df: pd.DataFrame, atr_period: int = 14) -> pd.DataFrame:
    """
    Compute causal per-bar candle geometry and ATR without any future lookahead.

    Required columns: time, open, high, low, close.
    """
    required = {"time", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"OHLC DataFrame missing required columns: {sorted(missing)}")

    out = df.copy().reset_index(drop=True)
    out["time"] = pd.to_datetime(out["time"], utc=True)

    o = out["open"].astype(float)
    h = out["high"].astype(float)
    l = out["low"].astype(float)
    c = out["close"].astype(float)

    body = (c - o).abs()
    upper_wick = (h - np.maximum(o, c)).clip(lower=0.0)
    lower_wick = (np.minimum(o, c) - l).clip(lower=0.0)
    candle_range = (h - l).clip(lower=0.0)

    safe_range = np.where(candle_range > 1e-12, candle_range, np.nan)
    body_ratio = np.where(candle_range > 1e-12, body / safe_range, 0.0)
    upper_wick_ratio = np.where(candle_range > 1e-12, upper_wick / safe_range, 0.0)
    lower_wick_ratio = np.where(candle_range > 1e-12, lower_wick / safe_range, 0.0)

    prev_close = c.shift(1)
    tr = np.maximum(
        h - l,
        np.maximum((h - prev_close).abs().fillna(0.0), (l - prev_close).abs().fillna(0.0)),
    )
    atr = tr.rolling(window=atr_period, min_periods=1).mean()

    out["body_size"] = body
    out["upper_wick"] = upper_wick
    out["lower_wick"] = lower_wick
    out["candle_range"] = candle_range
    out["body_ratio"] = body_ratio
    out["upper_wick_ratio"] = upper_wick_ratio
    out["lower_wick_ratio"] = lower_wick_ratio
    out["atr"] = atr
    out["is_bullish"] = c > o
    out["is_bearish"] = c < o
    return out


def row_to_metrics(row: pd.Series) -> CandleMetrics:
    """Convert a computed DataFrame row into a CandleMetrics object."""
    return CandleMetrics(
        open=float(row["open"]),
        high=float(row["high"]),
        low=float(row["low"]),
        close=float(row["close"]),
        body_size=float(row["body_size"]),
        upper_wick=float(row["upper_wick"]),
        lower_wick=float(row["lower_wick"]),
        candle_range=float(row["candle_range"]),
        body_ratio=float(row["body_ratio"]),
        upper_wick_ratio=float(row["upper_wick_ratio"]),
        lower_wick_ratio=float(row["lower_wick_ratio"]),
        is_bullish=bool(row["is_bullish"]),
        is_bearish=bool(row["is_bearish"]),
    )


def infer_preceding_trend(
    df: pd.DataFrame,
    end_idx_exclusive: int,
    lookback: int = 10,
    min_atr_move: float = 0.8,
) -> TrendContext:
    """
    Determine the trend strictly BEFORE `end_idx_exclusive` (zero look-ahead).

    Combines net close change normalized by ATR with linear-regression slope and
    fast/slow moving-average ordering over the prior `lookback` bars.
    """
    if end_idx_exclusive < 3:
        return TrendContext.UNKNOWN

    start_idx = max(0, end_idx_exclusive - lookback)
    window = df.iloc[start_idx:end_idx_exclusive]
    if len(window) < 3:
        return TrendContext.UNKNOWN

    closes = window["close"].to_numpy(dtype=float)
    atr_val = float(window["atr"].iloc[-1])
    if atr_val <= 1e-12:
        return TrendContext.SIDEWAYS

    net_move_atr = (closes[-1] - closes[0]) / atr_val
    x = np.arange(len(closes), dtype=float)
    slope = float(np.polyfit(x, closes, 1)[0])
    total_slope_atr = (slope * (len(closes) - 1)) / atr_val

    half = max(2, len(closes) // 2)
    early_mean = float(np.mean(closes[:half]))
    late_mean = float(np.mean(closes[-half:]))

    if net_move_atr >= min_atr_move and total_slope_atr >= 0.5 * min_atr_move and late_mean > early_mean:
        return TrendContext.UPTREND
    if net_move_atr <= -min_atr_move and total_slope_atr <= -0.5 * min_atr_move and late_mean < early_mean:
        return TrendContext.DOWNTREND
    return TrendContext.SIDEWAYS


def detect_causal_sr_context(
    df: pd.DataFrame,
    pattern_start_idx: int,
    pattern_end_idx_inclusive: int,
    lookback: int = 60,
    pivot_left: int = 3,
    pivot_right: int = 3,
    tolerance_atr: float = 0.35,
) -> tuple[SRContext, Optional[float], Optional[float]]:
    """
    Identify support & resistance levels strictly from completed pivots PRIOR to
    `pattern_start_idx`, ensuring zero future information is used.
    """
    if pattern_start_idx <= pivot_left + pivot_right:
        return SRContext.NONE, None, None

    history_start = max(0, pattern_start_idx - lookback)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)

    supports: list[float] = []
    resistances: list[float] = []

    # Pivot at index j is only confirmed once j + pivot_right < pattern_start_idx
    max_pivot_idx = pattern_start_idx - 1 - pivot_right
    min_pivot_idx = history_start + pivot_left
    for j in range(min_pivot_idx, max_pivot_idx + 1):
        left_h = highs[j - pivot_left : j]
        right_h = highs[j + 1 : j + pivot_right + 1]
        if highs[j] >= np.max(left_h) and highs[j] >= np.max(right_h):
            resistances.append(float(highs[j]))

        left_l = lows[j - pivot_left : j]
        right_l = lows[j + 1 : j + pivot_right + 1]
        if lows[j] <= np.min(left_l) and lows[j] <= np.min(right_l):
            supports.append(float(lows[j]))

    # Fallback to prior rolling window extrema if too few confirmed swing pivots exist
    if not supports:
        supports.append(float(np.min(lows[history_start:pattern_start_idx])))
    if not resistances:
        resistances.append(float(np.max(highs[history_start:pattern_start_idx])))

    pat_slice = df.iloc[pattern_start_idx : pattern_end_idx_inclusive + 1]
    pat_low = float(pat_slice["low"].min())
    pat_high = float(pat_slice["high"].max())
    pat_close = float(pat_slice["close"].iloc[-1])
    atr_val = float(pat_slice["atr"].iloc[-1])
    tol = max(atr_val * tolerance_atr, 1e-6)

    nearest_support = min(supports, key=lambda lv: min(abs(pat_low - lv), abs(pat_close - lv)))
    nearest_resistance = min(resistances, key=lambda lv: min(abs(pat_high - lv), abs(pat_close - lv)))

    at_support = (
        abs(pat_low - nearest_support) <= tol or abs(pat_close - nearest_support) <= tol
    )
    at_resistance = (
        abs(pat_high - nearest_resistance) <= tol or abs(pat_close - nearest_resistance) <= tol
    )

    if at_support and at_resistance:
        ctx = SRContext.NEAR_BOTH
    elif at_support:
        ctx = SRContext.AT_SUPPORT
    elif at_resistance:
        ctx = SRContext.AT_RESISTANCE
    else:
        ctx = SRContext.NONE

    return ctx, nearest_support, nearest_resistance

