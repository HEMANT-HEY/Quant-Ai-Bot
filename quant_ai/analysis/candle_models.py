"""Data models and configurable thresholds for the QUANT AI candlestick engine."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class PatternDirection(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"


class PatternArity(str, Enum):
    SINGLE = "SINGLE"
    TWO_CANDLE = "TWO_CANDLE"
    THREE_CANDLE = "THREE_CANDLE"


class TrendContext(str, Enum):
    UPTREND = "UPTREND"
    DOWNTREND = "DOWNTREND"
    SIDEWAYS = "SIDEWAYS"
    UNKNOWN = "UNKNOWN"


class SRContext(str, Enum):
    AT_SUPPORT = "AT_SUPPORT"
    AT_RESISTANCE = "AT_RESISTANCE"
    NEAR_BOTH = "NEAR_BOTH"
    NONE = "NONE"


class ConfirmationStatus(str, Enum):
    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    INVALIDATED = "INVALIDATED"


class CandlestickConfig(BaseModel):
    """Configurable mathematical thresholds for candlestick pattern recognition."""

    # Minimum range relative to ATR to ignore dead/flat ticks (set 0.0 to disable)
    min_range_atr_ratio: float = Field(default=0.15, ge=0.0, le=2.0)

    # Single-candle thresholds
    doji_body_ratio: float = Field(default=0.10, gt=0.0, le=0.25)
    dragonfly_lower_min_ratio: float = Field(default=0.65, gt=0.3, le=0.95)
    dragonfly_upper_max_ratio: float = Field(default=0.12, ge=0.0, le=0.3)
    gravestone_upper_min_ratio: float = Field(default=0.65, gt=0.3, le=0.95)
    gravestone_lower_max_ratio: float = Field(default=0.12, ge=0.0, le=0.3)
    long_legged_wick_min_ratio: float = Field(default=0.35, gt=0.1, le=0.49)

    hammer_max_body_ratio: float = Field(default=0.35, gt=0.05, le=0.5)
    hammer_wick_body_mult: float = Field(default=2.0, ge=1.5, le=5.0)
    hammer_main_wick_min_ratio: float = Field(default=0.55, gt=0.3, le=0.9)
    hammer_opp_wick_max_ratio: float = Field(default=0.15, ge=0.0, le=0.3)

    marubozu_min_body_ratio: float = Field(default=0.85, gt=0.6, le=1.0)
    marubozu_max_wick_ratio: float = Field(default=0.08, ge=0.0, le=0.2)

    pin_bar_min_wick_ratio: float = Field(default=0.60, gt=0.4, le=0.95)
    pin_bar_max_body_ratio: float = Field(default=0.28, gt=0.05, le=0.4)
    pin_bar_max_opp_wick_ratio: float = Field(default=0.15, ge=0.0, le=0.3)

    spinning_top_max_body_ratio: float = Field(default=0.30, gt=0.1, le=0.45)
    spinning_top_min_wick_ratio: float = Field(default=0.25, gt=0.05, le=0.45)

    # Two-candle thresholds
    strong_body_min_ratio: float = Field(default=0.45, gt=0.1, le=0.9)
    engulfing_min_prior_body_ratio: float = Field(default=0.15, ge=0.0, le=0.5)
    engulfing_tolerance_atr: float = Field(default=0.0, ge=0.0, le=0.25)
    harami_max_child_ratio: float = Field(default=0.65, gt=0.1, le=0.95)
    tweezer_tolerance_atr: float = Field(default=0.10, ge=0.0, le=0.5)
    matching_tolerance_atr: float = Field(default=0.10, ge=0.0, le=0.5)
    kicker_min_body_ratio: float = Field(default=0.55, gt=0.3, le=0.95)

    # Three-candle thresholds
    star_small_body_ratio: float = Field(default=0.30, gt=0.05, le=0.45)
    soldier_min_body_ratio: float = Field(default=0.55, gt=0.3, le=0.95)
    soldier_max_wick_ratio: float = Field(default=0.25, ge=0.0, le=0.45)

    # Causal context parameters
    atr_period: int = Field(default=14, ge=3, le=100)
    trend_lookback: int = Field(default=10, ge=3, le=100)
    trend_min_atr_move: float = Field(default=0.8, gt=0.0, le=10.0)
    sr_lookback: int = Field(default=60, ge=10, le=500)
    sr_pivot_left: int = Field(default=3, ge=1, le=20)
    sr_pivot_right: int = Field(default=3, ge=1, le=20)
    sr_tolerance_atr: float = Field(default=0.35, gt=0.0, le=2.0)

    # Confirmation & deduplication
    confirmation_window: int = Field(default=2, ge=1, le=10)
    deduplicate_overlapping: bool = Field(default=True)


class CandleMetrics(BaseModel):
    open: float
    high: float
    low: float
    close: float
    body_size: float
    upper_wick: float
    lower_wick: float
    candle_range: float
    body_ratio: float
    upper_wick_ratio: float
    lower_wick_ratio: float
    is_bullish: bool
    is_bearish: bool


class CandlestickPatternSignal(BaseModel):
    """
    Analytical candlestick pattern detection output.

    Note: `standalone_order_allowed` is permanently False — candlestick patterns
    never independently trigger trading orders.
    """

    symbol: str
    timeframe: str
    pattern_name: str
    arity: PatternArity
    direction: PatternDirection
    timestamp: datetime
    bar_index: int
    metrics: CandleMetrics
    preceding_trend: TrendContext
    sr_context: SRContext
    nearest_support: Optional[float] = None
    nearest_resistance: Optional[float] = None
    confirmation_rule: str
    confirmation_price: Optional[float] = None
    confirmation_status: ConfirmationStatus = ConfirmationStatus.PENDING
    confirmed_at: Optional[datetime] = None
    strength_score: float = Field(ge=0.0, le=100.0)
    explanation: str
    standalone_order_allowed: bool = Field(default=False, frozen=True)

