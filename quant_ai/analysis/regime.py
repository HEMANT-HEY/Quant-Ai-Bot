"""Market Regime Classification Engine for QUANT AI."""

from __future__ import annotations

from enum import Enum
from typing import Optional

import pandas as pd
from pydantic import BaseModel, Field

from quant_ai.analysis.indicators import IndicatorEngine, IndicatorSnapshot
from quant_ai.analysis.market_structure import MarketStructureAnalyzer, StructureBias
from quant_ai.analysis.volatility import VolatilityAnalyzer, VolatilityReport, VolatilityState


class MarketRegime(str, Enum):
    STRONG_BULLISH = "STRONG_BULLISH"
    WEAK_BULLISH = "WEAK_BULLISH"
    STRONG_BEARISH = "STRONG_BEARISH"
    WEAK_BEARISH = "WEAK_BEARISH"
    SIDEWAYS = "SIDEWAYS"
    CONSOLIDATION = "CONSOLIDATION"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"
    LOW_VOLATILITY = "LOW_VOLATILITY"


class MarketDirection(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"


class RegimeClassification(BaseModel):
    regime: MarketRegime
    secondary_regimes: list[MarketRegime] = Field(default_factory=list)
    direction: MarketDirection
    trend_strength_score: float = Field(ge=0.0, le=100.0)
    adx: Optional[float] = None
    plus_di: Optional[float] = None
    minus_di: Optional[float] = None
    ema_alignment: str
    volatility_state: VolatilityState
    rationale: str


class MarketRegimeClassifier:
    """
    Classifies market regime causally from indicators, market structure, and volatility.
    """

    def __init__(self) -> None:
        self._ind = IndicatorEngine()
        self._ms = MarketStructureAnalyzer()
        self._vol = VolatilityAnalyzer()

    def classify(
        self,
        df: pd.DataFrame,
        timeframe: str = "H1",
        ind_snapshot: Optional[IndicatorSnapshot] = None,
        vol_report: Optional[VolatilityReport] = None,
    ) -> RegimeClassification:
        if df is None or len(df) < 10:
            return RegimeClassification(
                regime=MarketRegime.CONSOLIDATION,
                direction=MarketDirection.NEUTRAL,
                trend_strength_score=0.0,
                ema_alignment="INSUFFICIENT_DATA",
                volatility_state=VolatilityState.NORMAL,
                rationale="Insufficient historical candles for regime classification",
            )

        snap = ind_snapshot or self._ind.latest_snapshot(df)
        vol = vol_report or self._vol.analyze(df)
        ms = self._ms.analyze(df, timeframe=timeframe)

        adx = snap.adx if snap.adx is not None else 15.0
        pdi = snap.plus_di if snap.plus_di is not None else 0.0
        mdi = snap.minus_di if snap.minus_di is not None else 0.0
        e20 = snap.ema_20 or snap.close
        e50 = snap.ema_50 or snap.close
        e200 = snap.ema_200 or snap.close

        bull_stack = snap.close > e20 > e50 and e50 >= e200
        bear_stack = snap.close < e20 < e50 and e50 <= e200
        partial_bull = snap.close > e20 and e20 >= e50
        partial_bear = snap.close < e20 and e20 <= e50

        if bull_stack:
            ema_align = "BULLISH_STACK"
        elif bear_stack:
            ema_align = "BEARISH_STACK"
        elif partial_bull:
            ema_align = "BULLISH_PARTIAL"
        elif partial_bear:
            ema_align = "BEARISH_PARTIAL"
        else:
            ema_align = "MIXED"

        # Trend strength score (0-100)
        adx_score = min(50.0, max(0.0, (adx - 10.0) / 30.0 * 50.0))
        stack_score = 25.0 if (bull_stack or bear_stack) else (15.0 if (partial_bull or partial_bear) else 0.0)
        struct_score = 25.0 if ms.bias != StructureBias.RANGING else 5.0
        di_gap_bonus = min(10.0, abs(pdi - mdi) / 2.5)
        trend_strength = round(min(100.0, adx_score + stack_score + struct_score * 0.6 + di_gap_bonus), 2)

        secondary: list[MarketRegime] = []
        if vol.state in (VolatilityState.HIGH, VolatilityState.EXTREME):
            secondary.append(MarketRegime.HIGH_VOLATILITY)
        elif vol.state == VolatilityState.LOW:
            secondary.append(MarketRegime.LOW_VOLATILITY)

        # Primary regime & direction
        if vol.state == VolatilityState.EXTREME and adx < 22.0:
            regime = MarketRegime.HIGH_VOLATILITY
            direction = MarketDirection.NEUTRAL
            rationale = f"Extreme ATR percentile ({vol.atr_percentile:.0f}%) with weak trend ADX={adx:.1f}"
        elif vol.is_compressing and adx < 20.0:
            regime = MarketRegime.CONSOLIDATION
            direction = MarketDirection.NEUTRAL
            rationale = f"Volatility compression (ATR pct={vol.atr_percentile:.0f}%) & low ADX={adx:.1f}"
        elif adx >= 25.0 and (bull_stack or (partial_bull and ms.bias == StructureBias.BULLISH)) and pdi > mdi:
            regime = MarketRegime.STRONG_BULLISH
            direction = MarketDirection.BULLISH
            rationale = f"ADX={adx:.1f} (+DI={pdi:.1f} > -DI={mdi:.1f}), {ema_align}, structure={ms.bias.value}"
        elif (partial_bull or ms.bias == StructureBias.BULLISH) and pdi >= mdi and adx >= 17.0:
            regime = MarketRegime.WEAK_BULLISH
            direction = MarketDirection.BULLISH
            rationale = f"Moderate bullish bias ADX={adx:.1f}, {ema_align}, structure={ms.bias.value}"
        elif adx >= 25.0 and (bear_stack or (partial_bear and ms.bias == StructureBias.BEARISH)) and mdi > pdi:
            regime = MarketRegime.STRONG_BEARISH
            direction = MarketDirection.BEARISH
            rationale = f"ADX={adx:.1f} (-DI={mdi:.1f} > +DI={pdi:.1f}), {ema_align}, structure={ms.bias.value}"
        elif (partial_bear or ms.bias == StructureBias.BEARISH) and mdi >= pdi and adx >= 17.0:
            regime = MarketRegime.WEAK_BEARISH
            direction = MarketDirection.BEARISH
            rationale = f"Moderate bearish bias ADX={adx:.1f}, {ema_align}, structure={ms.bias.value}"
        elif vol.state == VolatilityState.LOW:
            regime = MarketRegime.LOW_VOLATILITY
            direction = MarketDirection.NEUTRAL
            rationale = f"Low volatility environment (ATR pct={vol.atr_percentile:.0f}%, ADX={adx:.1f})"
        else:
            regime = MarketRegime.SIDEWAYS
            direction = MarketDirection.NEUTRAL
            rationale = f"Range-bound / sideways ADX={adx:.1f}, {ema_align}, structure={ms.bias.value}"

        return RegimeClassification(
            regime=regime,
            secondary_regimes=secondary,
            direction=direction,
            trend_strength_score=trend_strength,
            adx=round(adx, 2) if snap.adx is not None else None,
            plus_di=round(pdi, 2) if snap.plus_di is not None else None,
            minus_di=round(mdi, 2) if snap.minus_di is not None else None,
            ema_alignment=ema_align,
            volatility_state=vol.state,
            rationale=rationale,
        )

