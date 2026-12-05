"""Trend-based strategy modules: Trend Following, Trend Pullback, Momentum Continuation."""

from __future__ import annotations

from quant_ai.analysis.candle_models import PatternDirection
from quant_ai.analysis.market_structure import StructureBias
from quant_ai.analysis.regime import MarketDirection, MarketRegime
from quant_ai.config import Timeframe
from quant_ai.mt5.models import OrderSide
from quant_ai.risk.stop_loss import SLMethod
from quant_ai.risk.take_profit import TPMethod
from quant_ai.strategies.base_strategy import BaseStrategy, StrategyContext, StrategyEvaluation


class TrendFollowingStrategy(BaseStrategy):
    name = "Trend Following"
    primary_timeframe = Timeframe.M15
    compatible_regimes = (MarketRegime.STRONG_BULLISH, MarketRegime.STRONG_BEARISH)
    max_holding_minutes = 24 * 60

    def _evaluate_setup(self, ctx: StrategyContext) -> StrategyEvaluation:
        intel = ctx.intelligence
        ind = intel.timeframe_summaries[self.primary_timeframe.value].indicators
        assert ind is not None
        ms = intel.market_structure.get(self.primary_timeframe.value)

        adx = ind.adx or 0.0
        if adx < 22.0:
            return self._reject(self.name, self.compatible_regimes, f"M15 ADX={adx:.1f} < 22.0")

        if intel.market_direction == MarketDirection.BULLISH:
            if ind.ema_20 is None or ind.ema_50 is None or not (ind.close > ind.ema_20 > ind.ema_50):
                return self._reject(self.name, self.compatible_regimes, "M15 price/EMA20/EMA50 not bullishly stacked")
            if ms and ms.bias == StructureBias.BEARISH:
                return self._reject(self.name, self.compatible_regimes, "M15 structure bearish conflicts with HTF")
            if ind.rsi_14 is not None and ind.rsi_14 > 75.0:
                return self._reject(self.name, self.compatible_regimes, f"RSI={ind.rsi_14:.1f} overextended > 75")

            pat = self._has_confirmed_candle(intel.candlestick_patterns, PatternDirection.BULLISH)
            reasons = [
                f"HTF & M15 aligned BULLISH (ADX={adx:.1f}, trend_str={intel.trend_strength:.1f})",
                "M15 close > EMA20 > EMA50",
            ]
            if pat:
                reasons.append(f"Candlestick support: {pat.pattern_name} ({pat.timeframe})")
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.BUY,
                confidence_score=min(95.0, intel.trend_strength + (10.0 if pat else 0.0)),
                supporting_reasons=reasons,
                invalidation_condition="Close below M15 swing low or bearish CHoCH",
                sl_method=SLMethod.HYBRID_STRUCTURE_ATR,
                tp_method=TPMethod.FIXED_RR,
                structure_sl=ms.last_swing_low if ms else None,
            )

        if intel.market_direction == MarketDirection.BEARISH:
            if ind.ema_20 is None or ind.ema_50 is None or not (ind.close < ind.ema_20 < ind.ema_50):
                return self._reject(self.name, self.compatible_regimes, "M15 price/EMA20/EMA50 not bearishly stacked")
            if ms and ms.bias == StructureBias.BULLISH:
                return self._reject(self.name, self.compatible_regimes, "M15 structure bullish conflicts with HTF")
            if ind.rsi_14 is not None and ind.rsi_14 < 25.0:
                return self._reject(self.name, self.compatible_regimes, f"RSI={ind.rsi_14:.1f} overextended < 25")

            pat = self._has_confirmed_candle(intel.candlestick_patterns, PatternDirection.BEARISH)
            reasons = [
                f"HTF & M15 aligned BEARISH (ADX={adx:.1f}, trend_str={intel.trend_strength:.1f})",
                "M15 close < EMA20 < EMA50",
            ]
            if pat:
                reasons.append(f"Candlestick support: {pat.pattern_name} ({pat.timeframe})")
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.SELL,
                confidence_score=min(95.0, intel.trend_strength + (10.0 if pat else 0.0)),
                supporting_reasons=reasons,
                invalidation_condition="Close above M15 swing high or bullish CHoCH",
                sl_method=SLMethod.HYBRID_STRUCTURE_ATR,
                tp_method=TPMethod.FIXED_RR,
                structure_sl=ms.last_swing_high if ms else None,
            )

        return self._reject(self.name, self.compatible_regimes, "Market direction is NEUTRAL")


class TrendPullbackStrategy(BaseStrategy):
    name = "Trend Pullback"
    primary_timeframe = Timeframe.M15
    compatible_regimes = (
        MarketRegime.STRONG_BULLISH,
        MarketRegime.WEAK_BULLISH,
        MarketRegime.STRONG_BEARISH,
        MarketRegime.WEAK_BEARISH,
    )
    max_holding_minutes = 18 * 60

    def _evaluate_setup(self, ctx: StrategyContext) -> StrategyEvaluation:
        intel = ctx.intelligence
        ind = intel.timeframe_summaries[self.primary_timeframe.value].indicators
        assert ind is not None
        atr = ind.atr_14 or 0.0
        if atr <= 1e-12 or ind.ema_20 is None or ind.ema_50 is None:
            return self._reject(self.name, self.compatible_regimes, "Missing EMA/ATR for pullback check")

        ms = intel.market_structure.get(self.primary_timeframe.value)

        if intel.market_direction == MarketDirection.BULLISH:
            near_ema = abs(ind.close - ind.ema_20) <= 0.75 * atr or abs(ind.close - ind.ema_50) <= 0.75 * atr
            if not near_ema or ind.close < ind.ema_50 - 0.5 * atr:
                return self._reject(self.name, self.compatible_regimes, "Price is not in EMA20/50 bullish pullback zone")
            pat = self._has_confirmed_candle(intel.candlestick_patterns, PatternDirection.BULLISH)
            if not pat and (ind.macd_hist is None or ind.macd_hist <= 0):
                return self._reject(self.name, self.compatible_regimes, "Awaiting bullish pullback confirmation candle or MACD turn")

            reasons = [
                f"Bullish HTF pullback to EMA zone (EMA20={ind.ema_20:.5f}, EMA50={ind.ema_50:.5f})",
            ]
            if pat:
                reasons.append(f"Confirmed by {pat.pattern_name}")
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.BUY,
                confidence_score=74.0 + (12.0 if pat else 0.0),
                supporting_reasons=reasons,
                invalidation_condition="Decisive close below EMA50 / pullback low",
                sl_method=SLMethod.HYBRID_STRUCTURE_ATR,
                tp_method=TPMethod.SWING if (ms and ms.last_swing_high) else TPMethod.FIXED_RR,
                structure_sl=ms.last_swing_low if ms else None,
                tp_target=ms.last_swing_high if ms else None,
            )

        if intel.market_direction == MarketDirection.BEARISH:
            near_ema = abs(ind.close - ind.ema_20) <= 0.75 * atr or abs(ind.close - ind.ema_50) <= 0.75 * atr
            if not near_ema or ind.close > ind.ema_50 + 0.5 * atr:
                return self._reject(self.name, self.compatible_regimes, "Price is not in EMA20/50 bearish pullback zone")
            pat = self._has_confirmed_candle(intel.candlestick_patterns, PatternDirection.BEARISH)
            if not pat and (ind.macd_hist is None or ind.macd_hist >= 0):
                return self._reject(self.name, self.compatible_regimes, "Awaiting bearish pullback confirmation candle or MACD turn")

            reasons = [
                f"Bearish HTF pullback to EMA zone (EMA20={ind.ema_20:.5f}, EMA50={ind.ema_50:.5f})",
            ]
            if pat:
                reasons.append(f"Confirmed by {pat.pattern_name}")
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.SELL,
                confidence_score=74.0 + (12.0 if pat else 0.0),
                supporting_reasons=reasons,
                invalidation_condition="Decisive close above EMA50 / pullback high",
                sl_method=SLMethod.HYBRID_STRUCTURE_ATR,
                tp_method=TPMethod.SWING if (ms and ms.last_swing_low) else TPMethod.FIXED_RR,
                structure_sl=ms.last_swing_high if ms else None,
                tp_target=ms.last_swing_low if ms else None,
            )

        return self._reject(self.name, self.compatible_regimes, "Market direction is NEUTRAL")


class MomentumContinuationStrategy(BaseStrategy):
    name = "Momentum Continuation"
    primary_timeframe = Timeframe.M15
    compatible_regimes = (MarketRegime.STRONG_BULLISH, MarketRegime.STRONG_BEARISH)
    max_holding_minutes = 12 * 60

    def _evaluate_setup(self, ctx: StrategyContext) -> StrategyEvaluation:
        intel = ctx.intelligence
        ind = intel.timeframe_summaries[self.primary_timeframe.value].indicators
        assert ind is not None
        adx = ind.adx or 0.0
        rsi = ind.rsi_14 or 50.0
        macd_h = ind.macd_hist or 0.0

        if adx < 25.0:
            return self._reject(self.name, self.compatible_regimes, f"ADX={adx:.1f} < 25.0")

        if intel.market_direction == MarketDirection.BULLISH:
            if not (52.0 <= rsi <= 72.0 and macd_h > 0.0):
                return self._reject(self.name, self.compatible_regimes, f"Momentum filters not bullish (RSI={rsi:.1f}, MACD_hist={macd_h:.6f})")
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.BUY,
                confidence_score=min(92.0, 60.0 + adx * 0.8),
                supporting_reasons=[
                    f"Strong bullish momentum ADX={adx:.1f}, RSI={rsi:.1f}, MACD_hist>0",
                ],
                invalidation_condition="MACD histogram turns negative or close < EMA20",
                sl_method=SLMethod.ATR,
                tp_method=TPMethod.FIXED_RR,
                atr_sl_mult=1.4,
            )

        if intel.market_direction == MarketDirection.BEARISH:
            if not (28.0 <= rsi <= 48.0 and macd_h < 0.0):
                return self._reject(self.name, self.compatible_regimes, f"Momentum filters not bearish (RSI={rsi:.1f}, MACD_hist={macd_h:.6f})")
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.SELL,
                confidence_score=min(92.0, 60.0 + adx * 0.8),
                supporting_reasons=[
                    f"Strong bearish momentum ADX={adx:.1f}, RSI={rsi:.1f}, MACD_hist<0",
                ],
                invalidation_condition="MACD histogram turns positive or close > EMA20",
                sl_method=SLMethod.ATR,
                tp_method=TPMethod.FIXED_RR,
                atr_sl_mult=1.4,
            )

        return self._reject(self.name, self.compatible_regimes, "Neutral direction")

