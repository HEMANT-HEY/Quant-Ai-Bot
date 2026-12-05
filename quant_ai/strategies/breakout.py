"""Breakout/Retest and Range Trading strategies."""

from __future__ import annotations

from quant_ai.analysis.candle_models import PatternDirection
from quant_ai.analysis.regime import MarketDirection, MarketRegime
from quant_ai.analysis.support_resistance import PriceActionEvent
from quant_ai.config import Timeframe
from quant_ai.mt5.models import OrderSide
from quant_ai.risk.stop_loss import SLMethod
from quant_ai.risk.take_profit import TPMethod
from quant_ai.strategies.base_strategy import BaseStrategy, StrategyContext, StrategyEvaluation


class BreakoutRetestStrategy(BaseStrategy):
    name = "Breakout and Retest"
    primary_timeframe = Timeframe.M15
    compatible_regimes = (
        MarketRegime.STRONG_BULLISH,
        MarketRegime.WEAK_BULLISH,
        MarketRegime.STRONG_BEARISH,
        MarketRegime.WEAK_BEARISH,
        MarketRegime.CONSOLIDATION,
    )
    max_holding_minutes = 16 * 60

    def _evaluate_setup(self, ctx: StrategyContext) -> StrategyEvaluation:
        intel = ctx.intelligence
        sr = intel.key_support_resistance
        pa = sr.price_action_events

        bull_pa = PriceActionEvent.BREAKOUT_UP in pa or PriceActionEvent.RETEST_SUPPORT in pa
        bear_pa = PriceActionEvent.BREAKOUT_DOWN in pa or PriceActionEvent.RETEST_RESISTANCE in pa

        if bull_pa and intel.market_direction != MarketDirection.BEARISH:
            if PriceActionEvent.FALSE_BREAKOUT_UP in pa:
                return self._reject(self.name, self.compatible_regimes, "Bullish breakout flagged as false breakout")
            pat = self._has_confirmed_candle(intel.candlestick_patterns, PatternDirection.BULLISH)
            reasons = [f"Bullish breakout/retest price action ({[e.value for e in pa]})"]
            if pat:
                reasons.append(f"Confirmed by {pat.pattern_name}")
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.BUY,
                confidence_score=76.0 + (8.0 if pat else 0.0),
                supporting_reasons=reasons,
                invalidation_condition="Price closes back inside broken resistance zone",
                sl_method=SLMethod.HYBRID_STRUCTURE_ATR,
                tp_method=TPMethod.FIXED_RR,
                structure_sl=sr.nearest_support,
            )

        if bear_pa and intel.market_direction != MarketDirection.BULLISH:
            if PriceActionEvent.FALSE_BREAKOUT_DOWN in pa:
                return self._reject(self.name, self.compatible_regimes, "Bearish breakdown flagged as false breakout")
            pat = self._has_confirmed_candle(intel.candlestick_patterns, PatternDirection.BEARISH)
            reasons = [f"Bearish breakdown/retest price action ({[e.value for e in pa]})"]
            if pat:
                reasons.append(f"Confirmed by {pat.pattern_name}")
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.SELL,
                confidence_score=76.0 + (8.0 if pat else 0.0),
                supporting_reasons=reasons,
                invalidation_condition="Price closes back inside broken support zone",
                sl_method=SLMethod.HYBRID_STRUCTURE_ATR,
                tp_method=TPMethod.FIXED_RR,
                structure_sl=sr.nearest_resistance,
            )

        return self._reject(self.name, self.compatible_regimes, "No aligned breakout or retest setup")


class RangeTradingStrategy(BaseStrategy):
    name = "Range Trading"
    primary_timeframe = Timeframe.M15
    compatible_regimes = (
        MarketRegime.SIDEWAYS,
        MarketRegime.CONSOLIDATION,
        MarketRegime.LOW_VOLATILITY,
    )
    max_holding_minutes = 12 * 60

    def _evaluate_setup(self, ctx: StrategyContext) -> StrategyEvaluation:
        intel = ctx.intelligence
        sr = intel.key_support_resistance
        ind = intel.timeframe_summaries[self.primary_timeframe.value].indicators
        assert ind is not None
        atr = ind.atr_14 or 0.0
        rsi = ind.rsi_14 or 50.0

        if (sr.range_width_atr or 0.0) < 2.2 or sr.nearest_support is None or sr.nearest_resistance is None:
            return self._reject(self.name, self.compatible_regimes, "Range too narrow (< 2.2 ATR) for clean R:R")

        near_sup = abs(ind.close - sr.nearest_support) <= 0.6 * atr
        near_res = abs(sr.nearest_resistance - ind.close) <= 0.6 * atr

        if near_sup and rsi <= 42.0:
            pat = self._has_confirmed_candle(intel.candlestick_patterns, PatternDirection.BULLISH)
            if not pat:
                return self._reject(self.name, self.compatible_regimes, "At range support but no bullish rejection candle")
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.BUY,
                confidence_score=74.0,
                supporting_reasons=[
                    f"Range support bounce @ {sr.nearest_support:.5f} (RSI={rsi:.1f}, {pat.pattern_name})",
                ],
                invalidation_condition="Decisive breakout close below range support",
                sl_method=SLMethod.STRUCTURE,
                tp_method=TPMethod.STRUCTURE,
                structure_sl=sr.nearest_support,
                tp_target=sr.nearest_resistance,
            )

        if near_res and rsi >= 58.0:
            pat = self._has_confirmed_candle(intel.candlestick_patterns, PatternDirection.BEARISH)
            if not pat:
                return self._reject(self.name, self.compatible_regimes, "At range resistance but no bearish rejection candle")
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.SELL,
                confidence_score=74.0,
                supporting_reasons=[
                    f"Range resistance rejection @ {sr.nearest_resistance:.5f} (RSI={rsi:.1f}, {pat.pattern_name})",
                ],
                invalidation_condition="Decisive breakout close above range resistance",
                sl_method=SLMethod.STRUCTURE,
                tp_method=TPMethod.STRUCTURE,
                structure_sl=sr.nearest_resistance,
                tp_target=sr.nearest_support,
            )

        return self._reject(self.name, self.compatible_regimes, "Price is in middle of range without boundary reversal")

