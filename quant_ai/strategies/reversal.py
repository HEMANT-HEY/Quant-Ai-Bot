"""Support/Resistance Reversal strategy module."""

from __future__ import annotations

from quant_ai.analysis.candle_models import PatternDirection
from quant_ai.analysis.regime import MarketRegime
from quant_ai.analysis.support_resistance import PriceActionEvent
from quant_ai.config import Timeframe
from quant_ai.mt5.models import OrderSide
from quant_ai.risk.stop_loss import SLMethod
from quant_ai.risk.take_profit import TPMethod
from quant_ai.strategies.base_strategy import BaseStrategy, StrategyContext, StrategyEvaluation


class SupportResistanceReversalStrategy(BaseStrategy):
    name = "Support/Resistance Reversal"
    primary_timeframe = Timeframe.M15
    compatible_regimes = (
        MarketRegime.WEAK_BULLISH,
        MarketRegime.WEAK_BEARISH,
        MarketRegime.SIDEWAYS,
        MarketRegime.CONSOLIDATION,
    )
    max_holding_minutes = 16 * 60

    def _evaluate_setup(self, ctx: StrategyContext) -> StrategyEvaluation:
        intel = ctx.intelligence
        sr = intel.key_support_resistance
        pa = sr.price_action_events

        bull_rej = (
            PriceActionEvent.REJECTION_LOW in pa
            or PriceActionEvent.FALSE_BREAKOUT_DOWN in pa
            or PriceActionEvent.RETEST_SUPPORT in pa
        )
        bear_rej = (
            PriceActionEvent.REJECTION_HIGH in pa
            or PriceActionEvent.FALSE_BREAKOUT_UP in pa
            or PriceActionEvent.RETEST_RESISTANCE in pa
        )

        if bull_rej:
            pat = self._has_confirmed_candle(intel.candlestick_patterns, PatternDirection.BULLISH)
            if not pat:
                return self._reject(self.name, self.compatible_regimes, "Support rejection lacks bullish candlestick confirmation")
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.BUY,
                confidence_score=78.0,
                supporting_reasons=[
                    f"Support rejection / false breakdown + {pat.pattern_name}",
                ],
                invalidation_condition="Close below rejected support swing low",
                sl_method=SLMethod.HYBRID_STRUCTURE_ATR,
                tp_method=TPMethod.STRUCTURE if sr.nearest_resistance else TPMethod.FIXED_RR,
                structure_sl=sr.nearest_support,
                tp_target=sr.nearest_resistance,
            )

        if bear_rej:
            pat = self._has_confirmed_candle(intel.candlestick_patterns, PatternDirection.BEARISH)
            if not pat:
                return self._reject(self.name, self.compatible_regimes, "Resistance rejection lacks bearish candlestick confirmation")
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.SELL,
                confidence_score=78.0,
                supporting_reasons=[
                    f"Resistance rejection / false breakout + {pat.pattern_name}",
                ],
                invalidation_condition="Close above rejected resistance swing high",
                sl_method=SLMethod.HYBRID_STRUCTURE_ATR,
                tp_method=TPMethod.STRUCTURE if sr.nearest_support else TPMethod.FIXED_RR,
                structure_sl=sr.nearest_resistance,
                tp_target=sr.nearest_support,
            )

        return self._reject(self.name, self.compatible_regimes, "No S/R rejection or false breakout detected")

