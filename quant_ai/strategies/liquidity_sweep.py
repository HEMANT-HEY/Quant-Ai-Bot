"""Smart Money Concepts strategies: Liquidity Sweep Reversal, Order Block Retest, FVG Retest."""

from __future__ import annotations

from quant_ai.analysis.candle_models import PatternDirection
from quant_ai.analysis.regime import MarketDirection, MarketRegime
from quant_ai.analysis.smc import SMCDirection, ZoneDealingSide
from quant_ai.config import Timeframe
from quant_ai.mt5.models import OrderSide
from quant_ai.risk.stop_loss import SLMethod
from quant_ai.risk.take_profit import TPMethod
from quant_ai.strategies.base_strategy import BaseStrategy, StrategyContext, StrategyEvaluation


class LiquiditySweepReversalStrategy(BaseStrategy):
    name = "Liquidity Sweep Reversal"
    primary_timeframe = Timeframe.M15
    compatible_regimes = (
        MarketRegime.STRONG_BULLISH,
        MarketRegime.WEAK_BULLISH,
        MarketRegime.STRONG_BEARISH,
        MarketRegime.WEAK_BEARISH,
        MarketRegime.SIDEWAYS,
    )
    max_holding_minutes = 16 * 60

    def _evaluate_setup(self, ctx: StrategyContext) -> StrategyEvaluation:
        intel = ctx.intelligence
        smc = intel.liquidity_information.smc_by_timeframe.get(self.primary_timeframe.value)
        if smc is None or not smc.liquidity_sweeps:
            return self._reject(self.name, self.compatible_regimes, "No recent M15 liquidity sweep")

        latest_sweep = smc.liquidity_sweeps[-1]
        if latest_sweep.side == "SSL_SWEEP":
            if intel.market_regime == MarketRegime.STRONG_BEARISH:
                return self._reject(self.name, self.compatible_regimes, "Refusing counter-trend BUY sweep in STRONG_BEARISH regime")
            if intel.market_direction == MarketDirection.BEARISH and smc.choch_count == 0:
                return self._reject(self.name, self.compatible_regimes, "SSL sweep against bearish HTF lacks CHoCH reversal")
            pat = self._has_confirmed_candle(intel.candlestick_patterns, PatternDirection.BULLISH)
            if not pat:
                return self._reject(self.name, self.compatible_regimes, "SSL sweep awaits bullish reversal candle confirmation")
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.BUY,
                confidence_score=82.0,
                supporting_reasons=[
                    f"Sell-side liquidity sweep @ {latest_sweep.swept_level:.5f} ({latest_sweep.source_kind})",
                    f"Confirmed by {pat.pattern_name}",
                ],
                invalidation_condition=f"Close below sweep wick extreme {latest_sweep.wick_extreme:.5f}",
                sl_method=SLMethod.SWING,
                tp_method=TPMethod.LIQUIDITY if smc.pdh else TPMethod.FIXED_RR,
                swing_sl=latest_sweep.wick_extreme,
                tp_target=smc.pdh,
            )

        if latest_sweep.side == "BSL_SWEEP":
            if intel.market_regime == MarketRegime.STRONG_BULLISH:
                return self._reject(self.name, self.compatible_regimes, "Refusing counter-trend SELL sweep in STRONG_BULLISH regime")
            if intel.market_direction == MarketDirection.BULLISH and smc.choch_count == 0:
                return self._reject(self.name, self.compatible_regimes, "BSL sweep against bullish HTF lacks CHoCH reversal")
            pat = self._has_confirmed_candle(intel.candlestick_patterns, PatternDirection.BEARISH)
            if not pat:
                return self._reject(self.name, self.compatible_regimes, "BSL sweep awaits bearish reversal candle confirmation")
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.SELL,
                confidence_score=82.0,
                supporting_reasons=[
                    f"Buy-side liquidity sweep @ {latest_sweep.swept_level:.5f} ({latest_sweep.source_kind})",
                    f"Confirmed by {pat.pattern_name}",
                ],
                invalidation_condition=f"Close above sweep wick extreme {latest_sweep.wick_extreme:.5f}",
                sl_method=SLMethod.SWING,
                tp_method=TPMethod.LIQUIDITY if smc.pdl else TPMethod.FIXED_RR,
                swing_sl=latest_sweep.wick_extreme,
                tp_target=smc.pdl,
            )

        return self._reject(self.name, self.compatible_regimes, "Unrecognized sweep side")


class OrderBlockRetestStrategy(BaseStrategy):
    name = "Order Block Retest"
    primary_timeframe = Timeframe.M15
    compatible_regimes = (
        MarketRegime.STRONG_BULLISH,
        MarketRegime.WEAK_BULLISH,
        MarketRegime.STRONG_BEARISH,
        MarketRegime.WEAK_BEARISH,
    )
    max_holding_minutes = 20 * 60

    def _evaluate_setup(self, ctx: StrategyContext) -> StrategyEvaluation:
        intel = ctx.intelligence
        smc = intel.liquidity_information.smc_by_timeframe.get(self.primary_timeframe.value)
        ind = intel.timeframe_summaries[self.primary_timeframe.value].indicators
        if smc is None or ind is None:
            return self._reject(self.name, self.compatible_regimes, "Missing SMC or indicator data")

        atr = ind.atr_14 or 0.0
        tol = 0.25 * atr

        if intel.market_direction == MarketDirection.BULLISH:
            if smc.current_zone == ZoneDealingSide.PREMIUM:
                return self._reject(self.name, self.compatible_regimes, "Price in PREMIUM zone; refusing bullish OB entry")
            tradable_obs = [
                ob for ob in smc.order_blocks
                if ob.direction == SMCDirection.BULLISH and ob.tradable and not ob.invalidated
            ]
            touching = [ob for ob in tradable_obs if (ob.low - tol) <= ind.close <= (ob.high + tol)]
            if not touching:
                return self._reject(self.name, self.compatible_regimes, "No tradable bullish Order Block currently retested")
            pat = self._has_confirmed_candle(intel.candlestick_patterns, PatternDirection.BULLISH)
            if not pat:
                return self._reject(self.name, self.compatible_regimes, "Bullish OB retest lacks bullish candle confirmation")
            ob = touching[-1]
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.BUY,
                confidence_score=80.0,
                supporting_reasons=[
                    f"Bullish Order Block retest [{ob.low:.5f}, {ob.high:.5f}] in {smc.current_zone.value}",
                    f"Confirmed by {pat.pattern_name}",
                ],
                invalidation_condition=f"Close below bullish Order Block low {ob.low:.5f}",
                sl_method=SLMethod.STRUCTURE,
                tp_method=TPMethod.FIXED_RR,
                structure_sl=ob.low,
            )

        if intel.market_direction == MarketDirection.BEARISH:
            if smc.current_zone == ZoneDealingSide.DISCOUNT:
                return self._reject(self.name, self.compatible_regimes, "Price in DISCOUNT zone; refusing bearish OB entry")
            tradable_obs = [
                ob for ob in smc.order_blocks
                if ob.direction == SMCDirection.BEARISH and ob.tradable and not ob.invalidated
            ]
            touching = [ob for ob in tradable_obs if (ob.low - tol) <= ind.close <= (ob.high + tol)]
            if not touching:
                return self._reject(self.name, self.compatible_regimes, "No tradable bearish Order Block currently retested")
            pat = self._has_confirmed_candle(intel.candlestick_patterns, PatternDirection.BEARISH)
            if not pat:
                return self._reject(self.name, self.compatible_regimes, "Bearish OB retest lacks bearish candle confirmation")
            ob = touching[-1]
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.SELL,
                confidence_score=80.0,
                supporting_reasons=[
                    f"Bearish Order Block retest [{ob.low:.5f}, {ob.high:.5f}] in {smc.current_zone.value}",
                    f"Confirmed by {pat.pattern_name}",
                ],
                invalidation_condition=f"Close above bearish Order Block high {ob.high:.5f}",
                sl_method=SLMethod.STRUCTURE,
                tp_method=TPMethod.FIXED_RR,
                structure_sl=ob.high,
            )

        return self._reject(self.name, self.compatible_regimes, "Market direction NEUTRAL")


class FVGRetestStrategy(BaseStrategy):
    name = "FVG Retest"
    primary_timeframe = Timeframe.M15
    compatible_regimes = (
        MarketRegime.STRONG_BULLISH,
        MarketRegime.WEAK_BULLISH,
        MarketRegime.STRONG_BEARISH,
        MarketRegime.WEAK_BEARISH,
    )
    max_holding_minutes = 16 * 60

    def _evaluate_setup(self, ctx: StrategyContext) -> StrategyEvaluation:
        intel = ctx.intelligence
        smc = intel.liquidity_information.smc_by_timeframe.get(self.primary_timeframe.value)
        ind = intel.timeframe_summaries[self.primary_timeframe.value].indicators
        if smc is None or ind is None:
            return self._reject(self.name, self.compatible_regimes, "Missing SMC or indicator data")

        atr = ind.atr_14 or 0.0
        tol = 0.2 * atr

        if intel.market_direction == MarketDirection.BULLISH:
            fvgs = [
                f for f in smc.fair_value_gaps
                if f.direction == SMCDirection.BULLISH and f.tradable and not f.invalidated
            ]
            touching = [f for f in fvgs if (f.low - tol) <= ind.close <= (f.high + tol)]
            if not touching:
                return self._reject(self.name, self.compatible_regimes, "No tradable bullish FVG currently retested")
            pat = self._has_confirmed_candle(intel.candlestick_patterns, PatternDirection.BULLISH)
            if not pat:
                return self._reject(self.name, self.compatible_regimes, "Bullish FVG retest lacks bullish candle confirmation")
            fvg = touching[-1]
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.BUY,
                confidence_score=77.0,
                supporting_reasons=[
                    f"Bullish FVG retest [{fvg.low:.5f}, {fvg.high:.5f}] + {pat.pattern_name}",
                ],
                invalidation_condition=f"Full close below bullish FVG low {fvg.low:.5f}",
                sl_method=SLMethod.HYBRID_STRUCTURE_ATR,
                tp_method=TPMethod.FIXED_RR,
                structure_sl=fvg.low,
            )

        if intel.market_direction == MarketDirection.BEARISH:
            fvgs = [
                f for f in smc.fair_value_gaps
                if f.direction == SMCDirection.BEARISH and f.tradable and not f.invalidated
            ]
            touching = [f for f in fvgs if (f.low - tol) <= ind.close <= (f.high + tol)]
            if not touching:
                return self._reject(self.name, self.compatible_regimes, "No tradable bearish FVG currently retested")
            pat = self._has_confirmed_candle(intel.candlestick_patterns, PatternDirection.BEARISH)
            if not pat:
                return self._reject(self.name, self.compatible_regimes, "Bearish FVG retest lacks bearish candle confirmation")
            fvg = touching[-1]
            return self._build_trade_proposal(
                ctx=ctx,
                side=OrderSide.SELL,
                confidence_score=77.0,
                supporting_reasons=[
                    f"Bearish FVG retest [{fvg.low:.5f}, {fvg.high:.5f}] + {pat.pattern_name}",
                ],
                invalidation_condition=f"Full close above bearish FVG high {fvg.high:.5f}",
                sl_method=SLMethod.HYBRID_STRUCTURE_ATR,
                tp_method=TPMethod.FIXED_RR,
                structure_sl=fvg.high,
            )

        return self._reject(self.name, self.compatible_regimes, "Market direction NEUTRAL")

