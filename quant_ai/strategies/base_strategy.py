"""Base classes and shared contracts for QUANT AI strategy modules."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from enum import Enum
from typing import Mapping, Optional

import pandas as pd
from pydantic import BaseModel, Field

from quant_ai.analysis.candle_models import CandlestickPatternSignal, ConfirmationStatus, PatternDirection
from quant_ai.analysis.market_intelligence import MarketIntelligenceReport
from quant_ai.analysis.news_filter import NewsFilterResult
from quant_ai.analysis.regime import MarketDirection, MarketRegime
from quant_ai.config import Timeframe
from quant_ai.mt5.models import OrderSide, SymbolSpecification
from quant_ai.risk.exposure import OpenRiskPosition
from quant_ai.risk.risk_guard import AccountRiskState, RiskValidationResult
from quant_ai.risk.stop_loss import SLMethod, StopLossEngine
from quant_ai.risk.take_profit import TPMethod, TakeProfitEngine


class DecisionAction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    NO_TRADE = "NO_TRADE"


class OrderTypeChoice(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"


class StrategyContext(BaseModel):
    """All causal inputs available to strategies at decision timestamp `as_of_utc`."""

    model_config = {"arbitrary_types_allowed": True}

    symbol: str
    as_of_utc: datetime
    candles_by_tf: Mapping[Timeframe, pd.DataFrame]
    intelligence: MarketIntelligenceReport
    spec: SymbolSpecification
    bid: float
    ask: float
    spread_pips: float
    news_result: NewsFilterResult
    account_state: AccountRiskState
    open_positions: list[OpenRiskPosition] = Field(default_factory=list)


class StrategyEvaluation(BaseModel):
    """Outcome of evaluating a single strategy against current market intelligence."""

    strategy_name: str
    compatible_regimes: list[MarketRegime]
    setup_detected: bool
    action: DecisionAction = DecisionAction.NO_TRADE
    order_type: OrderTypeChoice = OrderTypeChoice.MARKET
    entry_price: Optional[float] = None
    sl_price: Optional[float] = None
    tp_price: Optional[float] = None
    tp1_price: Optional[float] = None
    risk_reward: Optional[float] = None
    confidence_score: float = Field(default=0.0, ge=0.0, le=100.0)
    max_holding_minutes: int = 24 * 60
    invalidation_condition: str = ""
    supporting_reasons: list[str] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)


class TradeDecision(BaseModel):
    """Unified output of EntryDecisionEngine (never executes orders when execution_enabled=False)."""

    symbol: str
    as_of_utc: datetime
    action: DecisionAction
    selected_strategy: Optional[str] = None
    order_type: OrderTypeChoice = OrderTypeChoice.MARKET
    entry_price: Optional[float] = None
    sl_price: Optional[float] = None
    tp_price: Optional[float] = None
    tp1_price: Optional[float] = None
    risk_reward: Optional[float] = None
    lot_size: float = 0.0
    risk_amount: float = 0.0
    risk_pct: float = 0.0
    execution_enabled: bool = False
    invalidation_condition: Optional[str] = None
    max_holding_minutes: Optional[int] = None
    accepted_reasons: list[str] = Field(default_factory=list)
    rejected_reasons: list[str] = Field(default_factory=list)
    risk_validation: Optional[RiskValidationResult] = None
    evaluated_strategies: list[StrategyEvaluation] = Field(default_factory=list)


class BaseStrategy(ABC):
    """Abstract base class for all deterministic QUANT AI trading strategies."""

    name: str = "Base Strategy"
    primary_timeframe: Timeframe = Timeframe.M15
    compatible_regimes: tuple[MarketRegime, ...] = ()
    max_spread_pips: float = 2.5
    min_risk_reward: float = 1.5
    target_rr: float = 2.0
    max_holding_minutes: int = 24 * 60

    def __init__(self) -> None:
        self._sl_engine = StopLossEngine()
        self._tp_engine = TakeProfitEngine()

    def evaluate(self, ctx: StrategyContext) -> StrategyEvaluation:
        """Run common pre-filters (regime, spread, news, data) then strategy rules."""
        intel = ctx.intelligence
        rejections: list[str] = []

        if not ctx.news_result.allowed:
            rejections.append(ctx.news_result.reason or "Blocked by news filter")

        if ctx.spread_pips > self.max_spread_pips:
            rejections.append(
                f"Spread {ctx.spread_pips:.2f} > strategy max {self.max_spread_pips:.2f} pips"
            )

        if not intel.should_trade and intel.no_trade_conditions:
            rejections.extend(intel.no_trade_conditions)

        if self.compatible_regimes and intel.market_regime not in self.compatible_regimes:
            rejections.append(
                f"Regime {intel.market_regime.value} not in compatible {[r.value for r in self.compatible_regimes]}"
            )

        setup_tf_key = self.primary_timeframe.value
        if setup_tf_key not in intel.timeframe_summaries or intel.timeframe_summaries[setup_tf_key].indicators is None:
            rejections.append(f"Missing indicator summary for {setup_tf_key}")

        if rejections:
            return StrategyEvaluation(
                strategy_name=self.name,
                compatible_regimes=list(self.compatible_regimes),
                setup_detected=False,
                action=DecisionAction.NO_TRADE,
                max_holding_minutes=self.max_holding_minutes,
                rejection_reasons=list(dict.fromkeys(rejections)),
            )

        return self._evaluate_setup(ctx)

    @abstractmethod
    def _evaluate_setup(self, ctx: StrategyContext) -> StrategyEvaluation:
        """Implement strategy-specific BUY / SELL / NO_TRADE logic."""

    def _build_trade_proposal(
        self,
        ctx: StrategyContext,
        side: OrderSide,
        confidence_score: float,
        supporting_reasons: list[str],
        invalidation_condition: str,
        sl_method: SLMethod = SLMethod.HYBRID_STRUCTURE_ATR,
        tp_method: TPMethod = TPMethod.FIXED_RR,
        swing_sl: Optional[float] = None,
        structure_sl: Optional[float] = None,
        tp_target: Optional[float] = None,
        atr_sl_mult: float = 1.5,
    ) -> StrategyEvaluation:
        entry = ctx.ask if side == OrderSide.BUY else ctx.bid
        setup_summ = ctx.intelligence.timeframe_summaries.get(self.primary_timeframe.value)
        atr = (
            setup_summ.indicators.atr_14
            if setup_summ and setup_summ.indicators and setup_summ.indicators.atr_14
            else 0.0
        )

        sl_res = self._sl_engine.calculate(
            side=side,
            entry_price=entry,
            atr=atr,
            spec=ctx.spec,
            method=sl_method,
            swing_level=swing_sl,
            structure_level=structure_sl,
            atr_multiplier=atr_sl_mult,
        )
        tp_res = self._tp_engine.calculate(
            side=side,
            entry_price=entry,
            sl_price=sl_res.price,
            atr=atr,
            spec=ctx.spec,
            min_risk_reward=self.min_risk_reward,
            target_rr=self.target_rr,
            method=tp_method,
            swing_target=tp_target if tp_method == TPMethod.SWING else None,
            liquidity_target=tp_target if tp_method == TPMethod.LIQUIDITY else None,
            structure_target=tp_target if tp_method == TPMethod.STRUCTURE else None,
        )

        if tp_res.risk_reward + 1e-9 < self.min_risk_reward:
            return StrategyEvaluation(
                strategy_name=self.name,
                compatible_regimes=list(self.compatible_regimes),
                setup_detected=False,
                action=DecisionAction.NO_TRADE,
                rejection_reasons=[
                    f"Risk/Reward {tp_res.risk_reward:.2f} below minimum {self.min_risk_reward:.2f}"
                ],
            )

        action = DecisionAction.BUY if side == OrderSide.BUY else DecisionAction.SELL
        return StrategyEvaluation(
            strategy_name=self.name,
            compatible_regimes=list(self.compatible_regimes),
            setup_detected=True,
            action=action,
            order_type=OrderTypeChoice.MARKET,
            entry_price=entry,
            sl_price=sl_res.price,
            tp_price=tp_res.tp_price,
            tp1_price=tp_res.tp1_partial_price,
            risk_reward=tp_res.risk_reward,
            confidence_score=round(min(100.0, max(0.0, confidence_score)), 2),
            max_holding_minutes=self.max_holding_minutes,
            invalidation_condition=invalidation_condition,
            supporting_reasons=supporting_reasons + [sl_res.rationale, tp_res.rationale],
        )

    @staticmethod
    def _has_confirmed_candle(
        patterns: list[CandlestickPatternSignal],
        direction: PatternDirection,
        min_strength: float = 55.0,
    ) -> Optional[CandlestickPatternSignal]:
        for pat in patterns:
            if pat.direction != direction:
                continue
            if pat.strength_score < min_strength:
                continue
            if pat.confirmation_status != ConfirmationStatus.INVALIDATED:
                return pat
        return None

    @staticmethod
    def _reject(name: str, regimes: tuple[MarketRegime, ...], reason: str) -> StrategyEvaluation:
        return StrategyEvaluation(
            strategy_name=name,
            compatible_regimes=list(regimes),
            setup_detected=False,
            action=DecisionAction.NO_TRADE,
            rejection_reasons=[reason],
        )

