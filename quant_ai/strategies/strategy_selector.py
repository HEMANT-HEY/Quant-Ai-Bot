"""Strategy Selector and Entry Decision Engine for QUANT AI."""

from __future__ import annotations

from datetime import datetime
from typing import Iterable, Mapping, Optional, Sequence

import pandas as pd

from quant_ai.analysis.market_intelligence import MarketIntelligenceEngine, MarketIntelligenceReport
from quant_ai.analysis.news_filter import EconomicEvent, EconomicNewsFilter, NewsFilterResult
from quant_ai.config import Timeframe
from quant_ai.mt5.models import OrderSide, SymbolSpecification
from quant_ai.risk.exposure import OpenRiskPosition
from quant_ai.risk.risk_guard import AccountRiskState, RiskGuard
from quant_ai.strategies.base_strategy import (
    BaseStrategy,
    DecisionAction,
    StrategyContext,
    StrategyEvaluation,
    TradeDecision,
)
from quant_ai.strategies.breakout import BreakoutRetestStrategy, RangeTradingStrategy
from quant_ai.strategies.liquidity_sweep import (
    FVGRetestStrategy,
    LiquiditySweepReversalStrategy,
    OrderBlockRetestStrategy,
)
from quant_ai.strategies.reversal import SupportResistanceReversalStrategy
from quant_ai.strategies.trend import (
    MomentumContinuationStrategy,
    TrendFollowingStrategy,
    TrendPullbackStrategy,
)


def default_strategy_suite() -> list[BaseStrategy]:
    """Instantiate all 9 deterministic QUANT AI strategies."""
    return [
        TrendFollowingStrategy(),
        TrendPullbackStrategy(),
        MomentumContinuationStrategy(),
        BreakoutRetestStrategy(),
        SupportResistanceReversalStrategy(),
        LiquiditySweepReversalStrategy(),
        OrderBlockRetestStrategy(),
        FVGRetestStrategy(),
        RangeTradingStrategy(),
    ]


class EntryDecisionEngine:
    """
    Combines Market Intelligence, News Filter, Strategy Selection, and RiskGuard
    to produce an explainable BUY, SELL, or NO_TRADE decision.

    Execution remains disabled unless explicitly enabled in a live/demo phase.
    """

    def __init__(
        self,
        intelligence_engine: Optional[MarketIntelligenceEngine] = None,
        news_filter: Optional[EconomicNewsFilter] = None,
        risk_guard: Optional[RiskGuard] = None,
        strategies: Optional[Sequence[BaseStrategy]] = None,
        execution_enabled: bool = False,
    ) -> None:
        self.intelligence_engine = intelligence_engine or MarketIntelligenceEngine()
        self.news_filter = news_filter or EconomicNewsFilter()
        self.risk_guard = risk_guard or RiskGuard()
        self.strategies: list[BaseStrategy] = list(strategies) if strategies is not None else default_strategy_suite()
        self.execution_enabled = execution_enabled

    def decide(
        self,
        symbol: str,
        candles_by_tf: Mapping[Timeframe, pd.DataFrame],
        as_of_utc: datetime,
        spec: SymbolSpecification,
        bid: float,
        ask: float,
        spread_pips: float,
        account_state: AccountRiskState,
        open_positions: Iterable[OpenRiskPosition] = (),
        news_events: Optional[Iterable[EconomicEvent]] = None,
        calendar_available: bool = True,
        precomputed_intelligence: Optional[MarketIntelligenceReport] = None,
    ) -> TradeDecision:
        intel = precomputed_intelligence or self.intelligence_engine.analyze(
            symbol=symbol,
            candles_by_tf=candles_by_tf,
            as_of_utc=as_of_utc,
            current_spread_pips=spread_pips,
        )
        news_res: NewsFilterResult = self.news_filter.evaluate(
            symbol=symbol,
            at_utc=as_of_utc,
            events=news_events,
            calendar_available=calendar_available,
        )

        open_list = list(open_positions)
        ctx = StrategyContext(
            symbol=symbol,
            as_of_utc=as_of_utc,
            candles_by_tf=candles_by_tf,
            intelligence=intel,
            spec=spec,
            bid=bid,
            ask=ask,
            spread_pips=spread_pips,
            news_result=news_res,
            account_state=account_state,
            open_positions=open_list,
        )

        evaluations: list[StrategyEvaluation] = [s.evaluate(ctx) for s in self.strategies]
        candidates = [
            ev for ev in evaluations
            if ev.setup_detected and ev.action in (DecisionAction.BUY, DecisionAction.SELL)
        ]

        # Enforce HTF directional consistency in strong trends & detect strategy directional conflict
        from quant_ai.analysis.regime import MarketDirection, MarketRegime

        if intel.market_regime in (MarketRegime.STRONG_BULLISH, MarketRegime.STRONG_BEARISH):
            expected = DecisionAction.BUY if intel.market_direction == MarketDirection.BULLISH else DecisionAction.SELL
            candidates = [c for c in candidates if c.action == expected]

        actions_present = {c.action for c in candidates}
        if len(actions_present) > 1:
            return TradeDecision(
                symbol=symbol,
                as_of_utc=as_of_utc,
                action=DecisionAction.NO_TRADE,
                execution_enabled=self.execution_enabled,
                rejected_reasons=[
                    "Conflicting BUY and SELL strategy signals detected simultaneously; returning NO_TRADE."
                ],
                evaluated_strategies=evaluations,
            )

        if not candidates:
            all_rej = list(dict.fromkeys(r for ev in evaluations for r in ev.rejection_reasons))
            if not all_rej:
                all_rej = ["No strategy setup met entry criteria; returning NO_TRADE."]
            return TradeDecision(
                symbol=symbol,
                as_of_utc=as_of_utc,
                action=DecisionAction.NO_TRADE,
                execution_enabled=self.execution_enabled,
                rejected_reasons=all_rej,
                evaluated_strategies=evaluations,
            )

        # Rank candidates by confidence_score * (1 + min(0.5, (RR - 1.5) * 0.2))
        candidates.sort(
            key=lambda c: c.confidence_score * (1.0 + max(0.0, ((c.risk_reward or 1.5) - 1.5) * 0.2)),
            reverse=True,
        )

        risk_rejections: list[str] = []
        for cand in candidates:
            side = OrderSide.BUY if cand.action == DecisionAction.BUY else OrderSide.SELL
            assert cand.entry_price is not None and cand.sl_price is not None and cand.tp_price is not None

            risk_res = self.risk_guard.validate_trade(
                symbol=symbol,
                side=side,
                entry_price=cand.entry_price,
                sl_price=cand.sl_price,
                tp_price=cand.tp_price,
                spec=spec,
                account_state=account_state,
                open_positions=open_list,
            )
            if risk_res.approved and risk_res.position_size is not None:
                return TradeDecision(
                    symbol=symbol,
                    as_of_utc=as_of_utc,
                    action=cand.action,
                    selected_strategy=cand.strategy_name,
                    order_type=cand.order_type,
                    entry_price=cand.entry_price,
                    sl_price=cand.sl_price,
                    tp_price=cand.tp_price,
                    tp1_price=cand.tp1_price,
                    risk_reward=cand.risk_reward,
                    lot_size=risk_res.position_size.lots,
                    risk_amount=risk_res.position_size.risk_amount,
                    risk_pct=risk_res.position_size.risk_pct,
                    execution_enabled=self.execution_enabled,
                    invalidation_condition=cand.invalidation_condition,
                    max_holding_minutes=cand.max_holding_minutes,
                    accepted_reasons=cand.supporting_reasons
                    + [
                        f"RiskGuard approved: {risk_res.position_size.lots:.2f} lots, "
                        f"risk={risk_res.position_size.risk_pct:.2f}% (${risk_res.position_size.estimated_sl_loss:.2f})",
                    ],
                    rejected_reasons=[
                        f"{ev.strategy_name}: {'; '.join(ev.rejection_reasons)}"
                        for ev in evaluations
                        if not ev.setup_detected and ev.rejection_reasons
                    ],
                    risk_validation=risk_res,
                    evaluated_strategies=evaluations,
                )

            risk_rejections.append(
                f"{cand.strategy_name} blocked by RiskGuard: {'; '.join(risk_res.rejection_reasons)}"
            )

        return TradeDecision(
            symbol=symbol,
            as_of_utc=as_of_utc,
            action=DecisionAction.NO_TRADE,
            execution_enabled=self.execution_enabled,
            rejected_reasons=risk_rejections,
            evaluated_strategies=evaluations,
        )

    def execute_if_enabled(self, decision: TradeDecision) -> None:
        """Explicit execution safety gate: disabled during strategy research phase."""
        if not self.execution_enabled:
            raise PermissionError(
                "Order execution is disabled in EntryDecisionEngine (signal/backtest research phase)."
            )

