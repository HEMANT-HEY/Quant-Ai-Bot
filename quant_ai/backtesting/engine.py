"""
Strictly Causal Bar-by-Bar Backtesting Engine with Realistic Transaction Costs.

Models:
- Spread (bar-level or configured pips)
- Commission per lot round-turn
- Overnight swap per lot per UTC rollover
- Entry & stop-exit slippage + gap-through-SL fills
- Partial exits, breakeven, trailing stops, max holding time, and invalidation
- Zero future lookahead: signal evaluated at bar `t` close, executed at bar `t+1` open
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Mapping, Optional, Sequence

import pandas as pd
from pydantic import BaseModel, Field

from quant_ai.analysis.market_intelligence import MarketIntelligenceEngine, TIMEFRAME_DURATION
from quant_ai.analysis.news_filter import EconomicEvent
from quant_ai.backtesting.metrics import BacktestMetrics, SimulatedTrade, compute_backtest_metrics
from quant_ai.config import RiskSettings, Timeframe
from quant_ai.mt5.market_data import pip_size_for_digits
from quant_ai.mt5.models import OrderSide, SymbolSpecification
from quant_ai.risk.exposure import OpenRiskPosition
from quant_ai.risk.risk_guard import AccountRiskState, RiskGuard
from quant_ai.risk.take_profit import TradeLifecycleManager, TradeManagementConfig
from quant_ai.strategies.base_strategy import BaseStrategy, DecisionAction
from quant_ai.strategies.strategy_selector import EntryDecisionEngine


class BacktestConfig(BaseModel):
    initial_balance: float = Field(default=10000.0, gt=100.0)
    commission_per_lot_round_turn: float = Field(default=7.0, ge=0.0)
    slippage_pips: float = Field(default=0.2, ge=0.0, le=5.0)
    default_spread_pips: float = Field(default=1.2, ge=0.0, le=10.0)
    swap_long_per_lot_night: float = Field(default=-3.5)
    swap_short_per_lot_night: float = Field(default=-1.5)
    warmup_bars: int = Field(default=50, ge=15)
    leverage: int = Field(default=100, ge=1)


class BacktestResult(BaseModel):
    symbol: str
    base_timeframe: str
    config: BacktestConfig
    metrics: BacktestMetrics
    trades: list[SimulatedTrade] = Field(default_factory=list)
    equity_curve: list[float] = Field(default_factory=list)
    decisions_evaluated: int = 0
    no_trade_count: int = 0


@dataclass
class _OpenSimPosition:
    trade_id: str
    symbol: str
    strategy_name: str
    side: OrderSide
    entry_time: datetime
    entry_price: float
    initial_sl: float
    current_sl: float
    tp: float
    initial_lots: float
    remaining_lots: float
    risk_amount: float
    risk_pct: float
    spread_cost: float
    slippage_cost: float
    commission_per_lot: float
    realized_partial_pnl: float
    partial_taken: bool
    session: str
    regime: str
    max_holding_minutes: int
    last_swap_date: object


class BacktestEngine:
    """Chronological backtester integrating EntryDecisionEngine, RiskGuard, and TradeLifecycleManager."""

    def __init__(
        self,
        config: Optional[BacktestConfig] = None,
        risk_settings: Optional[RiskSettings] = None,
        management_config: Optional[TradeManagementConfig] = None,
        strategies: Optional[Sequence[BaseStrategy]] = None,
    ) -> None:
        self.config = config or BacktestConfig()
        self.risk_settings = risk_settings or RiskSettings()
        self.mgmt_config = management_config or TradeManagementConfig()
        self.strategies = list(strategies) if strategies is not None else None

    def run(
        self,
        symbol: str,
        candles_by_tf: Mapping[Timeframe, pd.DataFrame],
        spec: SymbolSpecification,
        base_timeframe: Timeframe = Timeframe.M15,
        news_events: Optional[Iterable[EconomicEvent]] = None,
    ) -> BacktestResult:
        if base_timeframe not in candles_by_tf:
            raise ValueError(f"Base timeframe {base_timeframe.value} missing from candles_by_tf.")

        base_df = candles_by_tf[base_timeframe].copy().reset_index(drop=True)
        base_df["time"] = pd.to_datetime(base_df["time"], utc=True)
        base_df = base_df.sort_values("time").reset_index(drop=True)

        pip_size = pip_size_for_digits(spec.digits)
        slip_price = self.config.slippage_pips * pip_size
        usd_per_pip_per_lot = self._usd_per_pip_per_lot(spec, pip_size)

        intel_engine = MarketIntelligenceEngine()
        risk_guard = RiskGuard(settings=self.risk_settings)
        decision_engine = EntryDecisionEngine(
            intelligence_engine=intel_engine,
            risk_guard=risk_guard,
            strategies=self.strategies,
            execution_enabled=False,
        )
        lifecycle = TradeLifecycleManager(self.mgmt_config)

        balance = self.config.initial_balance
        peak_equity = balance
        day_start_equity = balance
        current_day = base_df["time"].iloc[0].date()

        open_pos: Optional[_OpenSimPosition] = None
        closed_trades: list[SimulatedTrade] = []
        equity_curve: list[float] = [balance]
        decisions_count = 0
        no_trade_count = 0

        # Pre-normalize multi-timeframe DataFrames once; causal slicing happens via as_of_utc
        norm_dfs: dict[Timeframe, pd.DataFrame] = {}
        for tf, df in candles_by_tf.items():
            c = df.copy()
            c["time"] = pd.to_datetime(c["time"], utc=True)
            norm_dfs[tf] = c.sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)

        tf_cache: dict[tuple[str, datetime, int], tuple] = {}

        n = len(base_df)
        for i in range(self.config.warmup_bars, n - 1):
            bar_now = base_df.iloc[i]
            bar_next = base_df.iloc[i + 1]
            # Decision is made right after bar `i` closes
            as_of_utc = bar_now["time"].to_pydatetime() + TIMEFRAME_DURATION[base_timeframe]

            if as_of_utc.date() != current_day:
                current_day = as_of_utc.date()
                day_start_equity = balance

            # 1. Manage existing open position on bar_next OHLC (realistic intra-bar stop/TP check)
            if open_pos is not None:
                # Overnight swap check
                next_date = bar_next["time"].date()
                swap_nights = max(0, (next_date - open_pos.last_swap_date).days)
                if swap_nights > 0:
                    open_pos.last_swap_date = next_date

                next_o = float(bar_next["open"])
                next_h = float(bar_next["high"])
                next_l = float(bar_next["low"])
                next_c = float(bar_next["close"])
                next_t = bar_next["time"].to_pydatetime()

                # Check gap-through SL or intra-bar SL first (conservative worst-case order: SL before TP)
                sl_hit = False
                tp_hit = False
                exit_px = next_c
                exit_reason = ""

                if open_pos.side == OrderSide.BUY:
                    if next_o <= open_pos.current_sl:
                        sl_hit = True
                        exit_px = next_o - slip_price
                        exit_reason = "stop_loss_gap"
                    elif next_l <= open_pos.current_sl:
                        sl_hit = True
                        exit_px = open_pos.current_sl - slip_price
                        exit_reason = "stop_loss"
                    elif next_h >= open_pos.tp:
                        tp_hit = True
                        exit_px = open_pos.tp
                        exit_reason = "take_profit"
                else:
                    if next_o >= open_pos.current_sl:
                        sl_hit = True
                        exit_px = next_o + slip_price
                        exit_reason = "stop_loss_gap"
                    elif next_h >= open_pos.current_sl:
                        sl_hit = True
                        exit_px = open_pos.current_sl + slip_price
                        exit_reason = "stop_loss"
                    elif next_l <= open_pos.tp:
                        tp_hit = True
                        exit_px = open_pos.tp
                        exit_reason = "take_profit"

                if sl_hit or tp_hit:
                    closed = self._close_position(
                        pos=open_pos,
                        exit_time=next_t,
                        exit_price=exit_px,
                        exit_reason=exit_reason,
                        pip_size=pip_size,
                        usd_per_pip_per_lot=usd_per_pip_per_lot,
                        slip_price=slip_price if sl_hit else 0.0,
                    )
                    balance += closed.net_pnl - open_pos.realized_partial_pnl
                    closed_trades.append(closed)
                    open_pos = None
                else:
                    # Lifecycle management: partial exit, BE, trailing, max holding time
                    atr_est = float((base_df.iloc[max(0, i - 14) : i + 1]["high"] - base_df.iloc[max(0, i - 14) : i + 1]["low"]).mean())
                    mgmt = lifecycle.evaluate(
                        side=open_pos.side,
                        entry_price=open_pos.entry_price,
                        initial_sl=open_pos.initial_sl,
                        current_sl=open_pos.current_sl,
                        current_price=next_c,
                        atr=atr_est,
                        opened_at=open_pos.entry_time,
                        now_utc=next_t,
                        spec=spec,
                        partial_already_taken=open_pos.partial_taken,
                    )
                    if mgmt.close_full:
                        closed = self._close_position(
                            pos=open_pos,
                            exit_time=next_t,
                            exit_price=next_c - slip_price if open_pos.side == OrderSide.BUY else next_c + slip_price,
                            exit_reason=mgmt.close_reason or "lifecycle_exit",
                            pip_size=pip_size,
                            usd_per_pip_per_lot=usd_per_pip_per_lot,
                            slip_price=slip_price,
                        )
                        balance += closed.net_pnl - open_pos.realized_partial_pnl
                        closed_trades.append(closed)
                        open_pos = None
                    else:
                        if mgmt.partial_close_fraction > 0 and not open_pos.partial_taken:
                            part_lots = round(open_pos.remaining_lots * mgmt.partial_close_fraction, 2)
                            if part_lots >= spec.volume_min:
                                part_pips = (
                                    (next_c - open_pos.entry_price) / pip_size
                                    if open_pos.side == OrderSide.BUY
                                    else (open_pos.entry_price - next_c) / pip_size
                                )
                                part_pnl = part_pips * usd_per_pip_per_lot * part_lots
                                open_pos.realized_partial_pnl += part_pnl
                                open_pos.remaining_lots = round(open_pos.remaining_lots - part_lots, 2)
                                open_pos.partial_taken = True
                                balance += part_pnl
                        if mgmt.new_sl is not None:
                            open_pos.current_sl = mgmt.new_sl

            # Update equity curve & peak
            unrealized = 0.0
            if open_pos is not None:
                mark = float(bar_next["close"])
                diff_pips = (
                    (mark - open_pos.entry_price) / pip_size
                    if open_pos.side == OrderSide.BUY
                    else (open_pos.entry_price - mark) / pip_size
                )
                unrealized = diff_pips * usd_per_pip_per_lot * open_pos.remaining_lots

            curr_equity = balance + unrealized
            peak_equity = max(peak_equity, curr_equity)
            equity_curve.append(round(curr_equity, 2))

            # 2. If flat, evaluate new entry decision strictly from info available at `as_of_utc`
            if open_pos is None:
                spread_pts = float(bar_now.get("spread", 0.0) or 0.0)
                spread_pips = (
                    (spread_pts * spec.point / pip_size)
                    if spread_pts > 0 and pip_size > 0
                    else self.config.default_spread_pips
                )
                half_spread = 0.5 * spread_pips * pip_size
                mid_next_open = float(bar_next["open"])
                sim_bid = mid_next_open - half_spread
                sim_ask = mid_next_open + half_spread

                acct_state = AccountRiskState(
                    account_equity=curr_equity,
                    account_balance=balance,
                    free_margin=curr_equity,
                    leverage=self.config.leverage,
                    day_start_equity=day_start_equity,
                    peak_equity=peak_equity,
                    terminal_connected=True,
                    trade_allowed=True,
                    tick_age_seconds=0.0,
                    spread_pips=spread_pips,
                )

                intel = intel_engine.analyze(
                    symbol=symbol,
                    candles_by_tf=norm_dfs,
                    as_of_utc=as_of_utc,
                    current_spread_pips=spread_pips,
                    pip_size=pip_size,
                    tf_cache=tf_cache,
                )
                decision = decision_engine.decide(
                    symbol=symbol,
                    candles_by_tf=norm_dfs,
                    as_of_utc=as_of_utc,
                    spec=spec,
                    bid=sim_bid,
                    ask=sim_ask,
                    spread_pips=spread_pips,
                    account_state=acct_state,
                    open_positions=[],
                    news_events=news_events,
                    calendar_available=(news_events is not None),
                    precomputed_intelligence=intel,
                )
                decisions_count += 1

                if decision.action == DecisionAction.NO_TRADE:
                    no_trade_count += 1
                    continue

                side = OrderSide.BUY if decision.action == DecisionAction.BUY else OrderSide.SELL
                assert decision.sl_price is not None and decision.tp_price is not None and decision.lot_size > 0

                fill_price = (
                    (sim_ask + slip_price) if side == OrderSide.BUY else (sim_bid - slip_price)
                )
                spread_cost = spread_pips * usd_per_pip_per_lot * decision.lot_size
                slip_cost = self.config.slippage_pips * usd_per_pip_per_lot * decision.lot_size

                open_pos = _OpenSimPosition(
                    trade_id=f"bt-{uuid.uuid4().hex[:10]}",
                    symbol=symbol,
                    strategy_name=decision.selected_strategy or "Unknown",
                    side=side,
                    entry_time=bar_next["time"].to_pydatetime(),
                    entry_price=fill_price,
                    initial_sl=decision.sl_price,
                    current_sl=decision.sl_price,
                    tp=decision.tp_price,
                    initial_lots=decision.lot_size,
                    remaining_lots=decision.lot_size,
                    risk_amount=decision.risk_amount,
                    risk_pct=decision.risk_pct,
                    spread_cost=spread_cost,
                    slippage_cost=slip_cost,
                    commission_per_lot=self.config.commission_per_lot_round_turn,
                    realized_partial_pnl=0.0,
                    partial_taken=False,
                    session=intel.session.primary_session.value,
                    regime=intel.market_regime.value,
                    max_holding_minutes=decision.max_holding_minutes or self.mgmt_config.max_holding_minutes,
                    last_swap_date=bar_next["time"].date(),
                )

        # Force close any remaining open position at end of test window
        if open_pos is not None:
            last_bar = base_df.iloc[-1]
            closed = self._close_position(
                pos=open_pos,
                exit_time=last_bar["time"].to_pydatetime(),
                exit_price=float(last_bar["close"]),
                exit_reason="end_of_backtest",
                pip_size=pip_size,
                usd_per_pip_per_lot=usd_per_pip_per_lot,
                slip_price=0.0,
            )
            balance += closed.net_pnl - open_pos.realized_partial_pnl
            closed_trades.append(closed)
            equity_curve.append(round(balance, 2))

        metrics = compute_backtest_metrics(
            trades=closed_trades,
            initial_balance=self.config.initial_balance,
            equity_curve=equity_curve,
        )
        return BacktestResult(
            symbol=symbol,
            base_timeframe=base_timeframe.value,
            config=self.config,
            metrics=metrics,
            trades=closed_trades,
            equity_curve=equity_curve,
            decisions_evaluated=decisions_count,
            no_trade_count=no_trade_count,
        )

    def _close_position(
        self,
        pos: _OpenSimPosition,
        exit_time: datetime,
        exit_price: float,
        exit_reason: str,
        pip_size: float,
        usd_per_pip_per_lot: float,
        slip_price: float,
    ) -> SimulatedTrade:
        pips = (
            (exit_price - pos.entry_price) / pip_size
            if pos.side == OrderSide.BUY
            else (pos.entry_price - exit_price) / pip_size
        )
        rem_pnl = pips * usd_per_pip_per_lot * pos.remaining_lots
        gross_pnl = pos.realized_partial_pnl + rem_pnl
        commission = pos.commission_per_lot * pos.initial_lots

        nights = max(0, (exit_time.date() - pos.entry_time.date()).days)
        swap_rate = (
            self.config.swap_long_per_lot_night
            if pos.side == OrderSide.BUY
            else self.config.swap_short_per_lot_night
        )
        swap = swap_rate * pos.initial_lots * nights

        exit_slip_cost = (slip_price / pip_size) * usd_per_pip_per_lot * pos.remaining_lots if pip_size > 0 else 0.0
        total_slip_cost = pos.slippage_cost + exit_slip_cost
        net_pnl = gross_pnl - commission + swap
        r_mult = (net_pnl / pos.risk_amount) if pos.risk_amount > 0 else 0.0

        return SimulatedTrade(
            trade_id=pos.trade_id,
            symbol=pos.symbol,
            strategy_name=pos.strategy_name,
            side=pos.side.value,
            entry_time=pos.entry_time,
            exit_time=exit_time,
            entry_price=round(pos.entry_price, 6),
            exit_price=round(exit_price, 6),
            initial_sl=pos.initial_sl,
            initial_tp=pos.tp,
            lots=pos.initial_lots,
            gross_pnl=round(gross_pnl, 2),
            commission=round(commission, 2),
            swap=round(swap, 2),
            slippage_cost=round(total_slip_cost, 2),
            spread_cost=round(pos.spread_cost, 2),
            net_pnl=round(net_pnl, 2),
            risk_amount=round(pos.risk_amount, 2),
            r_multiple=round(r_mult, 3),
            exit_reason=exit_reason,
            session=pos.session,
            market_regime=pos.regime,
            partial_exit_taken=pos.partial_taken,
        )

    @staticmethod
    def _usd_per_pip_per_lot(spec: SymbolSpecification, pip_size: float) -> float:
        tick_size = spec.tick_size if spec.tick_size > 0 else spec.point
        if tick_size > 0 and spec.tick_value > 0:
            return (pip_size / tick_size) * spec.tick_value
        return spec.contract_size * pip_size

