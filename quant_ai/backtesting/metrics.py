"""Comprehensive backtest performance metrics and breakdown analytics."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field


class SimulatedTrade(BaseModel):
    trade_id: str
    symbol: str
    strategy_name: str
    side: str
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    initial_sl: float
    initial_tp: float
    lots: float
    gross_pnl: float
    commission: float
    swap: float
    slippage_cost: float
    spread_cost: float
    net_pnl: float
    risk_amount: float
    r_multiple: float
    exit_reason: str
    session: str
    market_regime: str
    partial_exit_taken: bool = False


class GroupPerformance(BaseModel):
    group_key: str
    trades: int
    win_rate_pct: float
    net_profit: float
    profit_factor: float


class BacktestMetrics(BaseModel):
    initial_balance: float
    final_equity: float
    net_profit: float
    gross_profit: float
    gross_loss: float
    total_commission: float
    total_swap: float
    total_slippage_cost: float
    total_spread_cost: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    profit_factor: float
    max_drawdown_abs: float
    max_drawdown_pct: float
    recovery_factor: float
    expectancy: float
    expectancy_r: float
    sharpe_ratio: float
    sortino_ratio: float
    average_win: float
    average_loss: float
    average_rr: float
    max_consecutive_losses: int
    by_pair: dict[str, GroupPerformance] = Field(default_factory=dict)
    by_session: dict[str, GroupPerformance] = Field(default_factory=dict)
    by_regime: dict[str, GroupPerformance] = Field(default_factory=dict)


def _group_stats(trades: list[SimulatedTrade], key_fn) -> dict[str, GroupPerformance]:
    buckets: dict[str, list[SimulatedTrade]] = defaultdict(list)
    for t in trades:
        buckets[key_fn(t)].append(t)

    out: dict[str, GroupPerformance] = {}
    for key, group in buckets.items():
        wins = [t.net_pnl for t in group if t.net_pnl > 0]
        losses = [abs(t.net_pnl) for t in group if t.net_pnl < 0]
        gp = sum(wins)
        gl = sum(losses)
        pf = gp / gl if gl > 0 else (99.9 if gp > 0 else 0.0)
        out[key] = GroupPerformance(
            group_key=key,
            trades=len(group),
            win_rate_pct=round(len(wins) / len(group) * 100.0, 2),
            net_profit=round(sum(t.net_pnl for t in group), 2),
            profit_factor=round(pf, 3),
        )
    return out


def compute_backtest_metrics(
    trades: list[SimulatedTrade],
    initial_balance: float,
    equity_curve: Optional[list[float]] = None,
) -> BacktestMetrics:
    if not trades:
        return BacktestMetrics(
            initial_balance=initial_balance,
            final_equity=initial_balance,
            net_profit=0.0,
            gross_profit=0.0,
            gross_loss=0.0,
            total_commission=0.0,
            total_swap=0.0,
            total_slippage_cost=0.0,
            total_spread_cost=0.0,
            total_trades=0,
            winning_trades=0,
            losing_trades=0,
            win_rate_pct=0.0,
            profit_factor=0.0,
            max_drawdown_abs=0.0,
            max_drawdown_pct=0.0,
            recovery_factor=0.0,
            expectancy=0.0,
            expectancy_r=0.0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            average_win=0.0,
            average_loss=0.0,
            average_rr=0.0,
            max_consecutive_losses=0,
        )

    net_pnls = np.array([t.net_pnl for t in trades], dtype=float)
    wins = net_pnls[net_pnls > 0]
    losses = np.abs(net_pnls[net_pnls < 0])

    gross_profit = float(np.sum(wins))
    gross_loss = float(np.sum(losses))
    net_profit = float(np.sum(net_pnls))
    final_equity = initial_balance + net_profit

    win_rate = len(wins) / len(trades) * 100.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else (99.9 if gross_profit > 0 else 0.0)

    avg_win = float(np.mean(wins)) if len(wins) else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) else 0.0
    avg_rr = (avg_win / avg_loss) if avg_loss > 0 else 0.0
    expectancy = float(np.mean(net_pnls))
    expectancy_r = float(np.mean([t.r_multiple for t in trades]))

    # Equity curve drawdown
    curve = np.array(
        equity_curve if equity_curve else [initial_balance] + list(initial_balance + np.cumsum(net_pnls)),
        dtype=float,
    )
    running_peak = np.maximum.accumulate(curve)
    dd_abs_arr = running_peak - curve
    dd_pct_arr = np.where(running_peak > 0, dd_abs_arr / running_peak * 100.0, 0.0)
    max_dd_abs = float(np.max(dd_abs_arr))
    max_dd_pct = float(np.max(dd_pct_arr))
    recovery_factor = (net_profit / max_dd_abs) if max_dd_abs > 0 else (99.9 if net_profit > 0 else 0.0)

    # Trade return Sharpe & Sortino (scaled by sqrt(trades))
    returns = net_pnls / max(initial_balance, 1.0)
    mean_r = float(np.mean(returns))
    std_r = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    downside = returns[returns < 0]
    down_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 0.0

    sharpe = (mean_r / std_r * np.sqrt(len(returns))) if std_r > 1e-12 else 0.0
    sortino = (mean_r / down_std * np.sqrt(len(returns))) if down_std > 1e-12 else (sharpe if mean_r > 0 else 0.0)

    # Max consecutive losses
    max_consec = 0
    curr_consec = 0
    for pnl in net_pnls:
        if pnl < 0:
            curr_consec += 1
            max_consec = max(max_consec, curr_consec)
        else:
            curr_consec = 0

    return BacktestMetrics(
        initial_balance=round(initial_balance, 2),
        final_equity=round(final_equity, 2),
        net_profit=round(net_profit, 2),
        gross_profit=round(gross_profit, 2),
        gross_loss=round(gross_loss, 2),
        total_commission=round(sum(t.commission for t in trades), 2),
        total_swap=round(sum(t.swap for t in trades), 2),
        total_slippage_cost=round(sum(t.slippage_cost for t in trades), 2),
        total_spread_cost=round(sum(t.spread_cost for t in trades), 2),
        total_trades=len(trades),
        winning_trades=len(wins),
        losing_trades=len(losses),
        win_rate_pct=round(win_rate, 2),
        profit_factor=round(profit_factor, 3),
        max_drawdown_abs=round(max_dd_abs, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        recovery_factor=round(recovery_factor, 3),
        expectancy=round(expectancy, 2),
        expectancy_r=round(expectancy_r, 3),
        sharpe_ratio=round(float(sharpe), 3),
        sortino_ratio=round(float(sortino), 3),
        average_win=round(avg_win, 2),
        average_loss=round(avg_loss, 2),
        average_rr=round(avg_rr, 3),
        max_consecutive_losses=max_consec,
        by_pair=_group_stats(trades, lambda t: t.symbol),
        by_session=_group_stats(trades, lambda t: t.session),
        by_regime=_group_stats(trades, lambda t: t.market_regime),
    )

