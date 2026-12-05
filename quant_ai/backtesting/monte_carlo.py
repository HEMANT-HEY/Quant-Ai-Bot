"""Monte Carlo trade-sequence analysis and parameter sensitivity robustness tests."""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np
from pydantic import BaseModel, Field

from quant_ai.backtesting.metrics import SimulatedTrade


class MonteCarloReport(BaseModel):
    simulations: int
    trades_count: int
    initial_balance: float
    p05_final_equity: float
    p50_final_equity: float
    p95_final_equity: float
    p50_max_drawdown_pct: float
    p95_max_drawdown_pct: float
    probability_profitable_pct: float
    probability_dd_over_5pct: float
    robust: bool
    notes: str


class ParameterSensitivityPoint(BaseModel):
    param_name: str
    param_value: float
    net_profit: float
    profit_factor: float
    max_drawdown_pct: float


class ParameterSensitivityReport(BaseModel):
    param_name: str
    points: list[ParameterSensitivityPoint] = Field(default_factory=list)
    profitable_fraction: float
    stable: bool
    notes: str


class MonteCarloAnalyzer:
    """
    Bootstrap/permutation resampling of closed trade P&Ls to stress-test sequence risk,
    tail drawdown, and strategy robustness.
    """

    def __init__(self, seed: int = 42) -> None:
        self._rng = np.random.default_rng(seed)

    def simulate(
        self,
        trades: Sequence[SimulatedTrade] | Sequence[float],
        initial_balance: float = 10000.0,
        n_simulations: int = 1000,
    ) -> MonteCarloReport:
        pnls = np.array(
            [t.net_pnl if isinstance(t, SimulatedTrade) else float(t) for t in trades],
            dtype=float,
        )
        if len(pnls) == 0:
            return MonteCarloReport(
                simulations=n_simulations,
                trades_count=0,
                initial_balance=initial_balance,
                p05_final_equity=initial_balance,
                p50_final_equity=initial_balance,
                p95_final_equity=initial_balance,
                p50_max_drawdown_pct=0.0,
                p95_max_drawdown_pct=0.0,
                probability_profitable_pct=0.0,
                probability_dd_over_5pct=0.0,
                robust=False,
                notes="No trades supplied for Monte Carlo simulation.",
            )

        finals = np.empty(n_simulations, dtype=float)
        max_dds = np.empty(n_simulations, dtype=float)
        n = len(pnls)

        for s in range(n_simulations):
            sampled = self._rng.choice(pnls, size=n, replace=True)
            curve = np.concatenate([[initial_balance], initial_balance + np.cumsum(sampled)])
            peak = np.maximum.accumulate(curve)
            dd_pct = np.where(peak > 0, (peak - curve) / peak * 100.0, 0.0)
            finals[s] = curve[-1]
            max_dds[s] = np.max(dd_pct)

        p05_eq = float(np.percentile(finals, 5))
        p50_eq = float(np.percentile(finals, 50))
        p95_eq = float(np.percentile(finals, 95))
        p50_dd = float(np.percentile(max_dds, 50))
        p95_dd = float(np.percentile(max_dds, 95))
        prob_prof = float(np.mean(finals > initial_balance) * 100.0)
        prob_dd5 = float(np.mean(max_dds > 5.0) * 100.0)
        robust = (p50_eq > initial_balance) and (p95_dd <= 10.0) and (prob_prof >= 55.0)

        return MonteCarloReport(
            simulations=n_simulations,
            trades_count=n,
            initial_balance=initial_balance,
            p05_final_equity=round(p05_eq, 2),
            p50_final_equity=round(p50_eq, 2),
            p95_final_equity=round(p95_eq, 2),
            p50_max_drawdown_pct=round(p50_dd, 2),
            p95_max_drawdown_pct=round(p95_dd, 2),
            probability_profitable_pct=round(prob_prof, 2),
            probability_dd_over_5pct=round(prob_dd5, 2),
            robust=robust,
            notes=(
                "Passed Monte Carlo sequence robustness."
                if robust
                else "Failed Monte Carlo robustness (insufficient median edge or high tail DD)."
            ),
        )


class ParameterSensitivityAnalyzer:
    """Evaluates whether a strategy remains profitable across neighboring parameter values."""

    @staticmethod
    def evaluate(
        param_name: str,
        values: Iterable[float],
        eval_fn: Callable[[float], tuple[float, float, float]],
        min_profitable_fraction: float = 0.6,
    ) -> ParameterSensitivityReport:
        pts: list[ParameterSensitivityPoint] = []
        for val in values:
            net, pf, dd = eval_fn(float(val))
            pts.append(
                ParameterSensitivityPoint(
                    param_name=param_name,
                    param_value=float(val),
                    net_profit=round(net, 2),
                    profit_factor=round(pf, 3),
                    max_drawdown_pct=round(dd, 2),
                )
            )
        prof_frac = (
            sum(1 for p in pts if p.net_profit > 0 and p.profit_factor >= 1.0) / len(pts)
            if pts
            else 0.0
        )
        stable = prof_frac >= min_profitable_fraction
        return ParameterSensitivityReport(
            param_name=param_name,
            points=pts,
            profitable_fraction=round(prof_frac, 3),
            stable=stable,
            notes=(
                f"Stable across {prof_frac * 100:.0f}% of parameter grid."
                if stable
                else f"Fragile parameter sensitivity ({prof_frac * 100:.0f}% profitable < {min_profitable_fraction * 100:.0f}%)."
            ),
        )

