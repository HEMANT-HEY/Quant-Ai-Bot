"""Historical backtesting and walk-forward validation package."""

from quant_ai.backtesting.engine import BacktestConfig, BacktestEngine, BacktestResult
from quant_ai.backtesting.metrics import BacktestMetrics, GroupPerformance, SimulatedTrade, compute_backtest_metrics
from quant_ai.backtesting.monte_carlo import (
    MonteCarloAnalyzer,
    MonteCarloReport,
    ParameterSensitivityAnalyzer,
    ParameterSensitivityPoint,
    ParameterSensitivityReport,
)
from quant_ai.backtesting.walk_forward import (
    RobustnessThresholds,
    WalkForwardReport,
    WalkForwardSplitReport,
    WalkForwardValidator,
)

__all__ = [
    "BacktestConfig",
    "BacktestEngine",
    "BacktestMetrics",
    "BacktestResult",
    "GroupPerformance",
    "MonteCarloAnalyzer",
    "MonteCarloReport",
    "ParameterSensitivityAnalyzer",
    "ParameterSensitivityPoint",
    "ParameterSensitivityReport",
    "RobustnessThresholds",
    "SimulatedTrade",
    "WalkForwardReport",
    "WalkForwardSplitReport",
    "WalkForwardValidator",
    "compute_backtest_metrics",
]

