"""Chronological In-Sample / Out-of-Sample & Walk-Forward Strategy Validation."""

from __future__ import annotations

from datetime import datetime
from typing import Iterable, Mapping, Optional, Sequence

import pandas as pd
from pydantic import BaseModel, Field

from quant_ai.analysis.news_filter import EconomicEvent
from quant_ai.backtesting.engine import BacktestConfig, BacktestEngine
from quant_ai.backtesting.metrics import BacktestMetrics, compute_backtest_metrics
from quant_ai.config import RiskSettings, Timeframe
from quant_ai.mt5.models import SymbolSpecification
from quant_ai.strategies.base_strategy import BaseStrategy


class RobustnessThresholds(BaseModel):
    min_oos_trades: int = 3
    min_oos_profit_factor: float = 1.05
    min_oos_expectancy: float = 0.0
    max_oos_drawdown_pct: float = 10.0


class WalkForwardSplitReport(BaseModel):
    fold_index: int
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    in_sample_metrics: BacktestMetrics
    out_of_sample_metrics: BacktestMetrics


class WalkForwardReport(BaseModel):
    symbol: str
    splits: list[WalkForwardSplitReport] = Field(default_factory=list)
    aggregate_oos_metrics: BacktestMetrics
    passed_validation: bool
    rejection_reasons: list[str] = Field(default_factory=list)


class WalkForwardValidator:
    """
    Splits historical data chronologically into In-Sample (IS) and Out-of-Sample (OOS)
    windows and enforces robustness gates before accepting a strategy.
    """

    def __init__(
        self,
        backtest_config: Optional[BacktestConfig] = None,
        risk_settings: Optional[RiskSettings] = None,
        thresholds: Optional[RobustnessThresholds] = None,
        strategies: Optional[Sequence[BaseStrategy]] = None,
    ) -> None:
        self.bt_config = backtest_config or BacktestConfig()
        self.risk_settings = risk_settings or RiskSettings()
        self.thresholds = thresholds or RobustnessThresholds()
        self.strategies = list(strategies) if strategies is not None else None

    def evaluate(
        self,
        symbol: str,
        candles_by_tf: Mapping[Timeframe, pd.DataFrame],
        spec: SymbolSpecification,
        base_timeframe: Timeframe = Timeframe.M15,
        in_sample_ratio: float = 0.65,
        news_events: Optional[Iterable[EconomicEvent]] = None,
    ) -> WalkForwardReport:
        if not 0.3 <= in_sample_ratio <= 0.85:
            raise ValueError("in_sample_ratio must be between 0.3 and 0.85.")

        base_df = candles_by_tf[base_timeframe].copy()
        base_df["time"] = pd.to_datetime(base_df["time"], utc=True)
        base_df = base_df.sort_values("time").reset_index(drop=True)

        split_idx = int(len(base_df) * in_sample_ratio)
        if split_idx <= self.bt_config.warmup_bars + 5 or (len(base_df) - split_idx) <= self.bt_config.warmup_bars + 5:
            raise ValueError("Insufficient candles to form valid IS and OOS windows.")

        split_time = base_df.iloc[split_idx]["time"].to_pydatetime()
        is_candles: dict[Timeframe, pd.DataFrame] = {}
        oos_candles: dict[Timeframe, pd.DataFrame] = {}

        # Preserve full causal prior history for higher timeframes (H4/H1) while slicing IS < split_time
        # and trimming base/lower TF OOS data only to warmup_bars before split_time.
        warmup_start_time = base_df.iloc[max(0, split_idx - self.bt_config.warmup_bars)]["time"].to_pydatetime()

        for tf, df in candles_by_tf.items():
            c = df.copy()
            c["time"] = pd.to_datetime(c["time"], utc=True)
            c = c.sort_values("time").reset_index(drop=True)
            is_candles[tf] = c[c["time"] < split_time].reset_index(drop=True)
            if tf == base_timeframe:
                oos_candles[tf] = c[c["time"] >= warmup_start_time].reset_index(drop=True)
            else:
                # Keep up to 240 prior bars before split_time so HTF EMAs & min_candles_required remain valid
                prior = c[c["time"] < split_time].tail(240)
                after = c[c["time"] >= split_time]
                oos_candles[tf] = pd.concat([prior, after], ignore_index=True)

        engine = BacktestEngine(
            config=self.bt_config,
            risk_settings=self.risk_settings,
            strategies=self.strategies,
        )
        is_res = engine.run(symbol, is_candles, spec, base_timeframe=base_timeframe, news_events=news_events)
        oos_raw = engine.run(symbol, oos_candles, spec, base_timeframe=base_timeframe, news_events=news_events)

        oos_trades = [t for t in oos_raw.trades if t.entry_time >= split_time]
        oos_metrics = compute_backtest_metrics(
            trades=oos_trades,
            initial_balance=self.bt_config.initial_balance,
        )

        split_rep = WalkForwardSplitReport(
            fold_index=1,
            train_start=base_df["time"].iloc[0].to_pydatetime(),
            train_end=split_time,
            test_start=split_time,
            test_end=base_df["time"].iloc[-1].to_pydatetime(),
            in_sample_metrics=is_res.metrics,
            out_of_sample_metrics=oos_metrics,
        )

        reasons: list[str] = []
        th = self.thresholds
        if oos_metrics.total_trades < th.min_oos_trades:
            reasons.append(f"OOS trades {oos_metrics.total_trades} < minimum {th.min_oos_trades}")
        if oos_metrics.profit_factor < th.min_oos_profit_factor:
            reasons.append(f"OOS profit factor {oos_metrics.profit_factor:.2f} < {th.min_oos_profit_factor:.2f}")
        if oos_metrics.expectancy <= th.min_oos_expectancy:
            reasons.append(f"OOS expectancy ${oos_metrics.expectancy:.2f} <= ${th.min_oos_expectancy:.2f}")
        if oos_metrics.max_drawdown_pct > th.max_oos_drawdown_pct:
            reasons.append(f"OOS max drawdown {oos_metrics.max_drawdown_pct:.2f}% > {th.max_oos_drawdown_pct:.2f}%")

        return WalkForwardReport(
            symbol=symbol,
            splits=[split_rep],
            aggregate_oos_metrics=oos_metrics,
            passed_validation=(len(reasons) == 0),
            rejection_reasons=reasons,
        )

