"""Volatility analysis and percentile regime classification."""

from __future__ import annotations

from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel

from quant_ai.analysis.indicators import IndicatorEngine


class VolatilityState(str, Enum):
    LOW = "LOW_VOLATILITY"
    NORMAL = "NORMAL_VOLATILITY"
    HIGH = "HIGH_VOLATILITY"
    EXTREME = "EXTREME_VOLATILITY"


class VolatilityReport(BaseModel):
    state: VolatilityState
    atr: float
    atr_pct_of_price: float
    atr_percentile: float
    bb_width: Optional[float] = None
    historical_volatility: Optional[float] = None
    is_expanding: bool
    is_compressing: bool


class VolatilityAnalyzer:
    """Evaluates causal ATR percentiles, Bollinger Band squeeze/expansion, and HV."""

    def __init__(self, lookback: int = 100) -> None:
        self._lookback = lookback
        self._ind = IndicatorEngine()

    def analyze(
        self,
        df: pd.DataFrame,
        precomputed_ind_df: Optional[pd.DataFrame] = None,
    ) -> VolatilityReport:
        if df is None or len(df) < 5:
            raise ValueError("Need at least 5 candles for volatility analysis.")

        ind_df = precomputed_ind_df if precomputed_ind_df is not None else self._ind.compute(df)
        win = ind_df.iloc[max(0, len(ind_df) - self._lookback) :]

        atr_series = win["atr_14"].dropna().astype(float)
        current_atr = float(atr_series.iloc[-1]) if len(atr_series) else 0.0
        current_close = float(win["close"].iloc[-1])
        atr_pct = (current_atr / current_close * 100.0) if current_close > 0 else 0.0

        if len(atr_series) > 1:
            atr_percentile = float((atr_series <= current_atr).sum() / len(atr_series) * 100.0)
        else:
            atr_percentile = 50.0

        bb_width = win["bb_width"].iloc[-1]
        bb_width_val = None if pd.isna(bb_width) else float(bb_width)
        hv = win["historical_volatility"].iloc[-1]
        hv_val = None if pd.isna(hv) else float(hv)

        recent_atr_mean = float(atr_series.iloc[-min(10, len(atr_series)) :].mean())
        prior_atr_mean = float(atr_series.iloc[:-min(10, len(atr_series))].mean()) if len(atr_series) > 12 else recent_atr_mean

        is_expanding = current_atr > recent_atr_mean * 1.15 or atr_percentile >= 80.0
        is_compressing = atr_percentile <= 25.0 and current_atr <= prior_atr_mean * 0.90

        if atr_percentile >= 92.0:
            state = VolatilityState.EXTREME
        elif atr_percentile >= 75.0:
            state = VolatilityState.HIGH
        elif atr_percentile <= 25.0:
            state = VolatilityState.LOW
        else:
            state = VolatilityState.NORMAL

        return VolatilityReport(
            state=state,
            atr=current_atr,
            atr_pct_of_price=round(atr_pct, 5),
            atr_percentile=round(atr_percentile, 2),
            bb_width=bb_width_val,
            historical_volatility=hv_val,
            is_expanding=is_expanding,
            is_compressing=is_compressing,
        )

