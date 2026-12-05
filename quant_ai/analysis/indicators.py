"""
Causal Technical Indicator Engine for QUANT AI.

Implements Trend, Momentum, Volatility, Trend Strength, Pivot Points,
Fibonacci levels, and Session VWAP using strictly causal (non-repainting)
Pandas/NumPy computations with optional TA-Lib acceleration where installed.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class IndicatorConfig(BaseModel):
    """Configurable periods and thresholds for all technical indicators."""

    ema_periods: tuple[int, ...] = (9, 20, 50, 100, 200)
    sma_periods: tuple[int, ...] = (20, 50, 200)

    rsi_period: int = Field(default=14, ge=2, le=100)
    macd_fast: int = Field(default=12, ge=2, le=50)
    macd_slow: int = Field(default=26, ge=5, le=100)
    macd_signal: int = Field(default=9, ge=2, le=50)

    stoch_k_period: int = Field(default=14, ge=2, le=100)
    stoch_k_smooth: int = Field(default=3, ge=1, le=20)
    stoch_d_period: int = Field(default=3, ge=1, le=20)

    cci_period: int = Field(default=20, ge=2, le=100)
    willr_period: int = Field(default=14, ge=2, le=100)

    atr_period: int = Field(default=14, ge=2, le=100)
    bb_period: int = Field(default=20, ge=5, le=100)
    bb_std: float = Field(default=2.0, gt=0.5, le=5.0)
    stddev_period: int = Field(default=20, ge=2, le=100)
    hist_vol_period: int = Field(default=20, ge=5, le=252)
    hist_vol_annualization: float = Field(default=252.0, gt=1.0)

    adx_period: int = Field(default=14, ge=2, le=100)
    fib_lookback: int = Field(default=60, ge=10, le=500)


class IndicatorSnapshot(BaseModel):
    """Point-in-time indicator values extracted from the latest completed candle."""

    close: float
    ema_9: Optional[float] = None
    ema_20: Optional[float] = None
    ema_50: Optional[float] = None
    ema_100: Optional[float] = None
    ema_200: Optional[float] = None
    sma_20: Optional[float] = None
    sma_50: Optional[float] = None
    sma_200: Optional[float] = None

    rsi_14: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_hist: Optional[float] = None
    stoch_k: Optional[float] = None
    stoch_d: Optional[float] = None
    cci: Optional[float] = None
    williams_r: Optional[float] = None

    atr_14: Optional[float] = None
    bb_upper: Optional[float] = None
    bb_middle: Optional[float] = None
    bb_lower: Optional[float] = None
    bb_width: Optional[float] = None
    stddev: Optional[float] = None
    historical_volatility: Optional[float] = None

    adx: Optional[float] = None
    plus_di: Optional[float] = None
    minus_di: Optional[float] = None

    session_vwap: Optional[float] = None
    pivot_pp: Optional[float] = None
    pivot_r1: Optional[float] = None
    pivot_r2: Optional[float] = None
    pivot_s1: Optional[float] = None
    pivot_s2: Optional[float] = None
    fib_levels: dict[str, float] = Field(default_factory=dict)


def _wilder_rma(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothed moving average (strictly causal alpha = 1/period)."""
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _safe_float(val: object) -> Optional[float]:
    if val is None:
        return None
    f = float(val)  # type: ignore[arg-type]
    if np.isnan(f) or np.isinf(f):
        return None
    return f


class IndicatorEngine:
    """Computes technical indicators causally on completed OHLCV DataFrames."""

    def __init__(self, config: Optional[IndicatorConfig] = None) -> None:
        self.config = config or IndicatorConfig()

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of `df` enriched with all indicator columns (causal only)."""
        required = {"time", "open", "high", "low", "close"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame missing required OHLC columns: {sorted(missing)}")

        out = df.copy().reset_index(drop=True)
        out["time"] = pd.to_datetime(out["time"], utc=True)

        h = out["high"].astype(float)
        l = out["low"].astype(float)
        c = out["close"].astype(float)

        # Trend: EMAs & SMAs
        for p in self.config.ema_periods:
            out[f"ema_{p}"] = c.ewm(span=p, adjust=False, min_periods=1).mean()
        for p in self.config.sma_periods:
            out[f"sma_{p}"] = c.rolling(window=p, min_periods=p).mean()

        # Momentum: RSI (Wilder)
        delta = c.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        avg_gain = _wilder_rma(gain.fillna(0.0), self.config.rsi_period)
        avg_loss = _wilder_rma(loss.fillna(0.0), self.config.rsi_period)
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        # Handle flat/pure-up/pure-down windows cleanly
        rsi = np.where((avg_loss == 0.0) & (avg_gain > 0.0), 100.0, rsi)
        rsi = np.where((avg_gain == 0.0) & (avg_loss == 0.0), 50.0, rsi)
        out["rsi_14"] = rsi

        # Momentum: MACD
        ema_fast = c.ewm(span=self.config.macd_fast, adjust=False).mean()
        ema_slow = c.ewm(span=self.config.macd_slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        macd_sig = macd_line.ewm(span=self.config.macd_signal, adjust=False).mean()
        out["macd"] = macd_line
        out["macd_signal"] = macd_sig
        out["macd_hist"] = macd_line - macd_sig

        # Momentum: Stochastic Oscillator
        low_min = l.rolling(window=self.config.stoch_k_period, min_periods=self.config.stoch_k_period).min()
        high_max = h.rolling(window=self.config.stoch_k_period, min_periods=self.config.stoch_k_period).max()
        denom = (high_max - low_min).replace(0.0, np.nan)
        raw_k = 100.0 * (c - low_min) / denom
        stoch_k = raw_k.rolling(window=self.config.stoch_k_smooth, min_periods=1).mean()
        stoch_d = stoch_k.rolling(window=self.config.stoch_d_period, min_periods=1).mean()
        out["stoch_k"] = stoch_k
        out["stoch_d"] = stoch_d

        # Momentum: CCI
        tp = (h + l + c) / 3.0
        tp_sma = tp.rolling(window=self.config.cci_period, min_periods=self.config.cci_period).mean()
        mean_dev = (
            (tp - tp_sma)
            .abs()
            .rolling(window=self.config.cci_period, min_periods=self.config.cci_period)
            .mean()
        )
        out["cci"] = (tp - tp_sma) / (0.015 * mean_dev.replace(0.0, np.nan))

        # Momentum: Williams %R
        w_high = h.rolling(window=self.config.willr_period, min_periods=self.config.willr_period).max()
        w_low = l.rolling(window=self.config.willr_period, min_periods=self.config.willr_period).min()
        out["williams_r"] = -100.0 * (w_high - c) / (w_high - w_low).replace(0.0, np.nan)

        # Volatility: True Range & ATR
        prev_c = c.shift(1)
        tr = pd.concat(
            [(h - l), (h - prev_c).abs(), (l - prev_c).abs()],
            axis=1,
        ).max(axis=1)
        out["atr_14"] = _wilder_rma(tr.fillna(h - l), self.config.atr_period)

        # Volatility: Bollinger Bands & Standard Deviation
        bb_mid = c.rolling(window=self.config.bb_period, min_periods=self.config.bb_period).mean()
        bb_std = c.rolling(window=self.config.bb_period, min_periods=self.config.bb_period).std(ddof=0)
        out["bb_middle"] = bb_mid
        out["bb_upper"] = bb_mid + self.config.bb_std * bb_std
        out["bb_lower"] = bb_mid - self.config.bb_std * bb_std
        out["bb_width"] = (out["bb_upper"] - out["bb_lower"]) / bb_mid.replace(0.0, np.nan)
        out["stddev"] = c.rolling(window=self.config.stddev_period, min_periods=self.config.stddev_period).std(ddof=0)

        # Volatility: Historical Volatility (annualized log-return std)
        log_ret = np.log(c / prev_c.replace(0.0, np.nan))
        out["historical_volatility"] = (
            log_ret.rolling(window=self.config.hist_vol_period, min_periods=self.config.hist_vol_period).std(ddof=1)
            * np.sqrt(self.config.hist_vol_annualization)
        )

        # Trend Strength: ADX, +DI, -DI (Wilder)
        up_move = h.diff()
        down_move = -l.diff()
        plus_dm = np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0)

        p_dm_s = _wilder_rma(pd.Series(plus_dm, index=out.index), self.config.adx_period)
        m_dm_s = _wilder_rma(pd.Series(minus_dm, index=out.index), self.config.adx_period)
        atr_adx = _wilder_rma(tr.fillna(h - l), self.config.adx_period).replace(0.0, np.nan)

        plus_di = 100.0 * (p_dm_s / atr_adx)
        minus_di = 100.0 * (m_dm_s / atr_adx)
        dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan))
        adx = _wilder_rma(dx.fillna(0.0), self.config.adx_period)

        out["plus_di"] = plus_di
        out["minus_di"] = minus_di
        out["adx"] = adx

        # Session VWAP (strictly causal per UTC date when positive volume is present)
        vol_col = "real_volume" if ("real_volume" in out.columns and (out["real_volume"].astype(float) > 0).any()) else "tick_volume"
        if vol_col in out.columns and (out[vol_col].astype(float) > 0).any():
            vol = out[vol_col].astype(float).clip(lower=0.0)
            utc_day = out["time"].dt.date
            cum_pv = (tp * vol).groupby(utc_day).cumsum()
            cum_v = vol.groupby(utc_day).cumsum().replace(0.0, np.nan)
            out["session_vwap"] = cum_pv / cum_v
        else:
            out["session_vwap"] = np.nan

        return out

    def latest_snapshot(
        self,
        df: pd.DataFrame,
        precomputed_ind_df: Optional[pd.DataFrame] = None,
    ) -> IndicatorSnapshot:
        """Compute indicators and return a clean snapshot for the final completed bar."""
        if df is None or len(df) == 0:
            raise ValueError("Cannot compute indicator snapshot on empty DataFrame.")

        ind_df = precomputed_ind_df if precomputed_ind_df is not None else self.compute(df)
        last = ind_df.iloc[-1]

        pivots = self._compute_prior_day_pivots(ind_df)
        fibs = self._compute_causal_fibonacci(ind_df, self.config.fib_lookback)

        return IndicatorSnapshot(
            close=float(last["close"]),
            ema_9=_safe_float(last.get("ema_9")),
            ema_20=_safe_float(last.get("ema_20")),
            ema_50=_safe_float(last.get("ema_50")),
            ema_100=_safe_float(last.get("ema_100")),
            ema_200=_safe_float(last.get("ema_200")),
            sma_20=_safe_float(last.get("sma_20")),
            sma_50=_safe_float(last.get("sma_50")),
            sma_200=_safe_float(last.get("sma_200")),
            rsi_14=_safe_float(last.get("rsi_14")),
            macd=_safe_float(last.get("macd")),
            macd_signal=_safe_float(last.get("macd_signal")),
            macd_hist=_safe_float(last.get("macd_hist")),
            stoch_k=_safe_float(last.get("stoch_k")),
            stoch_d=_safe_float(last.get("stoch_d")),
            cci=_safe_float(last.get("cci")),
            williams_r=_safe_float(last.get("williams_r")),
            atr_14=_safe_float(last.get("atr_14")),
            bb_upper=_safe_float(last.get("bb_upper")),
            bb_middle=_safe_float(last.get("bb_middle")),
            bb_lower=_safe_float(last.get("bb_lower")),
            bb_width=_safe_float(last.get("bb_width")),
            stddev=_safe_float(last.get("stddev")),
            historical_volatility=_safe_float(last.get("historical_volatility")),
            adx=_safe_float(last.get("adx")),
            plus_di=_safe_float(last.get("plus_di")),
            minus_di=_safe_float(last.get("minus_di")),
            session_vwap=_safe_float(last.get("session_vwap")),
            pivot_pp=pivots.get("pp"),
            pivot_r1=pivots.get("r1"),
            pivot_r2=pivots.get("r2"),
            pivot_s1=pivots.get("s1"),
            pivot_s2=pivots.get("s2"),
            fib_levels=fibs,
        )

    @staticmethod
    def _compute_prior_day_pivots(df: pd.DataFrame) -> dict[str, float]:
        """Classic floor pivots from the strictly completed PREVIOUS UTC day."""
        dates = df["time"].dt.date
        current_day = dates.iloc[-1]
        prior_days = df[dates < current_day]
        if len(prior_days) == 0:
            return {}
        prev_day = prior_days["time"].dt.date.iloc[-1]
        prev_bars = prior_days[prior_days["time"].dt.date == prev_day]
        h = float(prev_bars["high"].max())
        l = float(prev_bars["low"].min())
        c = float(prev_bars["close"].iloc[-1])
        pp = (h + l + c) / 3.0
        return {
            "pp": pp,
            "r1": 2.0 * pp - l,
            "r2": pp + (h - l),
            "s1": 2.0 * pp - h,
            "s2": pp - (h - l),
        }

    @staticmethod
    def _compute_causal_fibonacci(df: pd.DataFrame, lookback: int) -> dict[str, float]:
        """Retracement and extension levels across the causal lookback range."""
        win = df.iloc[max(0, len(df) - lookback) :]
        if len(win) < 5:
            return {}
        hi_idx = int(win["high"].astype(float).idxmax())
        lo_idx = int(win["low"].astype(float).idxmin())
        hi = float(win.loc[hi_idx, "high"])
        lo = float(win.loc[lo_idx, "low"])
        diff = hi - lo
        if diff <= 1e-12:
            return {}

        # If swing low preceded swing high -> bullish impulse retracement; else bearish impulse
        if lo_idx <= hi_idx:
            return {
                "swing_low": lo,
                "swing_high": hi,
                "ret_0.236": hi - 0.236 * diff,
                "ret_0.382": hi - 0.382 * diff,
                "ret_0.500": hi - 0.500 * diff,
                "ret_0.618": hi - 0.618 * diff,
                "ret_0.786": hi - 0.786 * diff,
                "ext_1.272": lo + 1.272 * diff,
                "ext_1.618": lo + 1.618 * diff,
            }
        return {
            "swing_high": hi,
            "swing_low": lo,
            "ret_0.236": lo + 0.236 * diff,
            "ret_0.382": lo + 0.382 * diff,
            "ret_0.500": lo + 0.500 * diff,
            "ret_0.618": lo + 0.618 * diff,
            "ret_0.786": lo + 0.786 * diff,
            "ext_1.272": hi - 1.272 * diff,
            "ext_1.618": hi - 1.618 * diff,
        }

