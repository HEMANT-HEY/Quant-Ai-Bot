"""
Strictly Causal Feature Engineering for QUANT AI Machine Learning Pipeline.

Extracts multi-domain features (returns, candle geometry, ATR, RSI, MACD, ADX,
EMA distances, market structure, candlestick signals, FVG/sweep state, session,
spread, volatility, and trend strength) using ONLY information <= bar `t`.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from quant_ai.analysis.candle_context import compute_candle_metrics_df
from quant_ai.analysis.indicators import IndicatorEngine
from quant_ai.analysis.sessions import ForexSession, SessionAnalyzer


FEATURE_COLUMNS: tuple[str, ...] = (
    "ret_1",
    "ret_4",
    "ret_12",
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "atr_norm",
    "rsi_14",
    "macd_hist_norm",
    "adx",
    "di_spread",
    "ema20_dist_atr",
    "ema50_dist_atr",
    "ema200_dist_atr",
    "bb_width",
    "vol_percentile",
    "structure_bias_num",
    "fvg_bull_active",
    "fvg_bear_active",
    "sweep_ssl_recent",
    "sweep_bsl_recent",
    "session_code",
    "spread_pips",
    "candle_bull_bias",
)


class FeatureEngineer:
    """Computes strictly causal ML feature vectors without future look-ahead or bfill."""

    def __init__(self, vol_window: int = 60) -> None:
        self._ind = IndicatorEngine()
        self._sess = SessionAnalyzer()
        self._vol_window = vol_window

    def build_features(
        self,
        df: pd.DataFrame,
        default_spread_pips: float = 1.2,
        pip_size: float = 0.0001,
    ) -> pd.DataFrame:
        if df is None or len(df) < 30:
            raise ValueError("Need at least 30 candles to build causal ML features.")

        work = compute_candle_metrics_df(df)
        ind = self._ind.compute(work)

        c = ind["close"].astype(float)
        h = ind["high"].astype(float)
        l = ind["low"].astype(float)
        atr = ind["atr_14"].astype(float).replace(0.0, np.nan)

        feat = pd.DataFrame(index=ind.index)
        feat["time"] = ind["time"]
        feat["ret_1"] = c.pct_change(1)
        feat["ret_4"] = c.pct_change(4)
        feat["ret_12"] = c.pct_change(12)

        feat["body_ratio"] = work["body_ratio"].astype(float)
        feat["upper_wick_ratio"] = work["upper_wick_ratio"].astype(float)
        feat["lower_wick_ratio"] = work["lower_wick_ratio"].astype(float)
        feat["atr_norm"] = atr / c.replace(0.0, np.nan)
        feat["rsi_14"] = ind["rsi_14"].astype(float) / 100.0
        feat["macd_hist_norm"] = ind["macd_hist"].astype(float) / atr
        feat["adx"] = ind["adx"].astype(float) / 100.0
        feat["di_spread"] = (ind["plus_di"].astype(float) - ind["minus_di"].astype(float)) / 100.0

        feat["ema20_dist_atr"] = (c - ind["ema_20"].astype(float)) / atr
        feat["ema50_dist_atr"] = (c - ind["ema_50"].astype(float)) / atr
        feat["ema200_dist_atr"] = (c - ind["ema_200"].astype(float)) / atr
        feat["bb_width"] = ind["bb_width"].astype(float).fillna(0.0)

        # Strictly causal rolling percentile rank of ATR
        feat["vol_percentile"] = (
            atr.rolling(window=self._vol_window, min_periods=10)
            .apply(lambda w: float((w <= w[-1]).sum() / len(w)), raw=True)
            .fillna(0.5)
        )

        # Causal market structure proxy: break of prior rolling 12-bar high/low
        prior_hi = h.shift(1).rolling(12, min_periods=5).max()
        prior_lo = l.shift(1).rolling(12, min_periods=5).min()
        feat["structure_bias_num"] = np.where(c > prior_hi, 1.0, np.where(c < prior_lo, -1.0, 0.0))

        # Causal FVG presence on bar t (bar[t].low > bar[t-2].high or bar[t].high < bar[t-2].low)
        feat["fvg_bull_active"] = (l > h.shift(2)).astype(float)
        feat["fvg_bear_active"] = (h < l.shift(2)).astype(float)

        # Causal sweep proxy: wick pierces prior 12-bar extreme and closes back inside
        feat["sweep_ssl_recent"] = ((l < prior_lo) & (c > prior_lo)).astype(float)
        feat["sweep_bsl_recent"] = ((h > prior_hi) & (c < prior_hi)).astype(float)

        # Session encoding (0=off/asian, 1=london/ny, 2=overlap)
        sess_codes = []
        for ts in ind["time"]:
            active = self._sess.detect_sessions(ts.to_pydatetime())
            if ForexSession.LONDON_NY_OVERLAP in active:
                sess_codes.append(2.0)
            elif ForexSession.LONDON in active or ForexSession.NEW_YORK in active:
                sess_codes.append(1.0)
            else:
                sess_codes.append(0.0)
        feat["session_code"] = sess_codes

        if "spread" in ind.columns and (ind["spread"].astype(float) > 0).any():
            # Assume standard 5-digit points -> pips = spread / 10 when pip_size=0.0001
            feat["spread_pips"] = ind["spread"].astype(float) * (10.0 ** -5 / max(pip_size, 1e-9))
        else:
            feat["spread_pips"] = default_spread_pips

        # Causal single-bar candlestick directional impulse bias
        bull_bar = ((c > ind["open"].astype(float)) & (work["body_ratio"] >= 0.45)).astype(float)
        bear_bar = ((c < ind["open"].astype(float)) & (work["body_ratio"] >= 0.45)).astype(float)
        feat["candle_bull_bias"] = bull_bar - bear_bar

        return feat

    @staticmethod
    def build_training_dataset(
        features_df: pd.DataFrame,
        ohlc_df: pd.DataFrame,
        horizon_bars: int = 4,
        atr_move_threshold: float = 0.6,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Build supervised (X, y) pairs ONLY for offline chronological training.
        Labels: 2 = BUY, 0 = SELL, 1 = NO_TRADE based on forward return / ATR.
        Never invoke during inference!
        """
        ind_atr = IndicatorEngine().compute(ohlc_df)["atr_14"].astype(float)
        close = ohlc_df["close"].astype(float)
        fwd_ret = close.shift(-horizon_bars) - close
        norm_fwd = fwd_ret / ind_atr.replace(0.0, np.nan)

        labels = np.where(
            norm_fwd >= atr_move_threshold,
            2,
            np.where(norm_fwd <= -atr_move_threshold, 0, 1),
        )
        y = pd.Series(labels, index=features_df.index, name="target")

        valid_mask = (
            features_df[list(FEATURE_COLUMNS)].notna().all(axis=1)
            & norm_fwd.notna()
        )
        X = features_df.loc[valid_mask, list(FEATURE_COLUMNS)].copy()
        y_clean = y.loc[valid_mask].astype(int)

        # Deduplicate identical feature rows to prevent leakage/overweight
        dedup_mask = ~X.duplicated(keep="first")
        return X.loc[dedup_mask].reset_index(drop=True), y_clean.loc[dedup_mask].reset_index(drop=True)

