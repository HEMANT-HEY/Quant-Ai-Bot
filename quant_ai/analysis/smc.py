"""
Objective, Non-Repainting Smart Money Concepts (SMC) Engine for QUANT AI.

Detects Order Blocks (Bullish/Bearish), Fair Value Gaps (Bullish/Bearish),
Liquidity Sweeps (BSL/SSL), Equal Highs/Lows (EQH/EGL), Inducement,
Premium/Discount Zones, PDH/PDL, PWH/PWL, and Internal/External Liquidity.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from quant_ai.analysis.indicators import IndicatorEngine
from quant_ai.analysis.market_structure import (
    MarketStructureAnalyzer,
    StructureBias,
    StructureEventType,
)


class SMCDirection(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"


class ZoneDealingSide(str, Enum):
    PREMIUM = "PREMIUM"
    DISCOUNT = "DISCOUNT"
    EQUILIBRIUM = "EQUILIBRIUM"
    UNKNOWN = "UNKNOWN"


class SMCConfig(BaseModel):
    pivot_left: int = Field(default=3, ge=1, le=20)
    pivot_right: int = Field(default=3, ge=1, le=20)
    ob_displacement_atr_mult: float = Field(default=1.2, gt=0.3, le=5.0)
    fvg_min_gap_atr_ratio: float = Field(default=0.10, ge=0.0, le=2.0)
    eq_level_tolerance_atr: float = Field(default=0.15, gt=0.0, le=1.0)
    sweep_lookback_bars: int = Field(default=30, ge=5, le=200)


class OrderBlock(BaseModel):
    direction: SMCDirection
    timeframe: str
    low: float
    high: float
    created_at: datetime
    bar_index: int
    mitigated: bool = False
    mitigated_at: Optional[datetime] = None
    invalidated: bool = False
    invalidated_at: Optional[datetime] = None
    tradable: bool = True
    rejection_reason: Optional[str] = None


class FairValueGap(BaseModel):
    direction: SMCDirection
    timeframe: str
    low: float
    high: float
    created_at: datetime
    bar_index: int
    fill_pct: float = 0.0
    mitigated: bool = False
    mitigated_at: Optional[datetime] = None
    invalidated: bool = False
    invalidated_at: Optional[datetime] = None
    tradable: bool = True
    rejection_reason: Optional[str] = None


class LiquidityPool(BaseModel):
    side: str  # "BSL" or "SSL"
    kind: str  # "EQH", "EGL", "EXTERNAL", "INTERNAL", "PDH", "PDL", "PWH", "PWL"
    price: float
    created_at: Optional[datetime] = None
    swept: bool = False
    swept_at: Optional[datetime] = None


class LiquiditySweepEvent(BaseModel):
    side: str  # "BSL_SWEEP" or "SSL_SWEEP"
    swept_level: float
    wick_extreme: float
    close_price: float
    timestamp: datetime
    bar_index: int
    source_kind: str


class InducementLevel(BaseModel):
    direction: SMCDirection
    price: float
    timestamp: datetime
    swept: bool = False


class SMCReport(BaseModel):
    timeframe: str
    structure_bias: StructureBias
    bos_count: int = 0
    choch_count: int = 0
    order_blocks: list[OrderBlock] = Field(default_factory=list)
    fair_value_gaps: list[FairValueGap] = Field(default_factory=list)
    equal_highs: list[LiquidityPool] = Field(default_factory=list)
    equal_lows: list[LiquidityPool] = Field(default_factory=list)
    liquidity_sweeps: list[LiquiditySweepEvent] = Field(default_factory=list)
    inducements: list[InducementLevel] = Field(default_factory=list)
    internal_liquidity: list[LiquidityPool] = Field(default_factory=list)
    external_liquidity: list[LiquidityPool] = Field(default_factory=list)
    dealing_range_low: Optional[float] = None
    dealing_range_high: Optional[float] = None
    equilibrium_price: Optional[float] = None
    current_zone: ZoneDealingSide = ZoneDealingSide.UNKNOWN
    pdh: Optional[float] = None
    pdl: Optional[float] = None
    pwh: Optional[float] = None
    pwl: Optional[float] = None


class SMCAnalyzer:
    """Strictly causal Smart Money Concepts analyzer."""

    def __init__(self, config: Optional[SMCConfig] = None) -> None:
        self.config = config or SMCConfig()
        self._ind = IndicatorEngine()
        self._ms = MarketStructureAnalyzer(
            pivot_left=self.config.pivot_left,
            pivot_right=self.config.pivot_right,
        )

    def analyze(
        self,
        df: pd.DataFrame,
        timeframe: str = "H1",
        precomputed_ind_df: Optional[pd.DataFrame] = None,
    ) -> SMCReport:
        if df is None or len(df) < 5:
            return SMCReport(timeframe=timeframe, structure_bias=StructureBias.RANGING)

        ind_df = precomputed_ind_df if precomputed_ind_df is not None else self._ind.compute(df)
        if not pd.api.types.is_datetime64_any_dtype(ind_df["time"]):
            ind_df = ind_df.copy()
            ind_df["time"] = pd.to_datetime(ind_df["time"], utc=True)

        ms_report = self._ms.analyze(ind_df, timeframe=timeframe)

        opens = ind_df["open"].to_numpy(dtype=float)
        highs = ind_df["high"].to_numpy(dtype=float)
        lows = ind_df["low"].to_numpy(dtype=float)
        closes = ind_df["close"].to_numpy(dtype=float)
        atrs = ind_df["atr_14"].to_numpy(dtype=float)
        times = [t.to_pydatetime() for t in ind_df["time"]]

        atr = float(atrs[-1]) if not np.isnan(atrs[-1]) else float(np.mean(highs - lows))
        atr = atr if atr > 1e-12 else float(np.mean(highs - lows))

        obs = self._detect_order_blocks(opens, highs, lows, closes, atrs, times, timeframe, atr, ms_report.bias)
        fvgs = self._detect_fvgs(highs, lows, closes, atrs, times, timeframe, atr, ms_report.bias)

        eq_tol = max(atr * self.config.eq_level_tolerance_atr, 1e-6)
        eqh = self._detect_equal_levels(ms_report.swing_highs, "BSL", "EQH", eq_tol)
        egl = self._detect_equal_levels(ms_report.swing_lows, "SSL", "EGL", eq_tol)

        pdh, pdl, pwh, pwl = self._compute_pdh_pdl_pwh_pwl(ind_df)
        range_low, range_high, eq_price, current_zone = self._compute_premium_discount(
            highs, lows, closes, ms_report
        )

        internal_liq, external_liq = self._classify_internal_external_liquidity(
            ms_report, range_low, range_high, pdh, pdl, pwh, pwl
        )

        all_bsl = eqh + [p for p in external_liq + internal_liq if p.side == "BSL"]
        all_ssl = egl + [p for p in external_liq + internal_liq if p.side == "SSL"]
        sweeps = self._detect_liquidity_sweeps(highs, lows, closes, times, all_bsl, all_ssl)

        inducements = self._detect_inducements(ms_report, obs, sweeps)

        bos_count = sum(1 for e in ms_report.events if e.event_type == StructureEventType.BOS)
        choch_count = sum(1 for e in ms_report.events if e.event_type == StructureEventType.CHOCH)

        return SMCReport(
            timeframe=timeframe,
            structure_bias=ms_report.bias,
            bos_count=bos_count,
            choch_count=choch_count,
            order_blocks=obs[-8:],
            fair_value_gaps=fvgs[-10:],
            equal_highs=eqh[-5:],
            equal_lows=egl[-5:],
            liquidity_sweeps=sweeps[-6:],
            inducements=inducements[-4:],
            internal_liquidity=internal_liq[-6:],
            external_liquidity=external_liq[-6:],
            dealing_range_low=range_low,
            dealing_range_high=range_high,
            equilibrium_price=eq_price,
            current_zone=current_zone,
            pdh=pdh,
            pdl=pdl,
            pwh=pwh,
            pwl=pwl,
        )

    def _detect_order_blocks(
        self,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        atrs: np.ndarray,
        times: list[datetime],
        timeframe: str,
        atr: float,
        current_bias: StructureBias,
    ) -> list[OrderBlock]:
        """
        Bullish OB: last bearish candle before an impulsive bullish displacement
        (body >= mult * ATR and closing above prior swing/candle high).
        Bearish OB: last bullish candle before an impulsive bearish displacement.
        Mitigation & invalidation are tracked causally on bars strictly AFTER creation.
        """
        obs: list[OrderBlock] = []
        n = len(closes)
        mult = self.config.ob_displacement_atr_mult
        for i in range(1, n):
            disp_body = abs(float(closes[i]) - float(opens[i]))
            bar_atr = float(atrs[i]) if atrs[i] > 1e-12 else atr
            if disp_body < mult * bar_atr:
                continue

            ob_low = float(lows[i - 1])
            ob_high = float(highs[i - 1])
            created_at = times[i]

            if closes[i - 1] < opens[i - 1] and closes[i] > opens[i] and closes[i] > ob_high:
                mitigated, mit_at, invalidated, inv_at = self._track_zone_lifecycle(
                    highs, lows, closes, times, start_after=i, z_low=ob_low, z_high=ob_high, is_bullish=True
                )
                tradable, reason = self._evaluate_zone_tradability(
                    SMCDirection.BULLISH, current_bias, mitigated, invalidated
                )
                obs.append(
                    OrderBlock(
                        direction=SMCDirection.BULLISH,
                        timeframe=timeframe,
                        low=ob_low,
                        high=ob_high,
                        created_at=created_at,
                        bar_index=i - 1,
                        mitigated=mitigated,
                        mitigated_at=mit_at,
                        invalidated=invalidated,
                        invalidated_at=inv_at,
                        tradable=tradable,
                        rejection_reason=reason,
                    )
                )
            elif closes[i - 1] > opens[i - 1] and closes[i] < opens[i] and closes[i] < ob_low:
                mitigated, mit_at, invalidated, inv_at = self._track_zone_lifecycle(
                    highs, lows, closes, times, start_after=i, z_low=ob_low, z_high=ob_high, is_bullish=False
                )
                tradable, reason = self._evaluate_zone_tradability(
                    SMCDirection.BEARISH, current_bias, mitigated, invalidated
                )
                obs.append(
                    OrderBlock(
                        direction=SMCDirection.BEARISH,
                        timeframe=timeframe,
                        low=ob_low,
                        high=ob_high,
                        created_at=created_at,
                        bar_index=i - 1,
                        mitigated=mitigated,
                        mitigated_at=mit_at,
                        invalidated=invalidated,
                        invalidated_at=inv_at,
                        tradable=tradable,
                        rejection_reason=reason,
                    )
                )
        return obs

    def _detect_fvgs(
        self,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        atrs: np.ndarray,
        times: list[datetime],
        timeframe: str,
        atr: float,
        current_bias: StructureBias,
    ) -> list[FairValueGap]:
        fvgs: list[FairValueGap] = []
        ratio = self.config.fvg_min_gap_atr_ratio
        n = len(closes)
        for i in range(2, n):
            bar_atr = float(atrs[i]) if atrs[i] > 1e-12 else atr
            min_gap = ratio * bar_atr

            h1, l1 = float(highs[i - 2]), float(lows[i - 2])
            h3, l3 = float(highs[i]), float(lows[i])
            created_at = times[i]

            if l3 > h1 and (l3 - h1) >= min_gap:
                gap_low, gap_high = h1, l3
                mit, mit_at, inv, inv_at, fill_pct = self._track_fvg_lifecycle(
                    highs, lows, closes, times, start_after=i, g_low=gap_low, g_high=gap_high, is_bullish=True
                )
                tradable, reason = self._evaluate_zone_tradability(
                    SMCDirection.BULLISH, current_bias, mit, inv
                )
                fvgs.append(
                    FairValueGap(
                        direction=SMCDirection.BULLISH,
                        timeframe=timeframe,
                        low=gap_low,
                        high=gap_high,
                        created_at=created_at,
                        bar_index=i,
                        fill_pct=fill_pct,
                        mitigated=mit,
                        mitigated_at=mit_at,
                        invalidated=inv,
                        invalidated_at=inv_at,
                        tradable=tradable,
                        rejection_reason=reason,
                    )
                )
            elif h3 < l1 and (l1 - h3) >= min_gap:
                gap_low, gap_high = h3, l1
                mit, mit_at, inv, inv_at, fill_pct = self._track_fvg_lifecycle(
                    highs, lows, closes, times, start_after=i, g_low=gap_low, g_high=gap_high, is_bullish=False
                )
                tradable, reason = self._evaluate_zone_tradability(
                    SMCDirection.BEARISH, current_bias, mit, inv
                )
                fvgs.append(
                    FairValueGap(
                        direction=SMCDirection.BEARISH,
                        timeframe=timeframe,
                        low=gap_low,
                        high=gap_high,
                        created_at=created_at,
                        bar_index=i,
                        fill_pct=fill_pct,
                        mitigated=mit,
                        mitigated_at=mit_at,
                        invalidated=inv,
                        invalidated_at=inv_at,
                        tradable=tradable,
                        rejection_reason=reason,
                    )
                )
        return fvgs

    @staticmethod
    def _track_zone_lifecycle(
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        times: list[datetime],
        start_after: int,
        z_low: float,
        z_high: float,
        is_bullish: bool,
    ) -> tuple[bool, Optional[datetime], bool, Optional[datetime]]:
        mitigated = False
        mit_at: Optional[datetime] = None
        invalidated = False
        inv_at: Optional[datetime] = None
        n = len(closes)

        for j in range(start_after + 1, n):
            if is_bullish:
                if not mitigated and lows[j] <= z_high:
                    mitigated = True
                    mit_at = times[j]
                if closes[j] < z_low:
                    invalidated = True
                    inv_at = times[j]
                    break
            else:
                if not mitigated and highs[j] >= z_low:
                    mitigated = True
                    mit_at = times[j]
                if closes[j] > z_high:
                    invalidated = True
                    inv_at = times[j]
                    break
        return mitigated, mit_at, invalidated, inv_at

    @staticmethod
    def _track_fvg_lifecycle(
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        times: list[datetime],
        start_after: int,
        g_low: float,
        g_high: float,
        is_bullish: bool,
    ) -> tuple[bool, Optional[datetime], bool, Optional[datetime], float]:
        gap_size = max(g_high - g_low, 1e-12)
        max_fill = 0.0
        mitigated = False
        mit_at: Optional[datetime] = None
        invalidated = False
        inv_at: Optional[datetime] = None
        n = len(closes)

        for j in range(start_after + 1, n):
            if is_bullish:
                if lows[j] < g_high:
                    depth = min(gap_size, g_high - float(lows[j]))
                    max_fill = max(max_fill, depth / gap_size)
                    if not mitigated and max_fill >= 0.5:
                        mitigated = True
                        mit_at = times[j]
                if closes[j] < g_low:
                    invalidated = True
                    inv_at = times[j]
                    max_fill = 1.0
                    break
            else:
                if highs[j] > g_low:
                    depth = min(gap_size, float(highs[j]) - g_low)
                    max_fill = max(max_fill, depth / gap_size)
                    if not mitigated and max_fill >= 0.5:
                        mitigated = True
                        mit_at = times[j]
                if closes[j] > g_high:
                    invalidated = True
                    inv_at = times[j]
                    max_fill = 1.0
                    break
        return mitigated, mit_at, invalidated, inv_at, round(max_fill * 100.0, 1)

    @staticmethod
    def _evaluate_zone_tradability(
        direction: SMCDirection,
        bias: StructureBias,
        mitigated: bool,
        invalidated: bool,
    ) -> tuple[bool, Optional[str]]:
        if invalidated:
            return False, "Zone invalidated by decisive close through boundary"
        if mitigated:
            return False, "Zone already mitigated"
        if bias == StructureBias.BEARISH and direction == SMCDirection.BULLISH:
            return False, "Counter-trend bullish zone against bearish market structure"
        if bias == StructureBias.BULLISH and direction == SMCDirection.BEARISH:
            return False, "Counter-trend bearish zone against bullish market structure"
        return True, None

    @staticmethod
    def _detect_equal_levels(
        swings: list,
        side: str,
        kind: str,
        tol: float,
    ) -> list[LiquidityPool]:
        pools: list[LiquidityPool] = []
        for idx in range(len(swings)):
            for jdx in range(idx + 1, len(swings)):
                if abs(swings[idx].price - swings[jdx].price) <= tol:
                    avg_p = 0.5 * (swings[idx].price + swings[jdx].price)
                    pools.append(
                        LiquidityPool(
                            side=side,
                            kind=kind,
                            price=avg_p,
                            created_at=swings[jdx].timestamp,
                        )
                    )
                    break
        return pools

    @staticmethod
    def _compute_pdh_pdl_pwh_pwl(
        df: pd.DataFrame,
    ) -> tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
        dates = df["time"].dt.date
        curr_day = dates.iloc[-1]
        prior_day_df = df[dates < curr_day]
        pdh: Optional[float] = None
        pdl: Optional[float] = None
        if len(prior_day_df) > 0:
            prev_day = prior_day_df["time"].dt.date.iloc[-1]
            d_slice = prior_day_df[prior_day_df["time"].dt.date == prev_day]
            pdh = float(d_slice["high"].max())
            pdl = float(d_slice["low"].min())

        iso = df["time"].dt.isocalendar()
        curr_yw = (int(iso["year"].iloc[-1]), int(iso["week"].iloc[-1]))
        yw_series = list(zip(iso["year"].astype(int), iso["week"].astype(int)))
        prior_week_mask = [yw < curr_yw for yw in yw_series]
        prior_week_df = df[prior_week_mask]
        pwh: Optional[float] = None
        pwl: Optional[float] = None
        if len(prior_week_df) > 0:
            last_iso = prior_week_df["time"].dt.isocalendar()
            target_yw = (int(last_iso["year"].iloc[-1]), int(last_iso["week"].iloc[-1]))
            w_mask = [
                (int(y), int(w)) == target_yw
                for y, w in zip(last_iso["year"], last_iso["week"])
            ]
            w_slice = prior_week_df[w_mask]
            pwh = float(w_slice["high"].max())
            pwl = float(w_slice["low"].min())

        return pdh, pdl, pwh, pwl

    @staticmethod
    def _compute_premium_discount(
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        ms_report,
    ) -> tuple[Optional[float], Optional[float], Optional[float], ZoneDealingSide]:
        hi = ms_report.last_swing_high or float(np.max(highs[max(0, len(highs) - 30) :]))
        lo = ms_report.last_swing_low or float(np.min(lows[max(0, len(lows) - 30) :]))
        if hi <= lo:
            return lo, hi, None, ZoneDealingSide.UNKNOWN
        eq = 0.5 * (hi + lo)
        close = float(closes[-1])
        tol = 0.03 * (hi - lo)
        if abs(close - eq) <= tol:
            zone = ZoneDealingSide.EQUILIBRIUM
        elif close > eq:
            zone = ZoneDealingSide.PREMIUM
        else:
            zone = ZoneDealingSide.DISCOUNT
        return lo, hi, eq, zone

    @staticmethod
    def _classify_internal_external_liquidity(
        ms_report,
        range_low: Optional[float],
        range_high: Optional[float],
        pdh: Optional[float],
        pdl: Optional[float],
        pwh: Optional[float],
        pwl: Optional[float],
    ) -> tuple[list[LiquidityPool], list[LiquidityPool]]:
        internal: list[LiquidityPool] = []
        external: list[LiquidityPool] = []

        for label, price, side in (
            ("PDH", pdh, "BSL"),
            ("PDL", pdl, "SSL"),
            ("PWH", pwh, "BSL"),
            ("PWL", pwl, "SSL"),
        ):
            if price is not None:
                external.append(LiquidityPool(side=side, kind=label, price=price))

        if range_high is not None and range_low is not None:
            for sh in ms_report.swing_highs:
                if sh.price < range_high:
                    internal.append(
                        LiquidityPool(
                            side="BSL",
                            kind="INTERNAL",
                            price=sh.price,
                            created_at=sh.timestamp,
                        )
                    )
                else:
                    external.append(
                        LiquidityPool(
                            side="BSL",
                            kind="EXTERNAL",
                            price=sh.price,
                            created_at=sh.timestamp,
                        )
                    )
            for sl in ms_report.swing_lows:
                if sl.price > range_low:
                    internal.append(
                        LiquidityPool(
                            side="SSL",
                            kind="INTERNAL",
                            price=sl.price,
                            created_at=sl.timestamp,
                        )
                    )
                else:
                    external.append(
                        LiquidityPool(
                            side="SSL",
                            kind="EXTERNAL",
                            price=sl.price,
                            created_at=sl.timestamp,
                        )
                    )
        return internal, external

    def _detect_liquidity_sweeps(
        self,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        times: list[datetime],
        bsl_pools: list[LiquidityPool],
        ssl_pools: list[LiquidityPool],
    ) -> list[LiquiditySweepEvent]:
        sweeps: list[LiquiditySweepEvent] = []
        n = len(closes)
        start_idx = max(0, n - self.config.sweep_lookback_bars)

        for i in range(start_idx, n):
            ts = times[i]
            h, l, c = float(highs[i]), float(lows[i]), float(closes[i])

            for pool in bsl_pools:
                if pool.created_at is not None and ts <= pool.created_at:
                    continue
                if h > pool.price and c < pool.price:
                    pool.swept = True
                    pool.swept_at = ts
                    sweeps.append(
                        LiquiditySweepEvent(
                            side="BSL_SWEEP",
                            swept_level=pool.price,
                            wick_extreme=h,
                            close_price=c,
                            timestamp=ts,
                            bar_index=i,
                            source_kind=pool.kind,
                        )
                    )
                    break

            for pool in ssl_pools:
                if pool.created_at is not None and ts <= pool.created_at:
                    continue
                if l < pool.price and c > pool.price:
                    pool.swept = True
                    pool.swept_at = ts
                    sweeps.append(
                        LiquiditySweepEvent(
                            side="SSL_SWEEP",
                            swept_level=pool.price,
                            wick_extreme=l,
                            close_price=c,
                            timestamp=ts,
                            bar_index=i,
                            source_kind=pool.kind,
                        )
                    )
                    break
        return sweeps

    @staticmethod
    def _detect_inducements(
        ms_report,
        obs: list[OrderBlock],
        sweeps: list[LiquiditySweepEvent],
    ) -> list[InducementLevel]:
        inducements: list[InducementLevel] = []
        swept_prices = [s.swept_level for s in sweeps]

        for ob in obs:
            if ob.invalidated:
                continue
            if ob.direction == SMCDirection.BULLISH:
                # Internal swing low above the bullish OB acts as inducement
                cands = [sl for sl in ms_report.swing_lows if sl.price > ob.high and sl.timestamp > ob.created_at]
                if cands:
                    lvl = cands[0]
                    is_swept = any(abs(p - lvl.price) < 1e-6 for p in swept_prices)
                    inducements.append(
                        InducementLevel(
                            direction=SMCDirection.BULLISH,
                            price=lvl.price,
                            timestamp=lvl.timestamp,
                            swept=is_swept,
                        )
                    )
            else:
                cands = [sh for sh in ms_report.swing_highs if sh.price < ob.low and sh.timestamp > ob.created_at]
                if cands:
                    lvl = cands[0]
                    is_swept = any(abs(p - lvl.price) < 1e-6 for p in swept_prices)
                    inducements.append(
                        InducementLevel(
                            direction=SMCDirection.BEARISH,
                            price=lvl.price,
                            timestamp=lvl.timestamp,
                            swept=is_swept,
                        )
                    )
        return inducements

