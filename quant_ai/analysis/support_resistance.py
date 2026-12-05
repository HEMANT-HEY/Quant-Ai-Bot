"""
Causal Support, Resistance, Supply/Demand Zones, and Price Action Engine.

Detects key S/R levels, supply/demand zones, range boundaries, breakouts,
retests, rejections, and false breakouts strictly from historical completed bars.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from quant_ai.analysis.indicators import IndicatorEngine
from quant_ai.analysis.market_structure import MarketStructureAnalyzer


class ZoneType(str, Enum):
    SUPPORT = "SUPPORT"
    RESISTANCE = "RESISTANCE"
    SUPPLY = "SUPPLY"
    DEMAND = "DEMAND"


class PriceActionEvent(str, Enum):
    BREAKOUT_UP = "BREAKOUT_UP"
    BREAKOUT_DOWN = "BREAKOUT_DOWN"
    RETEST_SUPPORT = "RETEST_SUPPORT"
    RETEST_RESISTANCE = "RETEST_RESISTANCE"
    REJECTION_HIGH = "REJECTION_HIGH"
    REJECTION_LOW = "REJECTION_LOW"
    FALSE_BREAKOUT_UP = "FALSE_BREAKOUT_UP"
    FALSE_BREAKOUT_DOWN = "FALSE_BREAKOUT_DOWN"
    IN_RANGE = "IN_RANGE"


class PriceZone(BaseModel):
    zone_type: ZoneType
    level: float
    lower: float
    upper: float
    touches: int = 1
    created_at: datetime
    mitigated: bool = False


class SupportResistanceReport(BaseModel):
    supports: list[PriceZone] = Field(default_factory=list)
    resistances: list[PriceZone] = Field(default_factory=list)
    supply_zones: list[PriceZone] = Field(default_factory=list)
    demand_zones: list[PriceZone] = Field(default_factory=list)
    nearest_support: Optional[float] = None
    nearest_resistance: Optional[float] = None
    range_high: Optional[float] = None
    range_low: Optional[float] = None
    range_width_atr: Optional[float] = None
    price_action_events: list[PriceActionEvent] = Field(default_factory=list)


class SupportResistanceAnalyzer:
    """Identifies causal S/R clusters, supply/demand zones, and latest bar price action."""

    def __init__(
        self,
        pivot_left: int = 3,
        pivot_right: int = 3,
        cluster_tolerance_atr: float = 0.4,
        range_lookback: int = 40,
    ) -> None:
        self._ms = MarketStructureAnalyzer(pivot_left=pivot_left, pivot_right=pivot_right)
        self._ind = IndicatorEngine()
        self._cluster_tol_atr = cluster_tolerance_atr
        self._range_lookback = range_lookback

    def analyze(self, df: pd.DataFrame, timeframe: str = "H1") -> SupportResistanceReport:
        if df is None or len(df) < 10:
            return SupportResistanceReport()

        ind_df = self._ind.compute(df)
        atr = float(ind_df["atr_14"].iloc[-1])
        atr = atr if atr > 1e-12 else float((ind_df["high"] - ind_df["low"]).mean())
        tol = max(atr * self._cluster_tol_atr, 1e-6)

        # Exclude the very last bar when building pre-existing levels so latest bar PA can test against them
        prior_df = ind_df.iloc[:-1].reset_index(drop=True)
        ms_prior = self._ms.analyze(prior_df, timeframe=timeframe)

        supports = self._cluster_levels(
            [(s.price, s.timestamp) for s in ms_prior.swing_lows],
            ZoneType.SUPPORT,
            tol,
        )
        resistances = self._cluster_levels(
            [(s.price, s.timestamp) for s in ms_prior.swing_highs],
            ZoneType.RESISTANCE,
            tol,
        )

        # Fallback range boundaries from prior window if pivots are sparse
        win = prior_df.iloc[max(0, len(prior_df) - self._range_lookback) :]
        range_high = float(win["high"].max())
        range_low = float(win["low"].min())
        range_width_atr = round((range_high - range_low) / max(atr, 1e-12), 2)

        if not supports:
            supports.append(
                PriceZone(
                    zone_type=ZoneType.SUPPORT,
                    level=range_low,
                    lower=range_low - 0.25 * tol,
                    upper=range_low + 0.25 * tol,
                    touches=1,
                    created_at=win.loc[win["low"].astype(float).idxmin(), "time"].to_pydatetime(),
                )
            )
        if not resistances:
            resistances.append(
                PriceZone(
                    zone_type=ZoneType.RESISTANCE,
                    level=range_high,
                    lower=range_high - 0.25 * tol,
                    upper=range_high + 0.25 * tol,
                    touches=1,
                    created_at=win.loc[win["high"].astype(float).idxmax(), "time"].to_pydatetime(),
                )
            )

        supply_zones, demand_zones = self._detect_supply_demand_zones(ind_df, atr)

        last = ind_df.iloc[-1]
        prev = ind_df.iloc[-2]
        last_close = float(last["close"])
        last_high = float(last["high"])
        last_low = float(last["low"])
        prev_close = float(prev["close"])

        below_sups = [z.level for z in supports if z.level <= last_close + tol]
        above_ress = [z.level for z in resistances if z.level >= last_close - tol]
        nearest_sup = max(below_sups) if below_sups else min(z.level for z in supports)
        nearest_res = min(above_ress) if above_ress else max(z.level for z in resistances)

        pa_events: list[PriceActionEvent] = []
        if prev_close <= nearest_res and last_close > nearest_res:
            pa_events.append(PriceActionEvent.BREAKOUT_UP)
        elif prev_close >= nearest_sup and last_close < nearest_sup:
            pa_events.append(PriceActionEvent.BREAKOUT_DOWN)

        # False breakout: wick or prior close poked through level, latest bar closes back inside
        if (last_high > nearest_res and last_close < nearest_res) or (
            prev_close > nearest_res and last_close < nearest_res
        ):
            pa_events.append(PriceActionEvent.FALSE_BREAKOUT_UP)
            pa_events.append(PriceActionEvent.REJECTION_HIGH)
        if (last_low < nearest_sup and last_close > nearest_sup) or (
            prev_close < nearest_sup and last_close > nearest_sup
        ):
            pa_events.append(PriceActionEvent.FALSE_BREAKOUT_DOWN)
            pa_events.append(PriceActionEvent.REJECTION_LOW)

        if abs(last_low - nearest_sup) <= tol and last_close > nearest_sup:
            pa_events.append(PriceActionEvent.RETEST_SUPPORT)
        if abs(last_high - nearest_res) <= tol and last_close < nearest_res:
            pa_events.append(PriceActionEvent.RETEST_RESISTANCE)

        if not pa_events and nearest_sup <= last_close <= nearest_res:
            pa_events.append(PriceActionEvent.IN_RANGE)

        return SupportResistanceReport(
            supports=sorted(supports, key=lambda z: z.level, reverse=True),
            resistances=sorted(resistances, key=lambda z: z.level),
            supply_zones=supply_zones[-5:],
            demand_zones=demand_zones[-5:],
            nearest_support=nearest_sup,
            nearest_resistance=nearest_res,
            range_high=range_high,
            range_low=range_low,
            range_width_atr=range_width_atr,
            price_action_events=list(dict.fromkeys(pa_events)),
        )

    @staticmethod
    def _cluster_levels(
        points: list[tuple[float, datetime]],
        zone_type: ZoneType,
        tol: float,
    ) -> list[PriceZone]:
        clusters: list[list[tuple[float, datetime]]] = []
        for price, ts in points:
            placed = False
            for grp in clusters:
                mean_p = float(np.mean([p for p, _ in grp]))
                if abs(price - mean_p) <= tol:
                    grp.append((price, ts))
                    placed = True
                    break
            if not placed:
                clusters.append([(price, ts)])

        zones: list[PriceZone] = []
        for grp in clusters:
            prices = [p for p, _ in grp]
            avg = float(np.mean(prices))
            zones.append(
                PriceZone(
                    zone_type=zone_type,
                    level=avg,
                    lower=min(prices) - 0.25 * tol,
                    upper=max(prices) + 0.25 * tol,
                    touches=len(grp),
                    created_at=grp[-1][1],
                )
            )
        return zones

    @staticmethod
    def _detect_supply_demand_zones(
        df: pd.DataFrame,
        atr: float,
    ) -> tuple[list[PriceZone], list[PriceZone]]:
        """
        Detect base candles preceding impulsive >= 1.5*ATR departure candles,
        marking mitigated=True if later completed bars revisit into the zone.
        """
        supply: list[PriceZone] = []
        demand: list[PriceZone] = []
        if len(df) < 4:
            return supply, demand

        for i in range(1, len(df) - 1):
            base = df.iloc[i - 1]
            impulse = df.iloc[i]
            imp_body = abs(float(impulse["close"]) - float(impulse["open"]))
            base_body = abs(float(base["close"]) - float(base["open"]))
            if imp_body < 1.5 * atr or base_body > imp_body * 0.6:
                continue

            z_low = float(base["low"])
            z_high = float(base["high"])
            ts = base["time"].to_pydatetime()
            later = df.iloc[i + 1 :]

            if float(impulse["close"]) > float(impulse["open"]):
                mitigated = bool((later["low"].astype(float) <= z_high).any())
                demand.append(
                    PriceZone(
                        zone_type=ZoneType.DEMAND,
                        level=0.5 * (z_low + z_high),
                        lower=z_low,
                        upper=z_high,
                        created_at=ts,
                        mitigated=mitigated,
                    )
                )
            else:
                mitigated = bool((later["high"].astype(float) >= z_low).any())
                supply.append(
                    PriceZone(
                        zone_type=ZoneType.SUPPLY,
                        level=0.5 * (z_low + z_high),
                        lower=z_low,
                        upper=z_high,
                        created_at=ts,
                        mitigated=mitigated,
                    )
                )

        return supply, demand

