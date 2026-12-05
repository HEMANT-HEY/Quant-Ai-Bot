"""
Causal Market Structure Engine for QUANT AI.

Identifies swing highs/lows, HH/HL/LH/LL sequences, Break of Structure (BOS),
Change of Character (CHoCH), trend continuation, and potential reversals using
only completed pivots confirmed prior to the current bar.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class SwingType(str, Enum):
    HIGH = "HIGH"
    LOW = "LOW"


class StructureLabel(str, Enum):
    HH = "HH"
    HL = "HL"
    LH = "LH"
    LL = "LL"
    INITIAL = "INITIAL"


class StructureEventType(str, Enum):
    BOS = "BOS"
    CHOCH = "CHOCH"


class StructureBias(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    RANGING = "RANGING"


class StructurePhase(str, Enum):
    CONTINUATION = "TREND_CONTINUATION"
    POTENTIAL_REVERSAL = "POTENTIAL_REVERSAL"
    CONSOLIDATION = "CONSOLIDATION"


class SwingPoint(BaseModel):
    bar_index: int
    confirmed_at_index: int
    timestamp: datetime
    swing_type: SwingType
    price: float
    label: StructureLabel


class StructureBreakEvent(BaseModel):
    event_type: StructureEventType
    direction: StructureBias
    bar_index: int
    timestamp: datetime
    broken_level: float
    break_close: float


class MarketStructureReport(BaseModel):
    timeframe: str
    bias: StructureBias
    phase: StructurePhase
    swing_highs: list[SwingPoint] = Field(default_factory=list)
    swing_lows: list[SwingPoint] = Field(default_factory=list)
    recent_labels: list[str] = Field(default_factory=list)
    last_bos: Optional[StructureBreakEvent] = None
    last_choch: Optional[StructureBreakEvent] = None
    events: list[StructureBreakEvent] = Field(default_factory=list)
    last_swing_high: Optional[float] = None
    last_swing_low: Optional[float] = None


class MarketStructureAnalyzer:
    """Strictly causal market structure analyzer (zero look-ahead)."""

    def __init__(self, pivot_left: int = 3, pivot_right: int = 3) -> None:
        self.pivot_left = pivot_left
        self.pivot_right = pivot_right

    def analyze(self, df: pd.DataFrame, timeframe: str = "H1") -> MarketStructureReport:
        if df is None or len(df) < self.pivot_left + self.pivot_right + 2:
            return MarketStructureReport(
                timeframe=timeframe,
                bias=StructureBias.RANGING,
                phase=StructurePhase.CONSOLIDATION,
            )

        work = df.copy().reset_index(drop=True)
        work["time"] = pd.to_datetime(work["time"], utc=True)

        highs = work["high"].to_numpy(dtype=float)
        lows = work["low"].to_numpy(dtype=float)
        closes = work["close"].to_numpy(dtype=float)
        times = work["time"].tolist()

        swing_highs: list[SwingPoint] = []
        swing_lows: list[SwingPoint] = []
        events: list[StructureBreakEvent] = []

        # Walk forward bar-by-bar so every pivot/break is strictly causal at index t
        last_broken_high_idx: Optional[int] = None
        last_broken_low_idx: Optional[int] = None
        prev_bias = StructureBias.RANGING

        n = len(work)
        for t in range(self.pivot_left + self.pivot_right, n):
            cand = t - self.pivot_right
            if cand >= self.pivot_left:
                win_h = highs[cand - self.pivot_left : cand + self.pivot_right + 1]
                if highs[cand] >= np.max(win_h) and highs[cand] > highs[cand - 1]:
                    label = StructureLabel.INITIAL
                    if swing_highs:
                        label = (
                            StructureLabel.HH
                            if highs[cand] > swing_highs[-1].price
                            else StructureLabel.LH
                        )
                    swing_highs.append(
                        SwingPoint(
                            bar_index=cand,
                            confirmed_at_index=t,
                            timestamp=times[cand].to_pydatetime(),
                            swing_type=SwingType.HIGH,
                            price=float(highs[cand]),
                            label=label,
                        )
                    )

                win_l = lows[cand - self.pivot_left : cand + self.pivot_right + 1]
                if lows[cand] <= np.min(win_l) and lows[cand] < lows[cand - 1]:
                    label = StructureLabel.INITIAL
                    if swing_lows:
                        label = (
                            StructureLabel.HL
                            if lows[cand] > swing_lows[-1].price
                            else StructureLabel.LL
                        )
                    swing_lows.append(
                        SwingPoint(
                            bar_index=cand,
                            confirmed_at_index=t,
                            timestamp=times[cand].to_pydatetime(),
                            swing_type=SwingType.LOW,
                            price=float(lows[cand]),
                            label=label,
                        )
                    )

            # Check causal BOS / CHoCH at bar t close against latest confirmed swings
            if swing_highs:
                sh = swing_highs[-1]
                if closes[t] > sh.price and last_broken_high_idx != sh.bar_index:
                    ev_type = (
                        StructureEventType.CHOCH
                        if prev_bias == StructureBias.BEARISH
                        else StructureEventType.BOS
                    )
                    events.append(
                        StructureBreakEvent(
                            event_type=ev_type,
                            direction=StructureBias.BULLISH,
                            bar_index=t,
                            timestamp=times[t].to_pydatetime(),
                            broken_level=sh.price,
                            break_close=float(closes[t]),
                        )
                    )
                    last_broken_high_idx = sh.bar_index
                    prev_bias = StructureBias.BULLISH

            if swing_lows:
                sl = swing_lows[-1]
                if closes[t] < sl.price and last_broken_low_idx != sl.bar_index:
                    ev_type = (
                        StructureEventType.CHOCH
                        if prev_bias == StructureBias.BULLISH
                        else StructureEventType.BOS
                    )
                    events.append(
                        StructureBreakEvent(
                            event_type=ev_type,
                            direction=StructureBias.BEARISH,
                            bar_index=t,
                            timestamp=times[t].to_pydatetime(),
                            broken_level=sl.price,
                            break_close=float(closes[t]),
                        )
                    )
                    last_broken_low_idx = sl.bar_index
                    prev_bias = StructureBias.BEARISH

        all_swings = sorted(swing_highs + swing_lows, key=lambda s: s.bar_index)
        recent_labels = [s.label.value for s in all_swings[-6:] if s.label != StructureLabel.INITIAL]

        last_bos = next((e for e in reversed(events) if e.event_type == StructureEventType.BOS), None)
        last_choch = next((e for e in reversed(events) if e.event_type == StructureEventType.CHOCH), None)

        bias = prev_bias
        if bias == StructureBias.RANGING and len(swing_highs) >= 2 and len(swing_lows) >= 2:
            if swing_highs[-1].label == StructureLabel.HH and swing_lows[-1].label == StructureLabel.HL:
                bias = StructureBias.BULLISH
            elif swing_highs[-1].label == StructureLabel.LH and swing_lows[-1].label == StructureLabel.LL:
                bias = StructureBias.BEARISH

        if events and events[-1].event_type == StructureEventType.CHOCH:
            phase = StructurePhase.POTENTIAL_REVERSAL
        elif bias != StructureBias.RANGING and events and events[-1].event_type == StructureEventType.BOS:
            phase = StructurePhase.CONTINUATION
        else:
            phase = StructurePhase.CONSOLIDATION

        return MarketStructureReport(
            timeframe=timeframe,
            bias=bias,
            phase=phase,
            swing_highs=swing_highs[-10:],
            swing_lows=swing_lows[-10:],
            recent_labels=recent_labels,
            last_bos=last_bos,
            last_choch=last_choch,
            events=events[-10:],
            last_swing_high=swing_highs[-1].price if swing_highs else None,
            last_swing_low=swing_lows[-1].price if swing_lows else None,
        )

