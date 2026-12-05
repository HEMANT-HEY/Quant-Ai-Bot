"""
DST-aware Forex Trading Sessions & Activity Analyzer for QUANT AI.

Handles Asian (Tokyo), London, New York, London/NY Overlap, and daily rollover
windows using Python `zoneinfo` local market hours so daylight-saving transitions
in London and New York are respected automatically.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import BaseModel, Field


_TOKYO_TZ = ZoneInfo("Asia/Tokyo")
_LONDON_TZ = ZoneInfo("Europe/London")
_NY_TZ = ZoneInfo("America/New_York")


class ForexSession(str, Enum):
    ASIAN = "ASIAN"
    LONDON = "LONDON"
    NEW_YORK = "NEW_YORK"
    LONDON_NY_OVERLAP = "LONDON_NY_OVERLAP"
    OFF_HOURS = "OFF_HOURS"


class SessionActivity(str, Enum):
    HIGH = "HIGH"
    MODERATE = "MODERATE"
    LOW = "LOW"
    ROLLOVER_RISK = "ROLLOVER_RISK"


class SessionSnapshot(BaseModel):
    timestamp_utc: datetime
    active_sessions: list[ForexSession] = Field(default_factory=list)
    primary_session: ForexSession
    is_london_ny_overlap: bool = False
    is_weekend_closed: bool = False
    is_rollover_window: bool = False
    activity_level: SessionActivity
    session_avg_range_pips: Optional[float] = None
    session_avg_spread_points: Optional[float] = None
    liquidity_note: str


class SessionAnalyzer:
    """Timezone-aware Forex session detector and session volatility/spread analyzer."""

    @staticmethod
    def _ensure_utc(dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    def detect_sessions(self, timestamp_utc: datetime) -> list[ForexSession]:
        """Return all active Forex sessions at `timestamp_utc` accounting for DST."""
        utc_dt = self._ensure_utc(timestamp_utc)

        # Weekend closure: Friday >= 22:00 UTC through Sunday < 21:00 UTC
        wd = utc_dt.weekday()  # Mon=0 .. Sun=6
        if wd == 5 or (wd == 4 and utc_dt.hour >= 22) or (wd == 6 and utc_dt.hour < 21):
            return [ForexSession.OFF_HOURS]

        tokyo_dt = utc_dt.astimezone(_TOKYO_TZ)
        london_dt = utc_dt.astimezone(_LONDON_TZ)
        ny_dt = utc_dt.astimezone(_NY_TZ)

        active: list[ForexSession] = []
        # Tokyo cash/FX active window: 09:00 - 18:00 JST
        if 9 <= tokyo_dt.hour < 18:
            active.append(ForexSession.ASIAN)
        # London FX window: 08:00 - 17:00 Europe/London
        if 8 <= london_dt.hour < 17:
            active.append(ForexSession.LONDON)
        # New York FX window: 08:00 - 17:00 America/New_York
        if 8 <= ny_dt.hour < 17:
            active.append(ForexSession.NEW_YORK)

        if ForexSession.LONDON in active and ForexSession.NEW_YORK in active:
            active.append(ForexSession.LONDON_NY_OVERLAP)

        if not active:
            active.append(ForexSession.OFF_HOURS)
        return active

    def analyze(
        self,
        timestamp_utc: datetime,
        df: Optional[pd.DataFrame] = None,
        pip_size: float = 0.0001,
    ) -> SessionSnapshot:
        utc_dt = self._ensure_utc(timestamp_utc)
        wd = utc_dt.weekday()
        is_weekend = wd == 5 or (wd == 4 and utc_dt.hour >= 22) or (wd == 6 and utc_dt.hour < 21)

        # Rollover spread widening window: 21:00 - 22:15 UTC (17:00 NY close)
        ny_dt = utc_dt.astimezone(_NY_TZ)
        is_rollover = (not is_weekend) and (
            (ny_dt.hour == 16 and ny_dt.minute >= 50) or (ny_dt.hour == 17 and ny_dt.minute <= 15)
        )

        active = self.detect_sessions(utc_dt)
        is_overlap = ForexSession.LONDON_NY_OVERLAP in active

        if is_overlap:
            primary = ForexSession.LONDON_NY_OVERLAP
        elif ForexSession.LONDON in active:
            primary = ForexSession.LONDON
        elif ForexSession.NEW_YORK in active:
            primary = ForexSession.NEW_YORK
        elif ForexSession.ASIAN in active:
            primary = ForexSession.ASIAN
        else:
            primary = ForexSession.OFF_HOURS

        if is_weekend or is_rollover:
            activity = SessionActivity.ROLLOVER_RISK if is_rollover else SessionActivity.LOW
            note = "Market closed for weekend" if is_weekend else "NY 17:00 rollover window — wide spreads / low liquidity"
        elif is_overlap or primary in (ForexSession.LONDON, ForexSession.NEW_YORK):
            activity = SessionActivity.HIGH
            note = f"Peak institutional liquidity ({primary.value})"
        elif primary == ForexSession.ASIAN:
            activity = SessionActivity.MODERATE
            note = "Asian session — typically tighter ranges on EUR/GBP, active on JPY/AUD/NZD"
        else:
            activity = SessionActivity.LOW
            note = "Inter-session off-hours — lower participation"

        avg_range_pips: Optional[float] = None
        avg_spread_pts: Optional[float] = None
        if df is not None and len(df) > 0:
            work = df.copy()
            work["time"] = pd.to_datetime(work["time"], utc=True)
            # Filter bars matching current primary session for empirical session behavior
            mask = work["time"].apply(lambda t: primary in self.detect_sessions(t.to_pydatetime()))
            sess_df = work[mask] if mask.any() else work.tail(20)
            if len(sess_df) > 0 and pip_size > 0:
                avg_range_pips = round(
                    float((sess_df["high"].astype(float) - sess_df["low"].astype(float)).mean() / pip_size),
                    2,
                )
            if len(sess_df) > 0 and "spread" in sess_df.columns:
                avg_spread_pts = round(float(sess_df["spread"].astype(float).mean()), 2)

        return SessionSnapshot(
            timestamp_utc=utc_dt,
            active_sessions=active,
            primary_session=primary,
            is_london_ny_overlap=is_overlap,
            is_weekend_closed=is_weekend,
            is_rollover_window=is_rollover,
            activity_level=activity,
            session_avg_range_pips=avg_range_pips,
            session_avg_spread_points=avg_spread_pts,
            liquidity_note=note,
        )

