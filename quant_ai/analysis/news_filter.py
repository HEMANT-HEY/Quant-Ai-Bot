"""
Economic Calendar & High-Impact News Filter for QUANT AI.

Identifies affected currencies for major macro releases (CPI, NFP, FOMC,
interest rates, GDP, unemployment, inflation, central banks) and applies
configurable pre/post-event blackout windows. Never fabricates events.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Iterable, Optional

from pydantic import BaseModel, Field


class EconomicCategory(str, Enum):
    CPI = "CPI"
    NFP = "NFP"
    FOMC = "FOMC"
    INTEREST_RATE = "INTEREST_RATE"
    GDP = "GDP"
    UNEMPLOYMENT = "UNEMPLOYMENT"
    INFLATION = "INFLATION"
    CENTRAL_BANK = "CENTRAL_BANK"
    OTHER = "OTHER"


class EventImpact(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class EconomicEvent(BaseModel):
    event_id: str
    title: str
    currency: str
    category: EconomicCategory = EconomicCategory.OTHER
    impact: EventImpact
    scheduled_utc: datetime
    source: str = "calendar"


class NewsFilterConfig(BaseModel):
    pre_event_minutes: int = Field(default=30, ge=0, le=240)
    post_event_minutes: int = Field(default=30, ge=0, le=240)
    block_medium_impact: bool = False
    require_calendar_data: bool = False


class NewsFilterResult(BaseModel):
    allowed: bool
    calendar_available: bool
    blocking_events: list[EconomicEvent] = Field(default_factory=list)
    reason: Optional[str] = None


def extract_pair_currencies(symbol: str) -> tuple[str, str]:
    clean = symbol.strip().upper()
    if len(clean) >= 6:
        return clean[:3], clean[3:6]
    return clean, ""


class EconomicNewsFilter:
    """Evaluates whether trading a currency pair is restricted due to scheduled news."""

    def __init__(self, config: Optional[NewsFilterConfig] = None) -> None:
        self.config = config or NewsFilterConfig()

    def evaluate(
        self,
        symbol: str,
        at_utc: datetime,
        events: Optional[Iterable[EconomicEvent]],
        calendar_available: bool = True,
    ) -> NewsFilterResult:
        ref = at_utc if at_utc.tzinfo else at_utc.replace(tzinfo=timezone.utc)
        ref = ref.astimezone(timezone.utc)

        if not calendar_available or events is None:
            if self.config.require_calendar_data:
                return NewsFilterResult(
                    allowed=False,
                    calendar_available=False,
                    reason="Economic calendar required but unavailable; blocking new entries.",
                )
            return NewsFilterResult(
                allowed=True,
                calendar_available=False,
                reason="Economic calendar unavailable (non-blocking mode).",
            )

        base_ccy, quote_ccy = extract_pair_currencies(symbol)
        currencies = {c for c in (base_ccy, quote_ccy) if c}

        pre_delta = timedelta(minutes=self.config.pre_event_minutes)
        post_delta = timedelta(minutes=self.config.post_event_minutes)

        blocking: list[EconomicEvent] = []
        for ev in events:
            if ev.currency.upper() not in currencies:
                continue
            if ev.impact == EventImpact.LOW:
                continue
            if ev.impact == EventImpact.MEDIUM and not self.config.block_medium_impact:
                continue

            ev_time = (
                ev.scheduled_utc
                if ev.scheduled_utc.tzinfo
                else ev.scheduled_utc.replace(tzinfo=timezone.utc)
            ).astimezone(timezone.utc)
            if (ev_time - pre_delta) <= ref <= (ev_time + post_delta):
                blocking.append(ev)

        if blocking:
            names = ", ".join(f"{e.currency} {e.title}" for e in blocking[:3])
            return NewsFilterResult(
                allowed=False,
                calendar_available=True,
                blocking_events=blocking,
                reason=f"Blocked by scheduled news window: {names}",
            )

        return NewsFilterResult(allowed=True, calendar_available=True)

