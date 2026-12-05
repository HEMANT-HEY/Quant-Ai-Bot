"""Open exposure, duplicate position, and currency correlation checks."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Optional

from pydantic import BaseModel

from quant_ai.analysis.news_filter import extract_pair_currencies
from quant_ai.mt5.models import OrderSide, PositionInfo


class OpenRiskPosition(BaseModel):
    symbol: str
    side: OrderSide
    volume: float
    risk_pct: float
    ticket: Optional[int] = None
    strategy_name: Optional[str] = None


class ExposureReport(BaseModel):
    open_trade_count: int
    aggregate_open_risk_pct: float
    net_currency_exposure: dict[str, float]
    max_correlated_currency_risk_pct: float


class ExposureManager:
    """Evaluates portfolio exposure, duplicate trades, and correlated currency concentration."""

    def __init__(self, max_correlated_currency_risk_pct: float = 0.50) -> None:
        self.max_correlated_currency_risk_pct = max_correlated_currency_risk_pct

    def summarize(self, open_positions: Iterable[OpenRiskPosition]) -> ExposureReport:
        positions = list(open_positions)
        ccy_risk: dict[str, float] = defaultdict(float)
        total_risk = 0.0

        for pos in positions:
            total_risk += max(0.0, pos.risk_pct)
            base, quote = extract_pair_currencies(pos.symbol)
            sign = 1.0 if pos.side == OrderSide.BUY else -1.0
            if base:
                ccy_risk[base] += sign * pos.risk_pct
            if quote:
                ccy_risk[quote] -= sign * pos.risk_pct

        max_ccy = max((abs(v) for v in ccy_risk.values()), default=0.0)
        return ExposureReport(
            open_trade_count=len(positions),
            aggregate_open_risk_pct=round(total_risk, 4),
            net_currency_exposure={k: round(v, 4) for k, v in ccy_risk.items()},
            max_correlated_currency_risk_pct=round(max_ccy, 4),
        )

    def check_new_trade(
        self,
        symbol: str,
        side: OrderSide,
        new_risk_pct: float,
        open_positions: Iterable[OpenRiskPosition],
        max_simultaneous_trades: int,
        max_aggregate_risk_pct: float,
    ) -> tuple[bool, Optional[str]]:
        positions = list(open_positions)
        if len(positions) >= max_simultaneous_trades:
            return False, (
                f"Max simultaneous trades reached ({len(positions)}/{max_simultaneous_trades})."
            )

        # Duplicate symbol check (disallow piling multiple entries on same symbol)
        for pos in positions:
            if pos.symbol.upper() == symbol.upper():
                return False, f"Duplicate/concurrent position already open on {symbol}."

        current = self.summarize(positions)
        projected_agg = current.aggregate_open_risk_pct + new_risk_pct
        if projected_agg > max_aggregate_risk_pct + 1e-6:
            return False, (
                f"Projected aggregate open risk {projected_agg:.2f}% exceeds limit "
                f"{max_aggregate_risk_pct:.2f}%."
            )

        # Correlated currency concentration check
        projected = self.summarize(
            positions
            + [
                OpenRiskPosition(
                    symbol=symbol,
                    side=side,
                    volume=0.0,
                    risk_pct=new_risk_pct,
                )
            ]
        )
        if projected.max_correlated_currency_risk_pct > self.max_correlated_currency_risk_pct + 1e-6:
            return False, (
                f"Correlated currency exposure {projected.max_correlated_currency_risk_pct:.2f}% "
                f"exceeds limit {self.max_correlated_currency_risk_pct:.2f}%."
            )

        return True, None

    @staticmethod
    def from_mt5_positions(
        positions: Iterable[PositionInfo],
        default_risk_pct: float = 0.25,
    ) -> list[OpenRiskPosition]:
        return [
            OpenRiskPosition(
                symbol=p.symbol,
                side=p.side,
                volume=p.volume,
                risk_pct=default_risk_pct,
                ticket=p.ticket,
            )
            for p in positions
        ]

