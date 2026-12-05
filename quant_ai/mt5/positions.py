"""MT5 open position, pending order retrieval, and local state reconciliation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Optional

from quant_ai.mt5.connector import MT5Connector
from quant_ai.mt5.models import OrderSide, PendingOrderInfo, PositionInfo


_POSITION_TYPE_BUY = 0


@dataclass
class LocalTradeRecord:
    """Minimal representation of a locally persisted open trade for reconciliation."""

    client_order_id: str
    position_ticket: Optional[int]
    symbol: str
    side: OrderSide
    volume: float
    sl: float
    tp: float
    magic: int


@dataclass
class ReconciliationReport:
    """Result of comparing local trade records against live MT5 positions."""

    matched_tickets: list[int] = field(default_factory=list)
    missing_in_mt5: list[LocalTradeRecord] = field(default_factory=list)
    untracked_in_local: list[PositionInfo] = field(default_factory=list)
    mismatched_positions: list[dict[str, object]] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return (
            not self.missing_in_mt5
            and not self.untracked_in_local
            and not self.mismatched_positions
        )


class PositionService:
    """Reads live positions and pending orders from MT5 and reconciles local records."""

    def __init__(self, connector: MT5Connector) -> None:
        self._connector = connector

    def get_open_positions(
        self,
        symbol: Optional[str] = None,
        magic: Optional[int] = None,
    ) -> list[PositionInfo]:
        """Retrieve currently open MT5 positions, optionally filtered by symbol/magic."""
        self._connector.ensure_connected()
        kwargs = {"symbol": symbol} if symbol else {}
        raw = self._connector.backend.positions_get(**kwargs)
        if raw is None:
            return []

        positions: list[PositionInfo] = []
        for pos in raw:
            pos_magic = int(getattr(pos, "magic", 0) or 0)
            if magic is not None and pos_magic != magic:
                continue
            pos_type = int(getattr(pos, "type", 0))
            side = OrderSide.BUY if pos_type == _POSITION_TYPE_BUY else OrderSide.SELL
            epoch = float(getattr(pos, "time", 0) or 0)
            positions.append(
                PositionInfo(
                    ticket=int(getattr(pos, "ticket")),
                    symbol=str(getattr(pos, "symbol")),
                    side=side,
                    volume=float(getattr(pos, "volume")),
                    price_open=float(getattr(pos, "price_open")),
                    price_current=float(getattr(pos, "price_current")),
                    sl=float(getattr(pos, "sl", 0.0) or 0.0),
                    tp=float(getattr(pos, "tp", 0.0) or 0.0),
                    profit=float(getattr(pos, "profit", 0.0) or 0.0),
                    swap=float(getattr(pos, "swap", 0.0) or 0.0),
                    commission=float(getattr(pos, "commission", 0.0) or 0.0),
                    magic=pos_magic,
                    comment=str(getattr(pos, "comment", "") or ""),
                    time_open_utc=datetime.fromtimestamp(epoch, tz=timezone.utc),
                )
            )
        return positions

    def get_pending_orders(
        self,
        symbol: Optional[str] = None,
        magic: Optional[int] = None,
    ) -> list[PendingOrderInfo]:
        """Retrieve active pending orders from MT5."""
        self._connector.ensure_connected()
        kwargs = {"symbol": symbol} if symbol else {}
        raw = self._connector.backend.orders_get(**kwargs)
        if raw is None:
            return []

        orders: list[PendingOrderInfo] = []
        for order in raw:
            order_magic = int(getattr(order, "magic", 0) or 0)
            if magic is not None and order_magic != magic:
                continue
            epoch = float(getattr(order, "time_setup", 0) or 0)
            orders.append(
                PendingOrderInfo(
                    ticket=int(getattr(order, "ticket")),
                    symbol=str(getattr(order, "symbol")),
                    order_type=int(getattr(order, "type")),
                    volume_initial=float(getattr(order, "volume_initial")),
                    volume_current=float(getattr(order, "volume_current")),
                    price_open=float(getattr(order, "price_open")),
                    sl=float(getattr(order, "sl", 0.0) or 0.0),
                    tp=float(getattr(order, "tp", 0.0) or 0.0),
                    magic=order_magic,
                    comment=str(getattr(order, "comment", "") or ""),
                    time_setup_utc=datetime.fromtimestamp(epoch, tz=timezone.utc),
                )
            )
        return orders

    def reconcile(
        self,
        local_open_trades: Iterable[LocalTradeRecord],
        magic: Optional[int] = None,
    ) -> ReconciliationReport:
        """
        Synchronize local open trade records against live MT5 positions.
        Detects externally closed positions, untracked MT5 positions, and SL/TP/volume drift.
        """
        live_positions = self.get_open_positions(magic=magic)
        live_by_ticket = {p.ticket: p for p in live_positions}
        seen_tickets: set[int] = set()

        report = ReconciliationReport()
        for local in local_open_trades:
            if local.position_ticket is None or local.position_ticket not in live_by_ticket:
                report.missing_in_mt5.append(local)
                continue

            live = live_by_ticket[local.position_ticket]
            seen_tickets.add(live.ticket)
            report.matched_tickets.append(live.ticket)

            diffs: dict[str, tuple[object, object]] = {}
            if abs(live.volume - local.volume) > 1e-6:
                diffs["volume"] = (local.volume, live.volume)
            if abs(live.sl - local.sl) > 1e-6:
                diffs["sl"] = (local.sl, live.sl)
            if abs(live.tp - local.tp) > 1e-6:
                diffs["tp"] = (local.tp, live.tp)
            if live.side != local.side:
                diffs["side"] = (local.side.value, live.side.value)
            if diffs:
                report.mismatched_positions.append(
                    {"ticket": live.ticket, "client_order_id": local.client_order_id, "diffs": diffs}
                )

        for live in live_positions:
            if live.ticket not in seen_tickets:
                report.untracked_in_local.append(live)

        return report

