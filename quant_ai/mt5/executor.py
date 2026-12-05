"""MT5 order validation, placement, SL/TP modification, and closing with reconciliation."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from quant_ai.mt5.connector import MT5Connector
from quant_ai.mt5.market_data import MarketDataService
from quant_ai.mt5.models import (
    ExecutionResult,
    FillingMode,
    OrderCheckOutcome,
    OrderSide,
    PositionInfo,
    SymbolSpecification,
)
from quant_ai.mt5.positions import PositionService


logger = logging.getLogger("quant_ai.mt5.executor")

# Standard MT5 constants (matching MetaTrader5 module constants)
TRADE_ACTION_DEAL = 1
TRADE_ACTION_SLTP = 6

ORDER_TYPE_BUY = 0
ORDER_TYPE_SELL = 1

ORDER_TIME_GTC = 0

ORDER_FILLING_FOK = 0
ORDER_FILLING_IOC = 1
ORDER_FILLING_RETURN = 2

TRADE_RETCODE_DONE = 10009
TRADE_RETCODE_DONE_PARTIAL = 10010
TRADE_RETCODE_PLACED = 10008

RETCODE_DESCRIPTIONS: dict[int, str] = {
    10004: "Requote",
    10006: "Request rejected",
    10007: "Request canceled by trader",
    10008: "Order placed",
    10009: "Request completed",
    10010: "Only part of the request was completed",
    10011: "Request processing error",
    10012: "Request canceled by timeout",
    10013: "Invalid request",
    10014: "Invalid volume in the request",
    10015: "Invalid price in the request",
    10016: "Invalid stops in the request",
    10017: "Trade is disabled",
    10018: "Market is closed",
    10019: "There is not enough money to complete the request",
    10020: "Prices changed",
    10021: "There are no quotes to process the request",
    10024: "Too frequent requests",
    10026: "Autotrading disabled by server",
    10027: "Autotrading disabled by client terminal",
    10030: "Invalid order filling type",
    10031: "No connection with the trade server",
}

_FILLING_MAP: dict[FillingMode, int] = {
    FillingMode.FOK: ORDER_FILLING_FOK,
    FillingMode.IOC: ORDER_FILLING_IOC,
    FillingMode.RETURN: ORDER_FILLING_RETURN,
}


def round_price_to_tick(price: float, spec: SymbolSpecification) -> float:
    """Round price cleanly to broker tick_size and symbol digits."""
    if price <= 0.0:
        return 0.0
    step = spec.tick_size if spec.tick_size > 0 else spec.point
    rounded = round(price / step) * step
    return round(rounded, spec.digits)


def round_volume_down(volume: float, spec: SymbolSpecification) -> float:
    """Round volume DOWN to broker volume_step and clamp within [volume_min, volume_max]."""
    if volume < spec.volume_min:
        return 0.0
    step = spec.volume_step if spec.volume_step > 0 else 0.01
    steps = int((volume + 1e-12) // step)
    normalized = round(steps * step, 8)
    normalized = min(normalized, spec.volume_max)
    if normalized < spec.volume_min:
        return 0.0
    return normalized


class MT5Executor:
    """
    Executes market orders, SL/TP modifications, and position closes through MT5.

    Every order goes through symbol validation, stop-level verification,
    `order_check()`, `order_send()`, retcode verification, and position reconciliation.
    Uncertain execution states are flagged rather than blindly retried.
    """

    def __init__(
        self,
        connector: MT5Connector,
        market_data: MarketDataService,
        positions: PositionService,
        magic_number: int = 20261205,
        deviation_points: int = 20,
    ) -> None:
        self._connector = connector
        self._market_data = market_data
        self._positions = positions
        self._magic_number = magic_number
        self._deviation_points = deviation_points

    def select_filling_mode(self, spec: SymbolSpecification) -> int:
        for mode in (FillingMode.IOC, FillingMode.FOK, FillingMode.RETURN):
            if mode in spec.allowed_filling_modes:
                return _FILLING_MAP[mode]
        return ORDER_FILLING_RETURN

    def validate_stops(
        self,
        side: OrderSide,
        entry_price: float,
        sl: float,
        tp: float,
        spec: SymbolSpecification,
    ) -> tuple[float, float]:
        """Validate SL/TP direction and broker minimum stops_level distance."""
        sl_norm = round_price_to_tick(sl, spec) if sl > 0 else 0.0
        tp_norm = round_price_to_tick(tp, spec) if tp > 0 else 0.0
        min_distance = spec.stops_level * spec.point

        if sl_norm > 0:
            if side == OrderSide.BUY and sl_norm >= entry_price:
                raise ValueError(f"BUY SL ({sl_norm}) must be below entry ({entry_price}).")
            if side == OrderSide.SELL and sl_norm <= entry_price:
                raise ValueError(f"SELL SL ({sl_norm}) must be above entry ({entry_price}).")
            if abs(entry_price - sl_norm) + 1e-12 < min_distance:
                raise ValueError(
                    f"SL distance {abs(entry_price - sl_norm):.6f} violates broker stops_level ({min_distance:.6f})."
                )

        if tp_norm > 0:
            if side == OrderSide.BUY and tp_norm <= entry_price:
                raise ValueError(f"BUY TP ({tp_norm}) must be above entry ({entry_price}).")
            if side == OrderSide.SELL and tp_norm >= entry_price:
                raise ValueError(f"SELL TP ({tp_norm}) must be below entry ({entry_price}).")
            if abs(tp_norm - entry_price) + 1e-12 < min_distance:
                raise ValueError(
                    f"TP distance {abs(tp_norm - entry_price):.6f} violates broker stops_level ({min_distance:.6f})."
                )

        return sl_norm, tp_norm

    def check_order(self, request: dict[str, Any]) -> OrderCheckOutcome:
        """Run MT5 order_check() and order_calc_profit() prior to submission."""
        self._connector.ensure_connected()
        mt5 = self._connector.backend
        res = mt5.order_check(request)
        if res is None:
            err_code, err_msg = mt5.last_error()
            return OrderCheckOutcome(
                valid=False,
                retcode=err_code,
                comment=f"order_check returned None: {err_msg}",
            )

        retcode = int(getattr(res, "retcode", -1))
        estimated_profit = 0.0
        if request.get("tp", 0.0) and request.get("action") == TRADE_ACTION_DEAL:
            calc = mt5.order_calc_profit(
                request["type"],
                request["symbol"],
                request["volume"],
                request["price"],
                request["tp"],
            )
            if calc is not None:
                estimated_profit = float(calc)

        return OrderCheckOutcome(
            valid=(retcode == 0 or retcode == TRADE_RETCODE_DONE),
            retcode=retcode,
            comment=str(getattr(res, "comment", "") or ""),
            balance=float(getattr(res, "balance", 0.0) or 0.0),
            equity=float(getattr(res, "equity", 0.0) or 0.0),
            margin=float(getattr(res, "margin", 0.0) or 0.0),
            margin_free=float(getattr(res, "margin_free", 0.0) or 0.0),
            margin_level=float(getattr(res, "margin_level", 0.0) or 0.0),
            estimated_profit=estimated_profit,
        )

    def place_market_order(
        self,
        symbol: str,
        side: OrderSide,
        volume: float,
        sl: float,
        tp: float,
        client_order_id: Optional[str] = None,
    ) -> ExecutionResult:
        """
        Validate, check, submit, and reconcile a BUY or SELL market order.

        Refuses orders with missing/invalid SL, invalid lot sizes, or failed order_check().
        """
        cid = client_order_id or f"qa-{uuid.uuid4().hex[:12]}"
        now = datetime.now(timezone.utc)

        if sl <= 0.0:
            raise ValueError("Refusing to place market order without a valid stop-loss (sl > 0).")

        health = self._connector.ensure_connected()
        if not health.trade_allowed:
            return ExecutionResult(
                success=False,
                retcode=10027,
                retcode_description=RETCODE_DESCRIPTIONS[10027],
                volume=volume,
                comment="Terminal autotrading is disabled.",
                client_order_id=cid,
                executed_at_utc=now,
            )

        spec = self._market_data.get_symbol_specification(symbol)
        tick = self._market_data.get_tick(symbol, now_utc=now)
        normalized_vol = round_volume_down(volume, spec)
        if normalized_vol <= 0.0:
            raise ValueError(
                f"Requested volume {volume} is below broker minimum {spec.volume_min} for {symbol}."
            )

        # Prevent duplicate execution for the same client_order_id
        existing = [
            p for p in self._positions.get_open_positions(symbol=symbol, magic=self._magic_number)
            if p.comment == cid
        ]
        if existing:
            pos = existing[0]
            return ExecutionResult(
                success=True,
                retcode=TRADE_RETCODE_DONE,
                retcode_description="Idempotent match: position already open",
                position_ticket=pos.ticket,
                requested_price=pos.price_open,
                executed_price=pos.price_open,
                slippage_points=0.0,
                volume=pos.volume,
                comment=cid,
                client_order_id=cid,
                reconciled=True,
                executed_at_utc=now,
            )

        requested_price = tick.ask if side == OrderSide.BUY else tick.bid
        sl_norm, tp_norm = self.validate_stops(side, requested_price, sl, tp, spec)

        request = {
            "action": TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": normalized_vol,
            "type": ORDER_TYPE_BUY if side == OrderSide.BUY else ORDER_TYPE_SELL,
            "price": round_price_to_tick(requested_price, spec),
            "sl": sl_norm,
            "tp": tp_norm,
            "deviation": self._deviation_points,
            "magic": self._magic_number,
            "comment": cid,
            "type_time": ORDER_TIME_GTC,
            "type_filling": self.select_filling_mode(spec),
        }

        check = self.check_order(request)
        if not check.valid:
            logger.warning(
                "order_check failed for %s %s %.2f lots: retcode=%s comment=%s",
                symbol,
                side.value,
                normalized_vol,
                check.retcode,
                check.comment,
            )
            return ExecutionResult(
                success=False,
                retcode=check.retcode,
                retcode_description=RETCODE_DESCRIPTIONS.get(check.retcode, check.comment),
                requested_price=request["price"],
                volume=normalized_vol,
                comment=f"Pre-flight order_check failed: {check.comment}",
                client_order_id=cid,
                executed_at_utc=datetime.now(timezone.utc),
            )

        raw_result = self._connector.backend.order_send(request)
        if raw_result is None:
            err_code, err_msg = self._connector.backend.last_error()
            logger.error(
                "order_send returned None (UNCERTAIN STATE) for cid=%s: code=%s msg=%s",
                cid,
                err_code,
                err_msg,
            )
            return ExecutionResult(
                success=False,
                uncertain=True,
                retcode=int(err_code),
                retcode_description=f"Uncertain execution: order_send returned None ({err_msg})",
                requested_price=request["price"],
                volume=normalized_vol,
                comment=err_msg,
                client_order_id=cid,
                executed_at_utc=datetime.now(timezone.utc),
            )

        retcode = int(getattr(raw_result, "retcode", -1))
        done_codes = {TRADE_RETCODE_DONE, TRADE_RETCODE_DONE_PARTIAL, TRADE_RETCODE_PLACED}
        success = retcode in done_codes
        executed_price = float(getattr(raw_result, "price", 0.0) or 0.0)
        slippage_points = (
            round((executed_price - request["price"]) / spec.point, 2)
            if executed_price > 0 and spec.point > 0
            else None
        )

        order_ticket = getattr(raw_result, "order", None)
        deal_ticket = getattr(raw_result, "deal", None)
        position_ticket: Optional[int] = None
        reconciled = False

        if success:
            live_positions = self._positions.get_open_positions(
                symbol=symbol, magic=self._magic_number
            )
            matched = self._match_executed_position(live_positions, cid, order_ticket)
            if matched is not None:
                position_ticket = matched.ticket
                executed_price = matched.price_open
                reconciled = True
            else:
                logger.warning(
                    "Order retcode=%s for cid=%s, but open position could not yet be reconciled.",
                    retcode,
                    cid,
                )

        return ExecutionResult(
            success=success,
            uncertain=False,
            retcode=retcode,
            retcode_description=RETCODE_DESCRIPTIONS.get(
                retcode, str(getattr(raw_result, "comment", "") or "")
            ),
            order_ticket=int(order_ticket) if order_ticket else None,
            deal_ticket=int(deal_ticket) if deal_ticket else None,
            position_ticket=position_ticket,
            requested_price=request["price"],
            executed_price=executed_price if executed_price > 0 else None,
            slippage_points=slippage_points,
            volume=float(getattr(raw_result, "volume", normalized_vol) or normalized_vol),
            comment=str(getattr(raw_result, "comment", "") or ""),
            client_order_id=cid,
            reconciled=reconciled,
            executed_at_utc=datetime.now(timezone.utc),
        )

    def modify_position_sl_tp(
        self,
        ticket: int,
        new_sl: float,
        new_tp: float,
    ) -> ExecutionResult:
        """Modify SL and TP for an open MT5 position after validating stops_level."""
        now = datetime.now(timezone.utc)
        positions = [p for p in self._positions.get_open_positions() if p.ticket == ticket]
        if not positions:
            raise ValueError(f"Open position ticket {ticket} not found in MT5.")

        pos = positions[0]
        spec = self._market_data.get_symbol_specification(pos.symbol)
        sl_norm, tp_norm = self.validate_stops(pos.side, pos.price_current, new_sl, new_tp, spec)

        request = {
            "action": TRADE_ACTION_SLTP,
            "symbol": pos.symbol,
            "position": pos.ticket,
            "sl": sl_norm,
            "tp": tp_norm,
            "magic": self._magic_number,
        }

        check = self.check_order(request)
        if not check.valid:
            return ExecutionResult(
                success=False,
                retcode=check.retcode,
                retcode_description=RETCODE_DESCRIPTIONS.get(check.retcode, check.comment),
                position_ticket=pos.ticket,
                volume=pos.volume,
                comment=f"SL/TP modification order_check failed: {check.comment}",
                executed_at_utc=datetime.now(timezone.utc),
            )

        res = self._connector.backend.order_send(request)
        if res is None:
            err_code, err_msg = self._connector.backend.last_error()
            return ExecutionResult(
                success=False,
                uncertain=True,
                retcode=int(err_code),
                retcode_description=f"SL/TP modify uncertain: {err_msg}",
                position_ticket=pos.ticket,
                volume=pos.volume,
                comment=err_msg,
                executed_at_utc=now,
            )

        retcode = int(getattr(res, "retcode", -1))
        return ExecutionResult(
            success=(retcode == TRADE_RETCODE_DONE),
            retcode=retcode,
            retcode_description=RETCODE_DESCRIPTIONS.get(retcode, str(getattr(res, "comment", ""))),
            position_ticket=pos.ticket,
            volume=pos.volume,
            comment=str(getattr(res, "comment", "") or ""),
            reconciled=(retcode == TRADE_RETCODE_DONE),
            executed_at_utc=datetime.now(timezone.utc),
        )

    def close_position(
        self,
        ticket: int,
        volume: Optional[float] = None,
        reason: str = "close",
    ) -> ExecutionResult:
        """Close (fully or partially) an open MT5 position using an opposite market deal."""
        now = datetime.now(timezone.utc)
        positions = [p for p in self._positions.get_open_positions() if p.ticket == ticket]
        if not positions:
            raise ValueError(f"Open position ticket {ticket} not found in MT5.")

        pos = positions[0]
        spec = self._market_data.get_symbol_specification(pos.symbol)
        tick = self._market_data.get_tick(pos.symbol, now_utc=now)

        close_vol = pos.volume if volume is None else round_volume_down(min(volume, pos.volume), spec)
        if close_vol <= 0.0:
            raise ValueError(f"Invalid close volume {volume} for position {ticket}.")

        close_type = ORDER_TYPE_SELL if pos.side == OrderSide.BUY else ORDER_TYPE_BUY
        close_price = tick.bid if pos.side == OrderSide.BUY else tick.ask

        request = {
            "action": TRADE_ACTION_DEAL,
            "symbol": pos.symbol,
            "volume": close_vol,
            "type": close_type,
            "position": pos.ticket,
            "price": round_price_to_tick(close_price, spec),
            "deviation": self._deviation_points,
            "magic": self._magic_number,
            "comment": reason[:31],
            "type_time": ORDER_TIME_GTC,
            "type_filling": self.select_filling_mode(spec),
        }

        res = self._connector.backend.order_send(request)
        if res is None:
            err_code, err_msg = self._connector.backend.last_error()
            return ExecutionResult(
                success=False,
                uncertain=True,
                retcode=int(err_code),
                retcode_description=f"Close position uncertain: {err_msg}",
                position_ticket=pos.ticket,
                requested_price=request["price"],
                volume=close_vol,
                comment=err_msg,
                executed_at_utc=datetime.now(timezone.utc),
            )

        retcode = int(getattr(res, "retcode", -1))
        success = retcode in {TRADE_RETCODE_DONE, TRADE_RETCODE_DONE_PARTIAL}
        executed_price = float(getattr(res, "price", 0.0) or 0.0)
        return ExecutionResult(
            success=success,
            retcode=retcode,
            retcode_description=RETCODE_DESCRIPTIONS.get(retcode, str(getattr(res, "comment", ""))),
            order_ticket=int(getattr(res, "order", 0) or 0) or None,
            deal_ticket=int(getattr(res, "deal", 0) or 0) or None,
            position_ticket=pos.ticket,
            requested_price=request["price"],
            executed_price=executed_price if executed_price > 0 else None,
            volume=close_vol,
            comment=str(getattr(res, "comment", "") or ""),
            reconciled=success,
            executed_at_utc=datetime.now(timezone.utc),
        )

    @staticmethod
    def _match_executed_position(
        positions: list[PositionInfo],
        client_order_id: str,
        order_ticket: Optional[int],
    ) -> Optional[PositionInfo]:
        for pos in positions:
            if pos.comment == client_order_id:
                return pos
        if order_ticket:
            for pos in positions:
                if pos.ticket == int(order_ticket):
                    return pos
        return None

