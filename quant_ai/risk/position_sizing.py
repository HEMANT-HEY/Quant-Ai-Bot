"""Professional equity-based position sizing engine for QUANT AI."""

from __future__ import annotations

import math
from typing import Callable, Optional

from pydantic import BaseModel, Field

from quant_ai.mt5.executor import round_volume_down
from quant_ai.mt5.models import OrderSide, SymbolSpecification


class PositionSizeResult(BaseModel):
    valid: bool
    lots: float
    risk_amount: float
    risk_pct: float
    estimated_sl_loss: float
    estimated_margin: float
    rejection_reason: Optional[str] = None


class PositionSizer:
    """
    Calculates position lot size strictly from account equity, risk %, SL distance,
    and broker symbol specifications (tick size, tick value, contract size, volume step).
    Always rounds DOWN to broker volume_step and checks free margin.
    """

    def calculate(
        self,
        account_equity: float,
        free_margin: float,
        leverage: int,
        risk_pct: float,
        entry_price: float,
        sl_price: float,
        side: OrderSide,
        spec: SymbolSpecification,
        order_calc_profit_fn: Optional[Callable[[int, str, float, float, float], Optional[float]]] = None,
    ) -> PositionSizeResult:
        if account_equity <= 0.0:
            return PositionSizeResult(
                valid=False,
                lots=0.0,
                risk_amount=0.0,
                risk_pct=risk_pct,
                estimated_sl_loss=0.0,
                estimated_margin=0.0,
                rejection_reason="Account equity must be positive.",
            )

        if risk_pct <= 0.0:
            return PositionSizeResult(
                valid=False,
                lots=0.0,
                risk_amount=0.0,
                risk_pct=risk_pct,
                estimated_sl_loss=0.0,
                estimated_margin=0.0,
                rejection_reason="Risk percentage must be positive.",
            )

        sl_distance = abs(entry_price - sl_price)
        if sl_price <= 0.0 or sl_distance <= 1e-12:
            return PositionSizeResult(
                valid=False,
                lots=0.0,
                risk_amount=0.0,
                risk_pct=risk_pct,
                estimated_sl_loss=0.0,
                estimated_margin=0.0,
                rejection_reason="Invalid stop-loss distance.",
            )

        if side == OrderSide.BUY and sl_price >= entry_price:
            return PositionSizeResult(
                valid=False,
                lots=0.0,
                risk_amount=0.0,
                risk_pct=risk_pct,
                estimated_sl_loss=0.0,
                estimated_margin=0.0,
                rejection_reason="BUY stop-loss must be below entry price.",
            )
        if side == OrderSide.SELL and sl_price <= entry_price:
            return PositionSizeResult(
                valid=False,
                lots=0.0,
                risk_amount=0.0,
                risk_pct=risk_pct,
                estimated_sl_loss=0.0,
                estimated_margin=0.0,
                rejection_reason="SELL stop-loss must be above entry price.",
            )

        target_risk_amount = account_equity * (risk_pct / 100.0)
        loss_per_lot = self._loss_for_one_lot(
            side=side,
            entry_price=entry_price,
            sl_price=sl_price,
            spec=spec,
            order_calc_profit_fn=order_calc_profit_fn,
        )
        if loss_per_lot <= 1e-12:
            return PositionSizeResult(
                valid=False,
                lots=0.0,
                risk_amount=target_risk_amount,
                risk_pct=risk_pct,
                estimated_sl_loss=0.0,
                estimated_margin=0.0,
                rejection_reason="Calculated loss per lot is non-positive.",
            )

        raw_lots = target_risk_amount / loss_per_lot
        lots = round_volume_down(raw_lots, spec)
        if lots <= 0.0:
            min_lot_loss = loss_per_lot * spec.volume_min
            return PositionSizeResult(
                valid=False,
                lots=0.0,
                risk_amount=target_risk_amount,
                risk_pct=risk_pct,
                estimated_sl_loss=min_lot_loss,
                estimated_margin=0.0,
                rejection_reason=(
                    f"Risk budget ({target_risk_amount:.2f}) insufficient for minimum lot "
                    f"{spec.volume_min} (min SL loss={min_lot_loss:.2f})."
                ),
            )

        estimated_loss = round(lots * loss_per_lot, 2)
        if estimated_loss > target_risk_amount * 1.01:
            # Round down one step if numerical rounding nudged slightly over budget
            lots = round_volume_down(max(0.0, lots - spec.volume_step), spec)
            estimated_loss = round(lots * loss_per_lot, 2)
            if lots <= 0.0:
                return PositionSizeResult(
                    valid=False,
                    lots=0.0,
                    risk_amount=target_risk_amount,
                    risk_pct=risk_pct,
                    estimated_sl_loss=0.0,
                    estimated_margin=0.0,
                    rejection_reason="Rounding down to respect risk budget yielded zero lots.",
                )

        eff_leverage = max(1, leverage)
        est_margin = (lots * spec.contract_size * entry_price) / eff_leverage
        if free_margin < est_margin * 1.1:
            return PositionSizeResult(
                valid=False,
                lots=0.0,
                risk_amount=target_risk_amount,
                risk_pct=risk_pct,
                estimated_sl_loss=estimated_loss,
                estimated_margin=round(est_margin, 2),
                rejection_reason=(
                    f"Insufficient free margin ({free_margin:.2f}) for required margin "
                    f"({est_margin:.2f} + 10% buffer)."
                ),
            )

        return PositionSizeResult(
            valid=True,
            lots=lots,
            risk_amount=round(target_risk_amount, 2),
            risk_pct=round(estimated_loss / account_equity * 100.0, 4),
            estimated_sl_loss=estimated_loss,
            estimated_margin=round(est_margin, 2),
        )

    @staticmethod
    def _loss_for_one_lot(
        side: OrderSide,
        entry_price: float,
        sl_price: float,
        spec: SymbolSpecification,
        order_calc_profit_fn: Optional[Callable[[int, str, float, float, float], Optional[float]]],
    ) -> float:
        if order_calc_profit_fn is not None:
            action = 0 if side == OrderSide.BUY else 1
            pnl = order_calc_profit_fn(action, spec.symbol, 1.0, entry_price, sl_price)
            if pnl is not None and not math.isnan(pnl):
                return abs(float(pnl))

        tick_size = spec.tick_size if spec.tick_size > 0 else spec.point
        tick_val = spec.tick_value_loss if spec.tick_value_loss > 0 else spec.tick_value
        if tick_size > 0 and tick_val > 0:
            ticks = abs(entry_price - sl_price) / tick_size
            return ticks * tick_val

        return abs(entry_price - sl_price) * spec.contract_size

