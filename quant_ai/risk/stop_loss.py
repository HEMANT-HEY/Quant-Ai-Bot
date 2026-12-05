"""Dynamic Stop Loss calculation engine with broker precision & stops_level validation."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel

from quant_ai.mt5.executor import round_price_to_tick
from quant_ai.mt5.models import OrderSide, SymbolSpecification


class SLMethod(str, Enum):
    SWING = "SWING"
    ATR = "ATR"
    STRUCTURE = "STRUCTURE"
    HYBRID_STRUCTURE_ATR = "HYBRID_STRUCTURE_ATR"


class StopLossResult(BaseModel):
    price: float
    method: SLMethod
    distance_price: float
    rationale: str


class StopLossEngine:
    """Computes dynamic stop-loss prices compliant with symbol tick size and stops_level."""

    def calculate(
        self,
        side: OrderSide,
        entry_price: float,
        atr: float,
        spec: SymbolSpecification,
        method: SLMethod = SLMethod.HYBRID_STRUCTURE_ATR,
        swing_level: Optional[float] = None,
        structure_level: Optional[float] = None,
        atr_multiplier: float = 1.5,
        atr_buffer_multiplier: float = 0.5,
        max_sl_atr_mult: float = 4.0,
    ) -> StopLossResult:
        eff_atr = atr if atr > 1e-12 else max(spec.point * 100.0, entry_price * 0.001)
        min_broker_dist = max(spec.stops_level * spec.point, spec.point * 10.0, 0.5 * eff_atr)

        if method == SLMethod.SWING and swing_level is not None:
            raw_sl = (
                swing_level - 0.15 * eff_atr
                if side == OrderSide.BUY
                else swing_level + 0.15 * eff_atr
            )
            rationale = f"Swing-based SL around {swing_level:.5f} +/- 0.15 ATR"
        elif method == SLMethod.STRUCTURE and structure_level is not None:
            raw_sl = (
                structure_level - 0.15 * eff_atr
                if side == OrderSide.BUY
                else structure_level + 0.15 * eff_atr
            )
            rationale = f"Structure-based SL around {structure_level:.5f}"
        elif method == SLMethod.HYBRID_STRUCTURE_ATR and (structure_level is not None or swing_level is not None):
            anchor = structure_level if structure_level is not None else swing_level
            assert anchor is not None
            atr_sl = (
                entry_price - atr_multiplier * eff_atr
                if side == OrderSide.BUY
                else entry_price + atr_multiplier * eff_atr
            )
            struct_buf = (
                anchor - atr_buffer_multiplier * eff_atr
                if side == OrderSide.BUY
                else anchor + atr_buffer_multiplier * eff_atr
            )
            # Pick valid side respecting max_sl_atr_mult cap
            if side == OrderSide.BUY:
                candidate = min(atr_sl, struct_buf) if struct_buf < entry_price else atr_sl
                raw_sl = max(candidate, entry_price - max_sl_atr_mult * eff_atr)
            else:
                candidate = max(atr_sl, struct_buf) if struct_buf > entry_price else atr_sl
                raw_sl = min(candidate, entry_price + max_sl_atr_mult * eff_atr)
            rationale = (
                f"Hybrid structure ({anchor:.5f}) + {atr_buffer_multiplier:.2f} ATR buffer"
            )
        else:
            raw_sl = (
                entry_price - atr_multiplier * eff_atr
                if side == OrderSide.BUY
                else entry_price + atr_multiplier * eff_atr
            )
            rationale = f"ATR-based SL ({atr_multiplier:.2f} x ATR={eff_atr:.5f})"

        # Enforce minimum broker stops_level distance and directional sanity
        if side == OrderSide.BUY:
            if raw_sl >= entry_price - min_broker_dist:
                raw_sl = entry_price - min_broker_dist
        else:
            if raw_sl <= entry_price + min_broker_dist:
                raw_sl = entry_price + min_broker_dist

        final_sl = round_price_to_tick(raw_sl, spec)
        dist = abs(entry_price - final_sl)
        return StopLossResult(
            price=final_sl,
            method=method,
            distance_price=round(dist, spec.digits + 1),
            rationale=rationale,
        )

