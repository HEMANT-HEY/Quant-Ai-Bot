"""Dynamic Take Profit & Active Trade Lifecycle Management (Partial, BE, Trailing, Invalidation)."""

from __future__ import annotations

from datetime import datetime, timedelta
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from quant_ai.mt5.executor import round_price_to_tick
from quant_ai.mt5.models import OrderSide, SymbolSpecification


class TPMethod(str, Enum):
    FIXED_RR = "FIXED_RR"
    SWING = "SWING"
    LIQUIDITY = "LIQUIDITY"
    FIBONACCI = "FIBONACCI"
    ATR = "ATR"
    STRUCTURE = "STRUCTURE"


class TakeProfitResult(BaseModel):
    tp_price: float
    tp1_partial_price: Optional[float] = None
    method: TPMethod
    risk_reward: float
    rationale: str


class TradeManagementConfig(BaseModel):
    enable_partial_exit: bool = True
    partial_exit_at_r: float = Field(default=1.0, gt=0.2, le=5.0)
    partial_close_fraction: float = Field(default=0.5, gt=0.1, le=0.9)

    enable_breakeven: bool = True
    breakeven_trigger_r: float = Field(default=1.0, gt=0.2, le=5.0)
    breakeven_buffer_atr: float = Field(default=0.05, ge=0.0, le=0.5)

    enable_trailing_stop: bool = True
    trailing_start_r: float = Field(default=1.2, gt=0.3, le=10.0)
    trailing_atr_mult: float = Field(default=1.2, gt=0.3, le=5.0)

    max_holding_minutes: int = Field(default=24 * 60, ge=15, le=30 * 24 * 60)


class ManagementAction(BaseModel):
    close_full: bool = False
    close_reason: Optional[str] = None
    partial_close_fraction: float = 0.0
    new_sl: Optional[float] = None
    moved_to_breakeven: bool = False
    trailing_updated: bool = False


class TakeProfitEngine:
    """Computes dynamic take-profit targets compliant with minimum R:R and broker rules."""

    def calculate(
        self,
        side: OrderSide,
        entry_price: float,
        sl_price: float,
        atr: float,
        spec: SymbolSpecification,
        min_risk_reward: float = 1.5,
        target_rr: float = 2.0,
        method: TPMethod = TPMethod.FIXED_RR,
        swing_target: Optional[float] = None,
        liquidity_target: Optional[float] = None,
        fibonacci_target: Optional[float] = None,
        structure_target: Optional[float] = None,
        atr_multiplier: float = 3.0,
    ) -> TakeProfitResult:
        risk_dist = abs(entry_price - sl_price)
        if risk_dist <= 1e-12:
            raise ValueError("SL distance must be positive before calculating TP.")

        min_reward_dist = max(risk_dist * min_risk_reward, spec.stops_level * spec.point)
        eff_atr = atr if atr > 1e-12 else risk_dist

        candidate: Optional[float] = None
        rationale = ""

        if method == TPMethod.LIQUIDITY and liquidity_target is not None:
            candidate = liquidity_target
            rationale = f"Liquidity pool target @ {liquidity_target:.5f}"
        elif method == TPMethod.SWING and swing_target is not None:
            candidate = swing_target
            rationale = f"Swing high/low target @ {swing_target:.5f}"
        elif method == TPMethod.FIBONACCI and fibonacci_target is not None:
            candidate = fibonacci_target
            rationale = f"Fibonacci extension target @ {fibonacci_target:.5f}"
        elif method == TPMethod.STRUCTURE and structure_target is not None:
            candidate = structure_target
            rationale = f"Structure target @ {structure_target:.5f}"
        elif method == TPMethod.ATR:
            candidate = (
                entry_price + atr_multiplier * eff_atr
                if side == OrderSide.BUY
                else entry_price - atr_multiplier * eff_atr
            )
            rationale = f"ATR target ({atr_multiplier:.2f} x ATR)"

        # Validate direction & minimum R:R fallback
        valid_candidate = False
        if candidate is not None:
            if side == OrderSide.BUY and candidate >= entry_price + min_reward_dist:
                valid_candidate = True
            elif side == OrderSide.SELL and candidate <= entry_price - min_reward_dist:
                valid_candidate = True

        if not valid_candidate:
            eff_rr = max(min_risk_reward, target_rr)
            candidate = (
                entry_price + eff_rr * risk_dist
                if side == OrderSide.BUY
                else entry_price - eff_rr * risk_dist
            )
            method = TPMethod.FIXED_RR
            rationale = f"Fixed R:R {eff_rr:.2f} target"

        final_tp = round_price_to_tick(candidate, spec)
        tp1 = round_price_to_tick(
            entry_price + risk_dist if side == OrderSide.BUY else entry_price - risk_dist,
            spec,
        )
        rr = round(abs(final_tp - entry_price) / risk_dist, 3)

        return TakeProfitResult(
            tp_price=final_tp,
            tp1_partial_price=tp1,
            method=method,
            risk_reward=rr,
            rationale=rationale,
        )


class TradeLifecycleManager:
    """
    Evaluates open trade management rules: partial exits, breakeven, trailing stops,
    max holding time, and strategy invalidation.

    INVARIANT: Never moves SL farther away to increase permitted loss.
    """

    def __init__(self, config: Optional[TradeManagementConfig] = None) -> None:
        self.config = config or TradeManagementConfig()

    def evaluate(
        self,
        side: OrderSide,
        entry_price: float,
        initial_sl: float,
        current_sl: float,
        current_price: float,
        atr: float,
        opened_at: datetime,
        now_utc: datetime,
        spec: SymbolSpecification,
        partial_already_taken: bool = False,
        strategy_invalidated: bool = False,
        invalidation_reason: Optional[str] = None,
    ) -> ManagementAction:
        if strategy_invalidated:
            return ManagementAction(
                close_full=True,
                close_reason=invalidation_reason or "Strategy thesis invalidated",
            )

        if (now_utc - opened_at) >= timedelta(minutes=self.config.max_holding_minutes):
            return ManagementAction(
                close_full=True,
                close_reason=f"Max holding time ({self.config.max_holding_minutes}m) reached",
            )

        initial_risk = abs(entry_price - initial_sl)
        if initial_risk <= 1e-12:
            return ManagementAction()

        profit_dist = (
            current_price - entry_price if side == OrderSide.BUY else entry_price - current_price
        )
        current_r = profit_dist / initial_risk

        action = ManagementAction()

        # Partial profit taking
        if (
            self.config.enable_partial_exit
            and not partial_already_taken
            and current_r >= self.config.partial_exit_at_r
        ):
            action.partial_close_fraction = self.config.partial_close_fraction

        proposed_sl = current_sl
        eff_atr = atr if atr > 1e-12 else initial_risk * 0.5

        # Breakeven
        if self.config.enable_breakeven and current_r >= self.config.breakeven_trigger_r:
            be_buf = self.config.breakeven_buffer_atr * eff_atr
            be_price = entry_price + be_buf if side == OrderSide.BUY else entry_price - be_buf
            if self._is_tighter_sl(side, current_sl, be_price, current_price, spec):
                proposed_sl = be_price
                action.moved_to_breakeven = True

        # Trailing stop
        if self.config.enable_trailing_stop and current_r >= self.config.trailing_start_r:
            trail_dist = self.config.trailing_atr_mult * eff_atr
            trail_price = current_price - trail_dist if side == OrderSide.BUY else current_price + trail_dist
            if self._is_tighter_sl(side, proposed_sl, trail_price, current_price, spec):
                proposed_sl = trail_price
                action.trailing_updated = True

        rounded_sl = round_price_to_tick(proposed_sl, spec)
        if self._is_tighter_sl(side, current_sl, rounded_sl, current_price, spec):
            action.new_sl = rounded_sl

        return action

    @staticmethod
    def _is_tighter_sl(
        side: OrderSide,
        old_sl: float,
        new_sl: float,
        current_price: float,
        spec: SymbolSpecification,
    ) -> bool:
        """Guarantee SL only ever moves in the profit-locking direction & respects stops_level."""
        min_dist = spec.stops_level * spec.point
        if side == OrderSide.BUY:
            return new_sl > old_sl + spec.point and (current_price - new_sl) >= min_dist
        return (old_sl <= 0.0 or new_sl < old_sl - spec.point) and (new_sl - current_price) >= min_dist

