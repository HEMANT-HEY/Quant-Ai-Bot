"""RiskGuard: Portfolio-level loss limits, emergency stop, and pre-trade gatekeeper."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable, Optional

from pydantic import BaseModel, Field

from quant_ai.config import RiskSettings
from quant_ai.mt5.models import OrderSide, SymbolSpecification
from quant_ai.risk.exposure import ExposureManager, OpenRiskPosition
from quant_ai.risk.position_sizing import PositionSizeResult, PositionSizer


class AccountRiskState(BaseModel):
    account_equity: float
    account_balance: float
    free_margin: float
    leverage: int = 100
    day_start_equity: float
    peak_equity: float
    terminal_connected: bool = True
    trade_allowed: bool = True
    tick_age_seconds: float = 0.0
    spread_pips: float = 0.0


class RiskValidationResult(BaseModel):
    approved: bool
    rejection_reasons: list[str] = Field(default_factory=list)
    position_size: Optional[PositionSizeResult] = None
    daily_loss_pct: float = 0.0
    total_drawdown_pct: float = 0.0
    emergency_stop_active: bool = False


class RiskGuard:
    """
    Central risk-management authority. Has absolute priority over AI/strategy signals.
    """

    def __init__(
        self,
        settings: Optional[RiskSettings] = None,
        max_correlated_currency_risk_pct: Optional[float] = None,
    ) -> None:
        self.settings = settings or RiskSettings()
        corr_cap = (
            max_correlated_currency_risk_pct
            if max_correlated_currency_risk_pct is not None
            else self.settings.max_aggregate_risk_pct
        )
        self._sizer = PositionSizer()
        self._exposure = ExposureManager(max_correlated_currency_risk_pct=corr_cap)
        self._emergency_stop = False
        self._emergency_reason: Optional[str] = None
        self._emergency_triggered_at: Optional[datetime] = None

    @property
    def emergency_stop_active(self) -> bool:
        return self._emergency_stop

    @property
    def emergency_reason(self) -> Optional[str]:
        return self._emergency_reason

    def trigger_emergency_stop(self, reason: str) -> None:
        self._emergency_stop = True
        self._emergency_reason = reason
        self._emergency_triggered_at = datetime.now(timezone.utc)

    def reset_emergency_stop(self) -> None:
        self._emergency_stop = False
        self._emergency_reason = None
        self._emergency_triggered_at = None

    def compute_drawdown_metrics(self, state: AccountRiskState) -> tuple[float, float]:
        """Compute current daily loss % and total drawdown % from equity policy."""
        daily_loss_pct = 0.0
        if state.day_start_equity > 0:
            daily_loss_pct = max(
                0.0,
                (state.day_start_equity - state.account_equity) / state.day_start_equity * 100.0,
            )

        peak = max(state.peak_equity, state.account_equity)
        total_dd_pct = 0.0
        if peak > 0:
            total_dd_pct = max(0.0, (peak - state.account_equity) / peak * 100.0)

        return round(daily_loss_pct, 4), round(total_dd_pct, 4)

    def validate_trade(
        self,
        symbol: str,
        side: OrderSide,
        entry_price: float,
        sl_price: float,
        tp_price: float,
        spec: SymbolSpecification,
        account_state: AccountRiskState,
        open_positions: Iterable[OpenRiskPosition] = (),
        risk_pct_override: Optional[float] = None,
        order_calc_profit_fn=None,
    ) -> RiskValidationResult:
        reasons: list[str] = []
        daily_loss_pct, total_dd_pct = self.compute_drawdown_metrics(account_state)

        if self._emergency_stop:
            reasons.append(f"Emergency stop active: {self._emergency_reason}")

        if not account_state.terminal_connected:
            reasons.append("MT5 terminal disconnected.")
        if not account_state.trade_allowed:
            reasons.append("Trading permission disabled on terminal/account.")
        if account_state.tick_age_seconds > self.settings.max_tick_age_seconds:
            reasons.append(
                f"Stale market data ({account_state.tick_age_seconds:.1f}s > {self.settings.max_tick_age_seconds}s)."
            )
        if account_state.spread_pips > self.settings.max_spread_pips:
            reasons.append(
                f"Spread {account_state.spread_pips:.2f} pips exceeds max {self.settings.max_spread_pips:.2f}."
            )

        if daily_loss_pct >= self.settings.max_daily_loss_pct:
            reasons.append(
                f"Daily loss limit reached ({daily_loss_pct:.2f}% >= {self.settings.max_daily_loss_pct:.2f}%)."
            )
        if total_dd_pct >= self.settings.max_total_drawdown_pct:
            self.trigger_emergency_stop(
                f"Max total drawdown breached ({total_dd_pct:.2f}% >= {self.settings.max_total_drawdown_pct:.2f}%)."
            )
            reasons.append(self._emergency_reason or "Max total drawdown breached.")

        # Validate SL, TP, and Risk/Reward
        sl_dist = abs(entry_price - sl_price)
        tp_dist = abs(tp_price - entry_price)
        if sl_price <= 0.0 or sl_dist <= 1e-12:
            reasons.append("Invalid stop-loss price (must be > 0 and distinct from entry).")
        else:
            if side == OrderSide.BUY and sl_price >= entry_price:
                reasons.append("BUY stop-loss must be below entry price.")
            if side == OrderSide.SELL and sl_price <= entry_price:
                reasons.append("SELL stop-loss must be above entry price.")

        if tp_price <= 0.0 or tp_dist <= 1e-12:
            reasons.append("Invalid take-profit price.")
        else:
            if side == OrderSide.BUY and tp_price <= entry_price:
                reasons.append("BUY take-profit must be above entry price.")
            if side == OrderSide.SELL and tp_price >= entry_price:
                reasons.append("SELL take-profit must be below entry price.")

        if sl_dist > 1e-12 and tp_dist > 1e-12:
            rr = tp_dist / sl_dist
            if rr + 1e-9 < self.settings.min_risk_reward:
                reasons.append(
                    f"Risk/Reward {rr:.2f} below minimum {self.settings.min_risk_reward:.2f}."
                )

        # Broker minimum stops_level check
        min_stop_dist = spec.stops_level * spec.point
        if sl_dist > 0 and sl_dist + 1e-12 < min_stop_dist:
            reasons.append(
                f"SL distance {sl_dist:.6f} violates broker stops_level ({min_stop_dist:.6f})."
            )

        risk_pct = risk_pct_override if risk_pct_override is not None else self.settings.risk_per_trade_pct
        size_res = self._sizer.calculate(
            account_equity=account_state.account_equity,
            free_margin=account_state.free_margin,
            leverage=account_state.leverage,
            risk_pct=risk_pct,
            entry_price=entry_price,
            sl_price=sl_price,
            side=side,
            spec=spec,
            order_calc_profit_fn=order_calc_profit_fn,
        )
        if not size_res.valid:
            reasons.append(size_res.rejection_reason or "Position sizing failed.")

        exp_ok, exp_reason = self._exposure.check_new_trade(
            symbol=symbol,
            side=side,
            new_risk_pct=size_res.risk_pct if size_res.valid else risk_pct,
            open_positions=open_positions,
            max_simultaneous_trades=self.settings.max_simultaneous_trades,
            max_aggregate_risk_pct=self.settings.max_aggregate_risk_pct,
        )
        if not exp_ok and exp_reason:
            reasons.append(exp_reason)

        return RiskValidationResult(
            approved=(len(reasons) == 0),
            rejection_reasons=reasons,
            position_size=size_res,
            daily_loss_pct=daily_loss_pct,
            total_drawdown_pct=total_dd_pct,
            emergency_stop_active=self._emergency_stop,
        )

