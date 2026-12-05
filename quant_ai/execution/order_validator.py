"""Pre-order 10-point validation gate for MT5 execution (DEMO-only by default)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable, Optional

from pydantic import BaseModel, Field

from quant_ai.config import RiskSettings, TradingMode
from quant_ai.mt5.account import AccountService
from quant_ai.mt5.connector import MT5Connector
from quant_ai.mt5.executor import (
    MT5Executor,
    ORDER_TIME_GTC,
    ORDER_TYPE_BUY,
    ORDER_TYPE_SELL,
    TRADE_ACTION_DEAL,
    round_price_to_tick,
    round_volume_down,
)
from quant_ai.mt5.market_data import MarketDataService
from quant_ai.mt5.models import AccountSnapshot, AccountTradeMode, OrderSide, SymbolSpecification, TickSnapshot
from quant_ai.risk.exposure import OpenRiskPosition
from quant_ai.risk.risk_guard import AccountRiskState, RiskGuard, RiskValidationResult


class OrderPrecheckResult(BaseModel):
    valid: bool
    rejection_reasons: list[str] = Field(default_factory=list)
    account: Optional[AccountSnapshot] = None
    spec: Optional[SymbolSpecification] = None
    tick: Optional[TickSnapshot] = None
    normalized_volume: float = 0.0
    risk_validation: Optional[RiskValidationResult] = None


class OrderValidator:
    """
    Performs mandatory pre-flight checks before any order_send() call.
    Refuses live/real accounts unless explicitly unlocked (blocked by default).
    """

    def __init__(
        self,
        connector: MT5Connector,
        account_svc: AccountService,
        market_data: MarketDataService,
        executor: MT5Executor,
        risk_guard: RiskGuard,
        trading_mode: TradingMode = TradingMode.DEMO_AUTO,
        allow_live_execution: bool = False,
        magic_number: int = 20261205,
    ) -> None:
        self._connector = connector
        self._account_svc = account_svc
        self._market_data = market_data
        self._executor = executor
        self._risk_guard = risk_guard
        self._trading_mode = trading_mode
        self._allow_live = allow_live_execution
        self._magic = magic_number

    def validate_before_order(
        self,
        symbol: str,
        side: OrderSide,
        sl_price: float,
        tp_price: float,
        day_start_equity: float,
        peak_equity: float,
        open_positions: Iterable[OpenRiskPosition] = (),
        now_utc: Optional[datetime] = None,
    ) -> OrderPrecheckResult:
        reasons: list[str] = []
        ref_now = now_utc or datetime.now(timezone.utc)

        if self._trading_mode == TradingMode.LIVE_AUTO or self._allow_live:
            reasons.append("Live trading is strictly disabled in this DEMO-ONLY build.")
            return OrderPrecheckResult(valid=False, rejection_reasons=reasons)

        if self._trading_mode != TradingMode.DEMO_AUTO:
            reasons.append(f"Order execution blocked in {self._trading_mode.value} mode.")
            return OrderPrecheckResult(valid=False, rejection_reasons=reasons)

        # 1. Terminal connection & trading permission
        try:
            health = self._connector.ensure_connected()
        except Exception as exc:
            return OrderPrecheckResult(valid=False, rejection_reasons=[f"MT5 connection error: {exc}"])

        if not health.connected:
            reasons.append("MT5 terminal not connected to broker.")
        if not health.trade_allowed:
            reasons.append("MT5 terminal autotrading is disabled.")

        # 2. Verify DEMO account
        try:
            account = self._account_svc.get_account_snapshot()
        except Exception as exc:
            return OrderPrecheckResult(valid=False, rejection_reasons=[f"Account retrieval failed: {exc}"])

        if account.trade_mode != AccountTradeMode.DEMO or not account.is_demo:
            reasons.append(
                f"SAFETY BLOCK: Expected MT5 DEMO account, connected account is {account.trade_mode.value}."
            )
        if not account.trade_allowed:
            reasons.append("Broker account trade_allowed is False.")

        # 3. Symbol availability & fresh bid/ask tick
        try:
            spec = self._market_data.get_symbol_specification(symbol)
            tick = self._market_data.get_tick(symbol, now_utc=ref_now)
        except Exception as exc:
            return OrderPrecheckResult(
                valid=False,
                rejection_reasons=reasons + [f"Market data error for {symbol}: {exc}"],
                account=account,
            )

        if not spec.visible or spec.trade_mode == 0:
            reasons.append(f"Symbol {symbol} is disabled/not visible for trading.")

        entry_price = tick.ask if side == OrderSide.BUY else tick.bid

        # 4. RiskGuard validation (spread, tick staleness, drawdown, R:R, exposure, sizing)
        acct_state = AccountRiskState(
            account_equity=account.equity,
            account_balance=account.balance,
            free_margin=account.free_margin,
            leverage=account.leverage or 100,
            day_start_equity=day_start_equity,
            peak_equity=peak_equity,
            terminal_connected=health.connected,
            trade_allowed=(health.trade_allowed and account.trade_allowed),
            tick_age_seconds=tick.age_seconds,
            spread_pips=tick.spread_pips,
        )

        risk_res = self._risk_guard.validate_trade(
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            sl_price=sl_price,
            tp_price=tp_price,
            spec=spec,
            account_state=acct_state,
            open_positions=open_positions,
            order_calc_profit_fn=self._connector.backend.order_calc_profit,
        )
        if not risk_res.approved:
            reasons.extend(risk_res.rejection_reasons)

        norm_vol = (
            round_volume_down(risk_res.position_size.lots, spec)
            if risk_res.position_size and risk_res.position_size.valid
            else 0.0
        )
        if norm_vol <= 0.0:
            reasons.append("Computed lot size is zero after broker normalization.")

        # 5. MT5 order_check() pre-flight verification
        if not reasons:
            try:
                sl_norm, tp_norm = self._executor.validate_stops(side, entry_price, sl_price, tp_price, spec)
                req = {
                    "action": TRADE_ACTION_DEAL,
                    "symbol": symbol,
                    "volume": norm_vol,
                    "type": ORDER_TYPE_BUY if side == OrderSide.BUY else ORDER_TYPE_SELL,
                    "price": round_price_to_tick(entry_price, spec),
                    "sl": sl_norm,
                    "tp": tp_norm,
                    "deviation": 20,
                    "magic": self._magic,
                    "comment": "precheck",
                    "type_time": ORDER_TIME_GTC,
                    "type_filling": self._executor.select_filling_mode(spec),
                }
                check_out = self._executor.check_order(req)
                if not check_out.valid:
                    reasons.append(f"MT5 order_check rejected ({check_out.retcode}): {check_out.comment}")
            except Exception as exc:
                reasons.append(f"Stops/order_check failed: {exc}")

        return OrderPrecheckResult(
            valid=(len(reasons) == 0),
            rejection_reasons=list(dict.fromkeys(reasons)),
            account=account,
            spec=spec,
            tick=tick,
            normalized_volume=norm_vol,
            risk_validation=risk_res,
        )

