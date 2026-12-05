"""MT5 account verification and balance/margin retrieval."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from quant_ai.config import TradingMode
from quant_ai.mt5.connector import MT5ConnectionError, MT5Connector
from quant_ai.mt5.models import AccountSnapshot, AccountTradeMode


# Standard MetaTrader5 ACCOUNT_TRADE_MODE constants
_ACCOUNT_TRADE_MODE_DEMO = 0
_ACCOUNT_TRADE_MODE_CONTEST = 1
_ACCOUNT_TRADE_MODE_REAL = 2


class AccountService:
    """Retrieves and validates MT5 account state, margin, and demo/live status."""

    def __init__(self, connector: MT5Connector) -> None:
        self._connector = connector

    def get_account_snapshot(self) -> AccountSnapshot:
        """Retrieve verified account balance, equity, margin, and mode."""
        self._connector.ensure_connected()
        info = self._connector.backend.account_info()
        if info is None:
            err = self._connector.backend.last_error()
            raise MT5ConnectionError(f"Failed to retrieve MT5 account_info: {err}")

        raw_mode = getattr(info, "trade_mode", None)
        if raw_mode == _ACCOUNT_TRADE_MODE_DEMO:
            trade_mode = AccountTradeMode.DEMO
        elif raw_mode == _ACCOUNT_TRADE_MODE_CONTEST:
            trade_mode = AccountTradeMode.CONTEST
        elif raw_mode == _ACCOUNT_TRADE_MODE_REAL:
            trade_mode = AccountTradeMode.REAL
        else:
            trade_mode = AccountTradeMode.UNKNOWN

        margin_level: Optional[float] = getattr(info, "margin_level", None)
        if margin_level is not None and float(margin_level) == 0.0 and float(getattr(info, "margin", 0.0)) == 0.0:
            margin_level = None

        return AccountSnapshot(
            login=int(getattr(info, "login")),
            name=str(getattr(info, "name", "") or ""),
            server=str(getattr(info, "server", "") or ""),
            currency=str(getattr(info, "currency", "USD") or "USD"),
            leverage=int(getattr(info, "leverage", 0) or 0),
            balance=float(getattr(info, "balance")),
            equity=float(getattr(info, "equity")),
            margin=float(getattr(info, "margin", 0.0) or 0.0),
            free_margin=float(getattr(info, "margin_free")),
            margin_level=float(margin_level) if margin_level is not None else None,
            profit=float(getattr(info, "profit", 0.0) or 0.0),
            trade_allowed=bool(getattr(info, "trade_allowed", False)),
            trade_expert=bool(getattr(info, "trade_expert", False)),
            trade_mode=trade_mode,
            is_demo=(trade_mode == AccountTradeMode.DEMO),
            retrieved_at_utc=datetime.now(timezone.utc),
        )

    def verify_trading_mode_alignment(
        self,
        configured_mode: TradingMode,
        live_trading_enabled: bool = False,
    ) -> AccountSnapshot:
        """
        Ensure a REAL broker account cannot be traded unless LIVE_AUTO mode
        is explicitly enabled and confirmed.
        """
        snapshot = self.get_account_snapshot()

        if snapshot.trade_mode == AccountTradeMode.REAL:
            if configured_mode != TradingMode.LIVE_AUTO or not live_trading_enabled:
                raise PermissionError(
                    "Connected MT5 account is a LIVE/REAL account, but QUANT AI is "
                    f"in {configured_mode.value} mode with live_trading_enabled={live_trading_enabled}. "
                    "Refusing to execute on a real account without explicit live authorization."
                )

        if configured_mode == TradingMode.DEMO_AUTO and snapshot.trade_mode != AccountTradeMode.DEMO:
            raise PermissionError(
                f"DEMO_AUTO mode requires an MT5 DEMO account, got {snapshot.trade_mode.value}."
            )

        return snapshot

