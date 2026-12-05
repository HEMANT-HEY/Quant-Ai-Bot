"""MT5 terminal connection, health monitoring, and safe reconnection."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Protocol

from quant_ai.config import MT5Settings
from quant_ai.mt5.models import MT5HealthStatus


logger = logging.getLogger("quant_ai.mt5.connector")


class MT5Backend(Protocol):
    """Protocol matching the MetaTrader5 Python module for testability."""

    def initialize(self, *args: Any, **kwargs: Any) -> bool: ...
    def login(self, *args: Any, **kwargs: Any) -> bool: ...
    def shutdown(self) -> None: ...
    def last_error(self) -> tuple[int, str]: ...
    def terminal_info(self) -> Any: ...
    def account_info(self) -> Any: ...
    def symbol_select(self, symbol: str, enable: bool = True) -> bool: ...
    def symbol_info(self, symbol: str) -> Any: ...
    def symbol_info_tick(self, symbol: str) -> Any: ...
    def copy_rates_from_pos(self, symbol: str, timeframe: int, start_pos: int, count: int) -> Any: ...
    def copy_rates_range(self, symbol: str, timeframe: int, date_from: datetime, date_to: datetime) -> Any: ...
    def copy_ticks_from(self, symbol: str, date_from: datetime, count: int, flags: int) -> Any: ...
    def positions_get(self, **kwargs: Any) -> Any: ...
    def orders_get(self, **kwargs: Any) -> Any: ...
    def order_check(self, request: dict[str, Any]) -> Any: ...
    def order_send(self, request: dict[str, Any]) -> Any: ...
    def order_calc_profit(self, action: int, symbol: str, volume: float, price_open: float, price_close: float) -> Optional[float]: ...


def load_default_mt5_backend() -> MT5Backend:
    """Import MetaTrader5 lazily so non-MT5 unit tests can run cleanly."""
    try:
        import MetaTrader5 as mt5  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "MetaTrader5 Python package is not installed. "
            "Install requirements.txt in a Python 3.11+ Windows environment."
        ) from exc
    return mt5


class MT5ConnectionError(RuntimeError):
    """Raised when MT5 initialization, authentication, or reconnection fails."""


class MT5Connector:
    """
    Manages connection lifecycle to a running MetaTrader 5 desktop terminal.

    Supports credentialed login without ever logging passwords, disconnection
    detection, and bounded exponential-backoff reconnection.
    """

    def __init__(
        self,
        settings: MT5Settings,
        backend: Optional[MT5Backend] = None,
    ) -> None:
        self._settings = settings
        self._backend = backend
        self._uses_injected_backend = backend is not None
        self._initialized = False

    @staticmethod
    def _detect_windows_terminal_path() -> Optional[str]:
        candidates = (
            r"C:\Program Files\XM Global MT5\terminal64.exe",
            r"C:\Program Files\MetaTrader 5\terminal64.exe",
            r"C:\Program Files (x86)\MetaTrader 5\terminal64.exe",
        )
        for candidate in candidates:
            if Path(candidate).is_file():
                return candidate
        return None

    @property
    def backend(self) -> MT5Backend:
        if self._backend is None:
            self._backend = load_default_mt5_backend()
        return self._backend

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def connect(self) -> MT5HealthStatus:
        """
        Initialize connection to the MT5 terminal and authenticate if credentials
        are configured. Never logs sensitive credentials.
        """
        mt5 = self.backend
        init_kwargs: dict[str, Any] = {
            "timeout": self._settings.timeout_ms,
            "portable": self._settings.portable,
        }
        resolved_path = self._settings.terminal_path or (
            None if self._uses_injected_backend else self._detect_windows_terminal_path()
        )
        if resolved_path:
            init_kwargs["path"] = resolved_path

        # Pass login credentials directly during initialize when all 3 are provided
        if self._settings.has_credentials():
            init_kwargs["login"] = self._settings.login
            init_kwargs["password"] = self._settings.password.get_secret_value()  # type: ignore[union-attr]
            init_kwargs["server"] = self._settings.server

        # If path wasn't provided, MetaTrader5.initialize() accepts empty args or kwargs without path
        ok = mt5.initialize(**init_kwargs)
        if not ok:
            err_code, err_msg = self._safe_last_error(mt5)
            self._initialized = False
            logger.error(
                "MT5 initialize() failed (code=%s, msg=%s)",
                err_code,
                err_msg,
            )
            raise MT5ConnectionError(
                f"Failed to initialize MT5 terminal (code={err_code}): {err_msg}"
            )

        self._initialized = True

        # Verify explicit login if credentials were provided and terminal was already open on another account
        if self._settings.has_credentials():
            acct = mt5.account_info()
            if acct is None or getattr(acct, "login", None) != self._settings.login:
                logged_in = mt5.login(
                    login=self._settings.login,
                    password=self._settings.password.get_secret_value(),  # type: ignore[union-attr]
                    server=self._settings.server,
                    timeout=self._settings.timeout_ms,
                )
                if not logged_in:
                    err_code, err_msg = self._safe_last_error(mt5)
                    self.disconnect()
                    raise MT5ConnectionError(
                        f"MT5 login failed for account {self._settings.login} on "
                        f"{self._settings.server} (code={err_code}): {err_msg}"
                    )

        health = self.check_health()
        if not health.terminal_connected:
            logger.warning(
                "MT5 terminal initialized, but broker connection is currently offline."
            )
        else:
            logger.info(
                "Connected to MT5 terminal (build=%s, company=%s)",
                health.terminal_build,
                health.terminal_company,
            )
        return health

    def disconnect(self) -> None:
        """Safely shut down the MT5 terminal IPC session."""
        if self._backend is not None or self._initialized:
            try:
                self.backend.shutdown()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                logger.warning("Error during MT5 shutdown: %s", exc)
            finally:
                self._initialized = False
                logger.info("MT5 connection shut down.")

    def check_health(self) -> MT5HealthStatus:
        """Inspect terminal connectivity, trade permission, and last error."""
        now = datetime.now(timezone.utc)
        if not self._initialized:
            return MT5HealthStatus(
                connected=False,
                terminal_connected=False,
                trade_allowed=False,
                last_checked_utc=now,
                last_error_message="MT5 connector is not initialized.",
            )

        mt5 = self.backend
        term = mt5.terminal_info()
        if term is None:
            err_code, err_msg = self._safe_last_error(mt5)
            return MT5HealthStatus(
                connected=False,
                terminal_connected=False,
                trade_allowed=False,
                last_checked_utc=now,
                last_error_code=err_code,
                last_error_message=err_msg,
            )

        term_connected = bool(getattr(term, "connected", False))
        trade_allowed = bool(getattr(term, "trade_allowed", False))
        err_code, err_msg = self._safe_last_error(mt5)

        return MT5HealthStatus(
            connected=term_connected,
            terminal_connected=term_connected,
            trade_allowed=trade_allowed,
            terminal_build=getattr(term, "build", None),
            terminal_company=getattr(term, "company", None),
            terminal_path=getattr(term, "path", None),
            last_checked_utc=now,
            last_error_code=err_code,
            last_error_message=err_msg,
        )

    def ensure_connected(self) -> MT5HealthStatus:
        """Verify live connection; attempt safe reconnection if disconnected."""
        health = self.check_health()
        if health.connected:
            return health
        logger.warning("MT5 disconnection detected; attempting safe reconnection.")
        return self.reconnect()

    def reconnect(
        self,
        max_attempts: int = 3,
        base_delay_seconds: float = 1.0,
    ) -> MT5HealthStatus:
        """
        Safely tear down stale IPC state and reconnect with exponential backoff.
        """
        last_exc: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            self.disconnect()
            try:
                health = self.connect()
                if health.terminal_connected:
                    logger.info("MT5 reconnected successfully on attempt %d.", attempt)
                    return health
                last_exc = MT5ConnectionError(
                    "MT5 terminal initialized on reconnect but broker link is offline."
                )
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "MT5 reconnect attempt %d/%d failed: %s",
                    attempt,
                    max_attempts,
                    exc,
                )

            if attempt < max_attempts:
                sleep_seconds = base_delay_seconds * (2 ** (attempt - 1))
                time.sleep(sleep_seconds)

        raise MT5ConnectionError(
            f"Unable to reconnect to MT5 after {max_attempts} attempts: {last_exc}"
        )

    @staticmethod
    def _safe_last_error(mt5: MT5Backend) -> tuple[Optional[int], Optional[str]]:
        try:
            err = mt5.last_error()
            if isinstance(err, tuple) and len(err) >= 2:
                return int(err[0]), str(err[1])
        except Exception:
            pass
        return None, None

