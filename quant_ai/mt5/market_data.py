"""MT5 symbol specification, historical OHLC candles, and real-time tick retrieval."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from quant_ai.config import Timeframe
from quant_ai.mt5.connector import MT5Connector
from quant_ai.mt5.models import FillingMode, SymbolSpecification, TickSnapshot


# MT5 timeframe integer constants (matches MetaTrader5.TIMEFRAME_*)
TIMEFRAME_TO_MT5: dict[Timeframe, int] = {
    Timeframe.M1: 1,
    Timeframe.M5: 5,
    Timeframe.M15: 15,
    Timeframe.M30: 30,
    Timeframe.H1: 16385,
    Timeframe.H4: 16388,
    Timeframe.D1: 16408,
    Timeframe.W1: 32769,
}

# Symbol filling_mode bitmask constants in MetaTrader 5
_SYMBOL_FILLING_FOK = 1
_SYMBOL_FILLING_IOC = 2

# COPY_TICKS_ALL flag in MetaTrader5
_COPY_TICKS_ALL = -1


def parse_allowed_filling_modes(filling_mode_mask: int) -> list[FillingMode]:
    """Decode MT5 symbol_info.filling_mode bitmask into supported order filling modes."""
    modes: list[FillingMode] = []
    if filling_mode_mask & _SYMBOL_FILLING_FOK:
        modes.append(FillingMode.FOK)
    if filling_mode_mask & _SYMBOL_FILLING_IOC:
        modes.append(FillingMode.IOC)
    # Market execution / Exchange execution brokers often support RETURN when mask is 0 or 4
    if not modes or (filling_mode_mask & 4):
        modes.append(FillingMode.RETURN)
    return modes


def pip_size_for_digits(digits: int) -> float:
    """Standard Forex pip size from broker price digits (5/3-digit vs 4/2-digit)."""
    if digits in (3, 5):
        return 10.0 ** (-(digits - 1))
    return 10.0 ** (-digits)


class MarketDataError(RuntimeError):
    """Raised when symbol specifications, ticks, or historical rates cannot be fetched."""


class MarketDataService:
    """Provides broker symbol metadata, OHLC candles, and tick quotes from MT5."""

    def __init__(self, connector: MT5Connector) -> None:
        self._connector = connector

    def ensure_symbol_selected(self, symbol: str) -> None:
        self._connector.ensure_connected()
        mt5 = self._connector.backend
        info = mt5.symbol_info(symbol)
        if info is None or not getattr(info, "visible", False):
            selected = mt5.symbol_select(symbol, True)
            if not selected:
                raise MarketDataError(f"Symbol '{symbol}' is unavailable or cannot be selected in MT5.")

    def get_symbol_specification(self, symbol: str) -> SymbolSpecification:
        """Fetch full broker contract and execution constraints for a symbol."""
        self.ensure_symbol_selected(symbol)
        info = self._connector.backend.symbol_info(symbol)
        if info is None:
            raise MarketDataError(f"Unable to load symbol_info for '{symbol}'.")

        mask = int(getattr(info, "filling_mode", 0) or 0)
        return SymbolSpecification(
            symbol=str(getattr(info, "name", symbol)),
            description=str(getattr(info, "description", "") or ""),
            digits=int(getattr(info, "digits")),
            point=float(getattr(info, "point")),
            volume_min=float(getattr(info, "volume_min")),
            volume_max=float(getattr(info, "volume_max")),
            volume_step=float(getattr(info, "volume_step")),
            contract_size=float(getattr(info, "trade_contract_size")),
            tick_size=float(getattr(info, "trade_tick_size")),
            tick_value=float(getattr(info, "trade_tick_value")),
            tick_value_profit=float(
                getattr(info, "trade_tick_value_profit", getattr(info, "trade_tick_value"))
            ),
            tick_value_loss=float(
                getattr(info, "trade_tick_value_loss", getattr(info, "trade_tick_value"))
            ),
            stops_level=int(getattr(info, "trade_stops_level", 0) or 0),
            freeze_level=int(getattr(info, "trade_freeze_level", 0) or 0),
            spread_points=int(getattr(info, "spread", 0) or 0),
            spread_float=bool(getattr(info, "spread_float", True)),
            trade_mode=int(getattr(info, "trade_mode", 0) or 0),
            allowed_filling_modes=parse_allowed_filling_modes(mask),
            visible=bool(getattr(info, "visible", True)),
            currency_base=str(getattr(info, "currency_base", "") or ""),
            currency_profit=str(getattr(info, "currency_profit", "") or ""),
            currency_margin=str(getattr(info, "currency_margin", "") or ""),
        )

    def get_tick(self, symbol: str, now_utc: Optional[datetime] = None) -> TickSnapshot:
        """Fetch the latest bid/ask/spread tick and compute staleness age."""
        spec = self.get_symbol_specification(symbol)
        tick = self._connector.backend.symbol_info_tick(symbol)
        if tick is None:
            raise MarketDataError(f"No tick quote available for '{symbol}'.")

        bid = float(getattr(tick, "bid"))
        ask = float(getattr(tick, "ask"))
        if bid <= 0.0 or ask <= 0.0 or ask < bid:
            raise MarketDataError(f"Invalid tick prices for '{symbol}': bid={bid}, ask={ask}")

        tick_epoch = float(getattr(tick, "time", 0))
        tick_time = datetime.fromtimestamp(tick_epoch, tz=timezone.utc)
        ref_now = now_utc or datetime.now(timezone.utc)
        age_seconds = max(0.0, (ref_now - tick_time).total_seconds())

        spread_points = round((ask - bid) / spec.point, 2) if spec.point > 0 else 0.0
        pip_size = pip_size_for_digits(spec.digits)
        spread_pips = round((ask - bid) / pip_size, 3) if pip_size > 0 else 0.0

        return TickSnapshot(
            symbol=symbol,
            bid=bid,
            ask=ask,
            last=float(getattr(tick, "last", 0.0) or 0.0),
            volume=float(getattr(tick, "volume_real", getattr(tick, "volume", 0.0)) or 0.0),
            spread_points=spread_points,
            spread_pips=spread_pips,
            time_utc=tick_time,
            age_seconds=age_seconds,
        )

    def get_ohlc_candles(
        self,
        symbol: str,
        timeframe: Timeframe,
        count: int = 500,
        completed_only: bool = True,
    ) -> pd.DataFrame:
        """
        Retrieve historical OHLC candles as a UTC-indexed DataFrame.

        When `completed_only` is True (the safe default to avoid look-ahead /
        incomplete-candle signals), the current forming bar (index 0 in MT5) is excluded.
        """
        if count <= 0:
            raise ValueError("count must be positive.")

        self.ensure_symbol_selected(symbol)
        mt5_tf = self._resolve_mt5_timeframe(timeframe)
        start_pos = 1 if completed_only else 0
        rates = self._connector.backend.copy_rates_from_pos(symbol, mt5_tf, start_pos, count)
        if rates is None or len(rates) == 0:
            raise MarketDataError(
                f"Failed to fetch OHLC rates for {symbol} {timeframe.value}."
            )

        return self._rates_to_dataframe(rates)

    def get_ohlc_range(
        self,
        symbol: str,
        timeframe: Timeframe,
        date_from: datetime,
        date_to: datetime,
    ) -> pd.DataFrame:
        """Retrieve historical OHLC candles across an explicit UTC date range."""
        self.ensure_symbol_selected(symbol)
        mt5_tf = self._resolve_mt5_timeframe(timeframe)
        rates = self._connector.backend.copy_rates_range(symbol, mt5_tf, date_from, date_to)
        if rates is None or len(rates) == 0:
            raise MarketDataError(
                f"No OHLC rates returned for {symbol} {timeframe.value} in range."
            )
        return self._rates_to_dataframe(rates)

    def get_ticks_from(
        self,
        symbol: str,
        date_from: datetime,
        count: int = 1000,
    ) -> pd.DataFrame:
        """Retrieve historical tick sequence from a UTC timestamp."""
        self.ensure_symbol_selected(symbol)
        ticks = self._connector.backend.copy_ticks_from(symbol, date_from, count, _COPY_TICKS_ALL)
        if ticks is None or len(ticks) == 0:
            return pd.DataFrame(columns=["time", "bid", "ask", "last", "volume", "flags"])
        df = pd.DataFrame(ticks)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        return df.sort_values("time").reset_index(drop=True)

    @staticmethod
    def _resolve_mt5_timeframe(timeframe: Timeframe) -> int:
        try:
            import MetaTrader5 as mt5  # type: ignore

            return int(getattr(mt5, f"TIMEFRAME_{timeframe.value}"))
        except ImportError:
            return TIMEFRAME_TO_MT5[timeframe]

    @staticmethod
    def _rates_to_dataframe(rates) -> pd.DataFrame:
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)
        expected = ["time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"]
        for col in expected:
            if col not in df.columns:
                df[col] = 0
        return df[expected]

