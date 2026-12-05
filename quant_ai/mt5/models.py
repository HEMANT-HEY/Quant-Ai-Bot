"""Strongly-typed domain models for MetaTrader 5 integration."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class AccountTradeMode(str, Enum):
    DEMO = "DEMO"
    CONTEST = "CONTEST"
    REAL = "REAL"
    UNKNOWN = "UNKNOWN"


class FillingMode(str, Enum):
    FOK = "FOK"
    IOC = "IOC"
    RETURN = "RETURN"


class MT5HealthStatus(BaseModel):
    connected: bool
    terminal_connected: bool = False
    trade_allowed: bool = False
    terminal_build: Optional[int] = None
    terminal_company: Optional[str] = None
    terminal_path: Optional[str] = None
    last_checked_utc: datetime
    last_error_code: Optional[int] = None
    last_error_message: Optional[str] = None


class AccountSnapshot(BaseModel):
    login: int
    name: str = ""
    server: str = ""
    currency: str = "USD"
    leverage: int = 0
    balance: float
    equity: float
    margin: float = 0.0
    free_margin: float
    margin_level: Optional[float] = None
    profit: float = 0.0
    trade_allowed: bool = False
    trade_expert: bool = False
    trade_mode: AccountTradeMode = AccountTradeMode.UNKNOWN
    is_demo: bool = True
    retrieved_at_utc: datetime


class SymbolSpecification(BaseModel):
    symbol: str
    description: str = ""
    digits: int
    point: float
    volume_min: float
    volume_max: float
    volume_step: float
    contract_size: float
    tick_size: float
    tick_value: float
    tick_value_profit: float
    tick_value_loss: float
    stops_level: int
    freeze_level: int
    spread_points: int = 0
    spread_float: bool = True
    trade_mode: int = 0
    allowed_filling_modes: List[FillingMode] = Field(default_factory=list)
    visible: bool = True
    currency_base: str = ""
    currency_profit: str = ""
    currency_margin: str = ""


class TickSnapshot(BaseModel):
    symbol: str
    bid: float
    ask: float
    last: float = 0.0
    volume: float = 0.0
    spread_points: float
    spread_pips: float
    time_utc: datetime
    age_seconds: float


class PositionInfo(BaseModel):
    ticket: int
    symbol: str
    side: OrderSide
    volume: float
    price_open: float
    price_current: float
    sl: float
    tp: float
    profit: float
    swap: float
    commission: float = 0.0
    magic: int
    comment: str = ""
    time_open_utc: datetime


class PendingOrderInfo(BaseModel):
    ticket: int
    symbol: str
    order_type: int
    volume_initial: float
    volume_current: float
    price_open: float
    sl: float
    tp: float
    magic: int
    comment: str = ""
    time_setup_utc: datetime


class OrderCheckOutcome(BaseModel):
    valid: bool
    retcode: int
    comment: str = ""
    balance: float = 0.0
    equity: float = 0.0
    margin: float = 0.0
    margin_free: float = 0.0
    margin_level: float = 0.0
    estimated_profit: float = 0.0


class ExecutionResult(BaseModel):
    success: bool
    uncertain: bool = False
    retcode: int
    retcode_description: str = ""
    order_ticket: Optional[int] = None
    deal_ticket: Optional[int] = None
    position_ticket: Optional[int] = None
    requested_price: Optional[float] = None
    executed_price: Optional[float] = None
    slippage_points: Optional[float] = None
    volume: float = 0.0
    comment: str = ""
    client_order_id: str = ""
    reconciled: bool = False
    executed_at_utc: datetime

