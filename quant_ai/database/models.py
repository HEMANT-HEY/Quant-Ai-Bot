"""SQLAlchemy ORM models for QUANT AI trade journal, signals, snapshots, and audit trail."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class MarketSnapshotRecord(Base):
    __tablename__ = "market_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(20), index=True)
    captured_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)
    bid: Mapped[float] = mapped_column(Float)
    ask: Mapped[float] = mapped_column(Float)
    spread_pips: Mapped[float] = mapped_column(Float)
    market_direction: Mapped[str] = mapped_column(String(20))
    market_regime: Mapped[str] = mapped_column(String(32))
    trend_strength: Mapped[float] = mapped_column(Float)
    session_name: Mapped[str] = mapped_column(String(32))
    should_trade: Mapped[bool] = mapped_column(Boolean)
    no_trade_reasons_json: Mapped[str] = mapped_column(Text, default="[]")


class DecisionRecord(Base):
    __tablename__ = "trade_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(20), index=True)
    decided_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)
    action: Mapped[str] = mapped_column(String(16), index=True)  # BUY, SELL, NO_TRADE
    selected_strategy: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    entry_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    sl_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    tp_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    risk_reward: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    lot_size: Mapped[float] = mapped_column(Float, default=0.0)
    risk_amount: Mapped[float] = mapped_column(Float, default=0.0)
    model_version: Mapped[str] = mapped_column(String(32), default="rules_v1")
    strategy_version: Mapped[str] = mapped_column(String(32), default="1.0.0")
    accepted_reasons_json: Mapped[str] = mapped_column(Text, default="[]")
    rejected_reasons_json: Mapped[str] = mapped_column(Text, default="[]")


class TradeRecord(Base):
    __tablename__ = "trades"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    client_order_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    symbol: Mapped[str] = mapped_column(String(20), index=True)
    side: Mapped[str] = mapped_column(String(8))
    status: Mapped[str] = mapped_column(String(24), index=True)  # OPEN, CLOSED, REJECTED, UNCERTAIN
    trading_mode: Mapped[str] = mapped_column(String(24), default="DEMO_AUTO")
    magic_number: Mapped[int] = mapped_column(Integer)

    order_ticket: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    deal_ticket: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    position_ticket: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)

    requested_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    entry_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    exit_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    initial_sl: Mapped[float] = mapped_column(Float)
    current_sl: Mapped[float] = mapped_column(Float)
    tp: Mapped[float] = mapped_column(Float)

    lot_size: Mapped[float] = mapped_column(Float)
    remaining_lots: Mapped[float] = mapped_column(Float)
    risk_amount: Mapped[float] = mapped_column(Float, default=0.0)
    risk_pct: Mapped[float] = mapped_column(Float, default=0.0)

    profit_loss: Mapped[float] = mapped_column(Float, default=0.0)
    commission: Mapped[float] = mapped_column(Float, default=0.0)
    swap: Mapped[float] = mapped_column(Float, default=0.0)
    slippage_points: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    execution_retcode: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    execution_result: Mapped[str] = mapped_column(String(255), default="")
    strategy_name: Mapped[str] = mapped_column(String(64), default="")
    strategy_version: Mapped[str] = mapped_column(String(32), default="1.0.0")
    model_version: Mapped[str] = mapped_column(String(32), default="rules_v1")

    partial_taken: Mapped[bool] = mapped_column(Boolean, default=False)
    exit_reason: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)

    opened_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)
    closed_at_utc: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, onupdate=_utc_now)


class AuditLogRecord(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)
    event_type: Mapped[str] = mapped_column(String(48), index=True)
    severity: Mapped[str] = mapped_column(String(16), default="INFO")
    symbol: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    client_order_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    message: Mapped[str] = mapped_column(Text)
    details_json: Mapped[str] = mapped_column(Text, default="{}")

