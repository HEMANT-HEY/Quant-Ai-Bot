"""Transactional repository for QUANT AI trade journal, snapshots, decisions, and audit logs."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from quant_ai.database.models import (
    AuditLogRecord,
    Base,
    DecisionRecord,
    MarketSnapshotRecord,
    TradeRecord,
)


def create_db_engine(database_url: str) -> Engine:
    if database_url.startswith("sqlite:///"):
        raw_path = database_url.replace("sqlite:///", "", 1)
        if raw_path != ":memory:":
            Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(database_url, connect_args=connect_args, future=True)


class TradeJournalRepository:
    """Provides safe, transactional persistence for trades, decisions, and audit logs."""

    def __init__(self, database_url: str = "sqlite:///:memory:") -> None:
        self.engine = create_db_engine(database_url)
        Base.metadata.create_all(self.engine)
        self._session_factory = sessionmaker(
            bind=self.engine,
            expire_on_commit=False,
            class_=Session,
        )

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def save_market_snapshot(
        self,
        symbol: str,
        bid: float,
        ask: float,
        spread_pips: float,
        market_direction: str,
        market_regime: str,
        trend_strength: float,
        session_name: str,
        should_trade: bool,
        no_trade_reasons: list[str],
        captured_at_utc: Optional[datetime] = None,
    ) -> MarketSnapshotRecord:
        rec = MarketSnapshotRecord(
            symbol=symbol,
            captured_at_utc=captured_at_utc or datetime.now(timezone.utc),
            bid=bid,
            ask=ask,
            spread_pips=spread_pips,
            market_direction=market_direction,
            market_regime=market_regime,
            trend_strength=trend_strength,
            session_name=session_name,
            should_trade=should_trade,
            no_trade_reasons_json=json.dumps(no_trade_reasons),
        )
        with self.session_scope() as s:
            s.add(rec)
            s.flush()
            return rec

    def save_decision(
        self,
        symbol: str,
        action: str,
        selected_strategy: Optional[str],
        entry_price: Optional[float],
        sl_price: Optional[float],
        tp_price: Optional[float],
        risk_reward: Optional[float],
        lot_size: float,
        risk_amount: float,
        accepted_reasons: list[str],
        rejected_reasons: list[str],
        decided_at_utc: Optional[datetime] = None,
        model_version: str = "rules_v1",
        strategy_version: str = "1.0.0",
    ) -> DecisionRecord:
        rec = DecisionRecord(
            symbol=symbol,
            decided_at_utc=decided_at_utc or datetime.now(timezone.utc),
            action=action,
            selected_strategy=selected_strategy,
            entry_price=entry_price,
            sl_price=sl_price,
            tp_price=tp_price,
            risk_reward=risk_reward,
            lot_size=lot_size,
            risk_amount=risk_amount,
            model_version=model_version,
            strategy_version=strategy_version,
            accepted_reasons_json=json.dumps(accepted_reasons),
            rejected_reasons_json=json.dumps(rejected_reasons),
        )
        with self.session_scope() as s:
            s.add(rec)
            s.flush()
            return rec

    def create_trade(self, trade: TradeRecord) -> TradeRecord:
        with self.session_scope() as s:
            s.add(trade)
            s.flush()
            return trade

    def get_trade_by_client_id(self, client_order_id: str) -> Optional[TradeRecord]:
        with self.session_scope() as s:
            stmt = select(TradeRecord).where(TradeRecord.client_order_id == client_order_id)
            return s.scalar(stmt)

    def get_open_trades(self, symbol: Optional[str] = None) -> list[TradeRecord]:
        with self.session_scope() as s:
            stmt = select(TradeRecord).where(TradeRecord.status == "OPEN")
            if symbol:
                stmt = stmt.where(TradeRecord.symbol == symbol.upper())
            return list(s.scalars(stmt).all())

    def get_all_trades(self) -> list[TradeRecord]:
        with self.session_scope() as s:
            stmt = select(TradeRecord).order_by(TradeRecord.opened_at_utc.desc())
            return list(s.scalars(stmt).all())

    def update_trade_sl_tp(
        self,
        client_order_id: str,
        new_sl: Optional[float] = None,
        new_tp: Optional[float] = None,
        partial_taken: Optional[bool] = None,
        remaining_lots: Optional[float] = None,
        realized_pnl_delta: float = 0.0,
    ) -> Optional[TradeRecord]:
        with self.session_scope() as s:
            rec = s.scalar(select(TradeRecord).where(TradeRecord.client_order_id == client_order_id))
            if rec is None:
                return None
            if new_sl is not None:
                rec.current_sl = new_sl
            if new_tp is not None:
                rec.tp = new_tp
            if partial_taken is not None:
                rec.partial_taken = partial_taken
            if remaining_lots is not None:
                rec.remaining_lots = remaining_lots
            if realized_pnl_delta != 0.0:
                rec.profit_loss += realized_pnl_delta
            s.add(rec)
            return rec

    def mark_trade_closed(
        self,
        client_order_id: str,
        exit_price: Optional[float],
        profit_loss: float,
        exit_reason: str,
        commission: float = 0.0,
        swap: float = 0.0,
        closed_at_utc: Optional[datetime] = None,
    ) -> Optional[TradeRecord]:
        with self.session_scope() as s:
            rec = s.scalar(select(TradeRecord).where(TradeRecord.client_order_id == client_order_id))
            if rec is None:
                return None
            rec.status = "CLOSED"
            rec.exit_price = exit_price
            rec.profit_loss = profit_loss
            rec.commission = commission
            rec.swap = swap
            rec.remaining_lots = 0.0
            rec.exit_reason = exit_reason
            rec.closed_at_utc = closed_at_utc or datetime.now(timezone.utc)
            s.add(rec)
            return rec

    def log_audit(
        self,
        event_type: str,
        message: str,
        severity: str = "INFO",
        symbol: Optional[str] = None,
        client_order_id: Optional[str] = None,
        details: Optional[dict] = None,
    ) -> AuditLogRecord:
        rec = AuditLogRecord(
            event_type=event_type,
            severity=severity,
            symbol=symbol,
            client_order_id=client_order_id,
            message=message,
            details_json=json.dumps(details or {}, default=str),
        )
        with self.session_scope() as s:
            s.add(rec)
            s.flush()
            return rec

    def get_audit_logs(self, limit: int = 100) -> list[AuditLogRecord]:
        with self.session_scope() as s:
            stmt = select(AuditLogRecord).order_by(AuditLogRecord.id.desc()).limit(limit)
            return list(s.scalars(stmt).all())

