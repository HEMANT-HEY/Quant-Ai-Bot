"""
DEMO-ONLY Automated MT5 Trading Orchestrator (OrderManager) for QUANT AI.

Coordinates:
- Connection verification & safe reconnection
- Multi-timeframe market data retrieval (H4, H1, M15, M5)
- Market intelligence & strategy decision processing
- Pre-order 10-point risk & order_check() validation
- Idempotent BUY/SELL order submission & position verification
- Active position monitoring (partial exit, BE, trailing stop, max holding, invalidation)
- Trade journal & audit logging
- Hard emergency shutdown
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Iterable, Optional

import pandas as pd
from pydantic import BaseModel, Field

from quant_ai.analysis.market_intelligence import MarketIntelligenceEngine
from quant_ai.analysis.news_filter import EconomicEvent, EconomicNewsFilter
from quant_ai.config import AppSettings, Timeframe, TradingMode
from quant_ai.database.models import TradeRecord
from quant_ai.database.repository import TradeJournalRepository
from quant_ai.execution.order_validator import OrderValidator
from quant_ai.execution.reconciliation import TradeReconciler
from quant_ai.mt5.account import AccountService
from quant_ai.mt5.connector import MT5Connector
from quant_ai.mt5.executor import MT5Executor
from quant_ai.mt5.market_data import MarketDataService
from quant_ai.mt5.models import AccountTradeMode, ExecutionResult, OrderSide
from quant_ai.mt5.positions import PositionService
from quant_ai.notifications import TelegramNotifier
from quant_ai.risk.exposure import ExposureManager
from quant_ai.risk.risk_guard import AccountRiskState, RiskGuard
from quant_ai.risk.take_profit import TradeLifecycleManager, TradeManagementConfig
from quant_ai.strategies.base_strategy import DecisionAction, TradeDecision
from quant_ai.strategies.strategy_selector import EntryDecisionEngine


logger = logging.getLogger("quant_ai.execution.order_manager")


class CycleSymbolOutcome(BaseModel):
    symbol: str
    decision_action: str
    executed: bool = False
    client_order_id: Optional[str] = None
    execution_result: Optional[ExecutionResult] = None
    notes: list[str] = Field(default_factory=list)


class CycleReport(BaseModel):
    ran_at_utc: datetime
    mode: str
    account_login: int
    account_mode: str
    balance: float
    equity: float
    free_margin: float
    emergency_stop_active: bool
    reconciled_clean: bool
    symbol_outcomes: list[CycleSymbolOutcome] = Field(default_factory=list)
    monitored_actions: list[str] = Field(default_factory=list)


class DemoOrderManager:
    """
    End-to-end automated trading controller strictly locked to MT5 DEMO mode.
    """

    def __init__(
        self,
        settings: AppSettings,
        connector: MT5Connector,
        journal: Optional[TradeJournalRepository] = None,
        decision_engine: Optional[EntryDecisionEngine] = None,
        risk_guard: Optional[RiskGuard] = None,
        management_config: Optional[TradeManagementConfig] = None,
        notifier: Optional[TelegramNotifier] = None,
        timeframes: tuple[Timeframe, ...] = (
            Timeframe.H4,
            Timeframe.H1,
            Timeframe.M15,
            Timeframe.M5,
        ),
    ) -> None:
        if settings.trading_mode == TradingMode.LIVE_AUTO or settings.live_trading_enabled:
            raise PermissionError(
                "DemoOrderManager refuses to initialize with LIVE_AUTO / live_trading_enabled=True."
            )

        self.settings = settings
        self.connector = connector
        self.account_svc = AccountService(connector)
        self.market_data = MarketDataService(connector)
        self.positions = PositionService(connector)
        self.executor = MT5Executor(
            connector=connector,
            market_data=self.market_data,
            positions=self.positions,
            magic_number=settings.magic_number,
        )
        self.journal = journal or TradeJournalRepository(settings.database_url)
        self.notifier = notifier or TelegramNotifier()
        self.risk_guard = risk_guard or RiskGuard(settings.risk)
        self.intelligence_engine = MarketIntelligenceEngine()
        self.news_filter = EconomicNewsFilter()
        self.decision_engine = decision_engine or EntryDecisionEngine(
            intelligence_engine=self.intelligence_engine,
            news_filter=self.news_filter,
            risk_guard=self.risk_guard,
            execution_enabled=True,
        )
        self.validator = OrderValidator(
            connector=connector,
            account_svc=self.account_svc,
            market_data=self.market_data,
            executor=self.executor,
            risk_guard=self.risk_guard,
            trading_mode=settings.trading_mode,
            allow_live_execution=False,
            magic_number=settings.magic_number,
        )
        self.reconciler = TradeReconciler(
            positions=self.positions,
            journal=self.journal,
            magic_number=settings.magic_number,
        )
        self.lifecycle = TradeLifecycleManager(management_config or TradeManagementConfig())
        self.timeframes = timeframes

        self._day_start_equity: Optional[float] = None
        self._day_marker: Optional[object] = None
        self._peak_equity: float = 0.0

    def run_cycle(
        self,
        symbols: Optional[Iterable[str]] = None,
        news_events: Optional[Iterable[EconomicEvent]] = None,
        calendar_available: bool = True,
        candle_count: int = 220,
    ) -> CycleReport:
        """
        Execute one full automated DEMO monitoring + signal + validation + execution cycle.
        """
        now_utc = datetime.now(timezone.utc)
        self.connector.ensure_connected()
        account = self.account_svc.verify_trading_mode_alignment(
            configured_mode=self.settings.trading_mode,
            live_trading_enabled=False,
        )
        if account.trade_mode != AccountTradeMode.DEMO:
            raise PermissionError("Refusing cycle on non-DEMO account.")

        if self._day_marker != now_utc.date() or self._day_start_equity is None:
            self._day_marker = now_utc.date()
            self._day_start_equity = account.equity
        self._peak_equity = max(self._peak_equity, account.equity)

        # 1. Reconcile local DB with live MT5 positions first
        reconcile_rep = self.reconciler.sync()

        # 2. Monitor & manage open positions (partial exit, BE, trailing, max holding)
        monitored_actions = self.monitor_open_positions(now_utc=now_utc)

        # Check emergency stop / daily loss / drawdown before evaluating new entries
        if self.risk_guard.emergency_stop_active:
            self.journal.log_audit(
                event_type="CYCLE_SKIPPED_EMERGENCY_STOP",
                severity="WARNING",
                message=f"Cycle blocked by emergency stop: {self.risk_guard.emergency_reason}",
            )
            return CycleReport(
                ran_at_utc=now_utc,
                mode=self.settings.trading_mode.value,
                account_login=account.login,
                account_mode=account.trade_mode.value,
                balance=account.balance,
                equity=account.equity,
                free_margin=account.free_margin,
                emergency_stop_active=True,
                reconciled_clean=reconcile_rep.is_clean,
                monitored_actions=monitored_actions,
            )

        target_symbols = [s.upper() for s in (symbols or self.settings.symbols)]
        outcomes: list[CycleSymbolOutcome] = []

        for symbol in target_symbols:
            outcome = self._process_symbol(
                symbol=symbol,
                account=account,
                now_utc=now_utc,
                news_events=news_events,
                calendar_available=calendar_available,
                candle_count=candle_count,
            )
            outcomes.append(outcome)

        return CycleReport(
            ran_at_utc=now_utc,
            mode=self.settings.trading_mode.value,
            account_login=account.login,
            account_mode=account.trade_mode.value,
            balance=account.balance,
            equity=account.equity,
            free_margin=account.free_margin,
            emergency_stop_active=self.risk_guard.emergency_stop_active,
            reconciled_clean=reconcile_rep.is_clean,
            symbol_outcomes=outcomes,
            monitored_actions=monitored_actions,
        )

    def _process_symbol(
        self,
        symbol: str,
        account,
        now_utc: datetime,
        news_events: Optional[Iterable[EconomicEvent]],
        calendar_available: bool,
        candle_count: int,
    ) -> CycleSymbolOutcome:
        notes: list[str] = []
        try:
            spec = self.market_data.get_symbol_specification(symbol)
            tick = self.market_data.get_tick(symbol, now_utc=now_utc)
            candles_by_tf: dict[Timeframe, pd.DataFrame] = {}
            for tf in self.timeframes:
                candles_by_tf[tf] = self.market_data.get_ohlc_candles(
                    symbol=symbol,
                    timeframe=tf,
                    count=candle_count,
                    completed_only=True,
                )
        except Exception as exc:
            msg = f"Data retrieval failed for {symbol}: {exc}"
            logger.warning(msg)
            self.journal.log_audit("DATA_ERROR", msg, severity="WARNING", symbol=symbol)
            return CycleSymbolOutcome(symbol=symbol, decision_action="NO_TRADE", notes=[msg])

        intel = self.intelligence_engine.analyze(
            symbol=symbol,
            candles_by_tf=candles_by_tf,
            as_of_utc=now_utc,
            current_spread_pips=tick.spread_pips,
        )
        self.journal.save_market_snapshot(
            symbol=symbol,
            bid=tick.bid,
            ask=tick.ask,
            spread_pips=tick.spread_pips,
            market_direction=intel.market_direction.value,
            market_regime=intel.market_regime.value,
            trend_strength=intel.trend_strength,
            session_name=intel.session.primary_session.value,
            should_trade=intel.should_trade,
            no_trade_reasons=intel.no_trade_conditions,
            captured_at_utc=now_utc,
        )

        live_positions = self.positions.get_open_positions(magic=self.settings.magic_number)
        open_risk = ExposureManager.from_mt5_positions(
            live_positions, default_risk_pct=self.settings.risk.risk_per_trade_pct
        )
        acct_state = AccountRiskState(
            account_equity=account.equity,
            account_balance=account.balance,
            free_margin=account.free_margin,
            leverage=account.leverage or 100,
            day_start_equity=self._day_start_equity or account.equity,
            peak_equity=self._peak_equity or account.equity,
            terminal_connected=True,
            trade_allowed=account.trade_allowed,
            tick_age_seconds=tick.age_seconds,
            spread_pips=tick.spread_pips,
        )

        decision: TradeDecision = self.decision_engine.decide(
            symbol=symbol,
            candles_by_tf=candles_by_tf,
            as_of_utc=now_utc,
            spec=spec,
            bid=tick.bid,
            ask=tick.ask,
            spread_pips=tick.spread_pips,
            account_state=acct_state,
            open_positions=open_risk,
            news_events=news_events,
            calendar_available=calendar_available,
            precomputed_intelligence=intel,
        )

        self.journal.save_decision(
            symbol=symbol,
            action=decision.action.value,
            selected_strategy=decision.selected_strategy,
            entry_price=decision.entry_price,
            sl_price=decision.sl_price,
            tp_price=decision.tp_price,
            risk_reward=decision.risk_reward,
            lot_size=decision.lot_size,
            risk_amount=decision.risk_amount,
            accepted_reasons=decision.accepted_reasons,
            rejected_reasons=decision.rejected_reasons,
            decided_at_utc=now_utc,
        )

        if decision.action == DecisionAction.NO_TRADE:
            return CycleSymbolOutcome(
                symbol=symbol,
                decision_action="NO_TRADE",
                executed=False,
                notes=decision.rejected_reasons[:3],
            )

        if self.settings.trading_mode == TradingMode.SIGNAL_ONLY:
            notes.append("SIGNAL_ONLY mode: execution skipped.")
            return CycleSymbolOutcome(
                symbol=symbol,
                decision_action=decision.action.value,
                executed=False,
                notes=notes,
            )

        side = OrderSide.BUY if decision.action == DecisionAction.BUY else OrderSide.SELL
        assert decision.sl_price is not None and decision.tp_price is not None

        # Pre-order 10-point validation
        precheck = self.validator.validate_before_order(
            symbol=symbol,
            side=side,
            sl_price=decision.sl_price,
            tp_price=decision.tp_price,
            day_start_equity=self._day_start_equity or account.equity,
            peak_equity=self._peak_equity or account.equity,
            open_positions=open_risk,
            now_utc=now_utc,
        )
        if not precheck.valid:
            msg = f"OrderValidator rejected {symbol} {side.value}: {'; '.join(precheck.rejection_reasons)}"
            logger.warning(msg)
            self.journal.log_audit("ORDER_VALIDATION_REJECTED", msg, severity="WARNING", symbol=symbol)
            if self.risk_guard.emergency_stop_active:
                self.emergency_shutdown(self.risk_guard.emergency_reason or "Risk limit breached")
            return CycleSymbolOutcome(
                symbol=symbol,
                decision_action=decision.action.value,
                executed=False,
                notes=precheck.rejection_reasons,
            )

        # Unique idempotent client order ID
        cid = f"qa-{symbol}-{uuid.uuid4().hex[:8]}"
        if self.journal.get_trade_by_client_id(cid) is not None:
            notes.append("Duplicate client_order_id prevented.")
            return CycleSymbolOutcome(symbol=symbol, decision_action="NO_TRADE", executed=False, notes=notes)

        exec_res = self.executor.place_market_order(
            symbol=symbol,
            side=side,
            volume=precheck.normalized_volume,
            sl=decision.sl_price,
            tp=decision.tp_price,
            client_order_id=cid,
        )

        status = "OPEN" if (exec_res.success and exec_res.reconciled) else ("UNCERTAIN" if exec_res.uncertain else "REJECTED")
        trade_rec = TradeRecord(
            client_order_id=cid,
            symbol=symbol,
            side=side.value,
            status=status,
            trading_mode=self.settings.trading_mode.value,
            magic_number=self.settings.magic_number,
            order_ticket=exec_res.order_ticket,
            deal_ticket=exec_res.deal_ticket,
            position_ticket=exec_res.position_ticket,
            requested_price=exec_res.requested_price,
            entry_price=exec_res.executed_price,
            initial_sl=decision.sl_price,
            current_sl=decision.sl_price,
            tp=decision.tp_price,
            lot_size=exec_res.volume or precheck.normalized_volume,
            remaining_lots=exec_res.volume or precheck.normalized_volume,
            risk_amount=precheck.risk_validation.position_size.risk_amount if (precheck.risk_validation and precheck.risk_validation.position_size) else decision.risk_amount,
            risk_pct=precheck.risk_validation.position_size.risk_pct if (precheck.risk_validation and precheck.risk_validation.position_size) else decision.risk_pct,
            slippage_points=exec_res.slippage_points,
            execution_retcode=exec_res.retcode,
            execution_result=exec_res.retcode_description,
            strategy_name=decision.selected_strategy or "",
            opened_at_utc=exec_res.executed_at_utc,
        )
        self.journal.create_trade(trade_rec)

        self.journal.log_audit(
            event_type="ORDER_EXECUTED" if exec_res.success else "ORDER_FAILED",
            severity="INFO" if exec_res.success else "ERROR",
            symbol=symbol,
            client_order_id=cid,
            message=(
                f"{side.value} {symbol} vol={trade_rec.lot_size:.2f} retcode={exec_res.retcode} "
                f"reconciled={exec_res.reconciled} price={exec_res.executed_price}"
            ),
            details=exec_res.model_dump(mode="json"),
        )
        if exec_res.success and exec_res.reconciled:
            self.notifier.send_message(
                "ORDER_EXECUTED",
                f"{side.value} {symbol} vol={trade_rec.lot_size:.2f} @ {exec_res.executed_price} "
                f"SL={decision.sl_price} TP={decision.tp_price}",
            )
        logger.info(
            "Trade %s %s %s: success=%s reconciled=%s ticket=%s price=%s slippage_pts=%s",
            cid,
            side.value,
            symbol,
            exec_res.success,
            exec_res.reconciled,
            exec_res.position_ticket,
            exec_res.executed_price,
            exec_res.slippage_points,
        )

        return CycleSymbolOutcome(
            symbol=symbol,
            decision_action=decision.action.value,
            executed=(exec_res.success and exec_res.reconciled),
            client_order_id=cid,
            execution_result=exec_res,
            notes=decision.accepted_reasons,
        )

    def monitor_open_positions(self, now_utc: Optional[datetime] = None) -> list[str]:
        """Monitor open MT5 positions for partial exit, breakeven, trailing SL, or time exit."""
        ref_now = now_utc or datetime.now(timezone.utc)
        actions_log: list[str] = []
        live_positions = self.positions.get_open_positions(magic=self.settings.magic_number)

        for pos in live_positions:
            local = self.journal.get_trade_by_client_id(pos.comment) if pos.comment else None
            initial_sl = local.initial_sl if local else pos.sl
            partial_taken = local.partial_taken if local else False
            opened_at = local.opened_at_utc if local else pos.time_open_utc
            if opened_at.tzinfo is None:
                opened_at = opened_at.replace(tzinfo=timezone.utc)

            try:
                spec = self.market_data.get_symbol_specification(pos.symbol)
                df_m15 = self.market_data.get_ohlc_candles(
                    pos.symbol, Timeframe.M15, count=20, completed_only=True
                )
                atr = float((df_m15["high"].astype(float) - df_m15["low"].astype(float)).tail(14).mean())
            except Exception as exc:
                actions_log.append(f"Monitor skipped {pos.symbol}#{pos.ticket}: {exc}")
                continue

            mgmt = self.lifecycle.evaluate(
                side=pos.side,
                entry_price=pos.price_open,
                initial_sl=initial_sl,
                current_sl=pos.sl,
                current_price=pos.price_current,
                atr=atr,
                opened_at=opened_at,
                now_utc=ref_now,
                spec=spec,
                partial_already_taken=partial_taken,
            )

            if mgmt.close_full:
                close_res = self.executor.close_position(
                    pos.ticket, reason=mgmt.close_reason or "lifecycle_exit"
                )
                if close_res.success and local is not None:
                    self.journal.mark_trade_closed(
                        client_order_id=local.client_order_id,
                        exit_price=close_res.executed_price,
                        profit_loss=pos.profit + local.profit_loss,
                        exit_reason=mgmt.close_reason or "lifecycle_exit",
                        commission=pos.commission,
                        swap=pos.swap,
                        closed_at_utc=ref_now,
                    )
                msg = f"Closed {pos.symbol}#{pos.ticket}: {mgmt.close_reason} (ok={close_res.success})"
                actions_log.append(msg)
                self.journal.log_audit("POSITION_CLOSED", msg, symbol=pos.symbol, client_order_id=pos.comment)
                if close_res.success:
                    self.notifier.send_message("POSITION_CLOSED", msg)
                continue

            if mgmt.partial_close_fraction > 0 and not partial_taken:
                part_vol = round(pos.volume * mgmt.partial_close_fraction, 2)
                if part_vol >= spec.volume_min:
                    part_res = self.executor.close_position(pos.ticket, volume=part_vol, reason="partial_tp1")
                    rem_after = max(0.0, round(pos.volume - part_res.volume, 2))
                    if part_res.success and local is not None:
                        self.journal.update_trade_sl_tp(
                            client_order_id=local.client_order_id,
                            partial_taken=True,
                            remaining_lots=rem_after,
                            realized_pnl_delta=pos.profit * mgmt.partial_close_fraction,
                        )
                    msg = f"Partial close {pos.symbol}#{pos.ticket} vol={part_vol:.2f} (ok={part_res.success})"
                    actions_log.append(msg)
                    self.journal.log_audit("PARTIAL_EXIT", msg, symbol=pos.symbol, client_order_id=pos.comment)
                    if part_res.success and rem_after <= 1e-6:
                        continue

            if mgmt.new_sl is not None:
                mod_res = self.executor.modify_position_sl_tp(
                    ticket=pos.ticket,
                    new_sl=mgmt.new_sl,
                    new_tp=pos.tp,
                )
                if mod_res.success and local is not None:
                    self.journal.update_trade_sl_tp(
                        client_order_id=local.client_order_id,
                        new_sl=mgmt.new_sl,
                    )
                tag = "BREAKEVEN" if mgmt.moved_to_breakeven else "TRAILING_SL"
                msg = f"{tag} {pos.symbol}#{pos.ticket} SL->{mgmt.new_sl:.5f} (ok={mod_res.success})"
                actions_log.append(msg)
                self.journal.log_audit(tag, msg, symbol=pos.symbol, client_order_id=pos.comment)
                if mod_res.success:
                    self.notifier.send_message("SL_MODIFIED", msg)

        return actions_log

    def emergency_shutdown(self, reason: str, close_open_positions: bool = False) -> None:
        """Hard emergency stop: halts all new entries, logs event, optionally closes open demo positions."""
        self.risk_guard.trigger_emergency_stop(reason)
        logger.critical("EMERGENCY SHUTDOWN TRIGGERED: %s", reason)
        self.journal.log_audit(
            event_type="EMERGENCY_SHUTDOWN",
            severity="CRITICAL",
            message=reason,
            details={"close_open_positions": close_open_positions},
        )
        self.notifier.send_message("EMERGENCY_SHUTDOWN", reason)
        if close_open_positions:
            for pos in self.positions.get_open_positions(magic=self.settings.magic_number):
                res = self.executor.close_position(pos.ticket, reason="emergency_stop")
                local = self.journal.get_trade_by_client_id(pos.comment) if pos.comment else None
                if res.success and local is not None:
                    self.journal.mark_trade_closed(
                        client_order_id=local.client_order_id,
                        exit_price=res.executed_price,
                        profit_loss=pos.profit + local.profit_loss,
                        exit_reason="emergency_stop",
                        closed_at_utc=datetime.now(timezone.utc),
                    )
