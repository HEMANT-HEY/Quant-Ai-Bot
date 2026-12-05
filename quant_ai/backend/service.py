"""Application service layer backing the QUANT AI FastAPI dashboard."""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, SecretStr

from quant_ai.ai import ModelRegistry
from quant_ai.analysis import (
    CandlestickScanner,
    IndicatorEngine,
    MarketIntelligenceEngine,
    SMCAnalyzer,
    SupportResistanceAnalyzer,
    scan_report_to_records,
)
from quant_ai.analysis.news_filter import (
    EconomicCategory,
    EconomicEvent,
    EconomicNewsFilter,
    EventImpact,
    NewsFilterConfig,
)
from quant_ai.backtesting import (
    BacktestConfig,
    BacktestEngine,
    MonteCarloAnalyzer,
    WalkForwardValidator,
    compute_backtest_metrics,
)
from quant_ai.backtesting.metrics import SimulatedTrade
from quant_ai.config import AppSettings, MT5Settings, RiskSettings, Timeframe, TradingMode, get_settings
from quant_ai.database import TradeJournalRepository
from quant_ai.execution import DemoOrderManager
from quant_ai.mt5.account import AccountService
from quant_ai.mt5.connector import MT5Backend, MT5Connector
from quant_ai.mt5.executor import MT5Executor
from quant_ai.mt5.market_data import MarketDataService, pip_size_for_digits
from quant_ai.mt5.models import AccountTradeMode, FillingMode, OrderSide, SymbolSpecification
from quant_ai.mt5.positions import PositionService
from quant_ai.notifications import TelegramConfig, TelegramNotifier
from quant_ai.risk import AccountRiskState, RiskGuard
from quant_ai.strategies import EntryDecisionEngine, default_strategy_suite


logger = logging.getLogger("quant_ai.backend.service")


class StrategyRuntimeState(BaseModel):
    strategy_name: str
    enabled: bool = True
    primary_timeframe: str
    compatible_regimes: list[str]
    max_spread_pips: float
    min_risk_reward: float
    target_rr: float
    max_holding_minutes: int


class BacktestRunRequest(BaseModel):
    symbol: str = "EURUSD"
    timeframe: Timeframe = Timeframe.M15
    data_source: str = "MT5_BROKER_HISTORY"  # or "SYNTHETIC_VALIDATION_FIXTURE"
    bars: int = Field(default=320, ge=120, le=2000)
    in_sample_ratio: float = Field(default=0.65, ge=0.4, le=0.8)
    commission_per_lot: float = Field(default=7.0, ge=0.0)
    slippage_pips: float = Field(default=0.2, ge=0.0)
    spread_pips: float = Field(default=1.2, ge=0.0)


class BacktestReportEnvelope(BaseModel):
    report_id: str
    created_at_utc: datetime
    symbol: str
    timeframe: str
    data_source: str
    disclaimer: str
    full_metrics: dict[str, Any]
    in_sample_metrics: dict[str, Any]
    out_of_sample_metrics: dict[str, Any]
    passed_oos_validation: bool
    rejection_reasons: list[str]
    equity_curve: list[float]
    trades_sample: list[dict[str, Any]]


class MT5ConnectRequest(BaseModel):
    login: Optional[int] = None
    password: Optional[str] = None
    server: Optional[str] = None
    terminal_path: Optional[str] = None


class QuantAIService:
    """
    Stateful coordinator for the QUANT AI backend API.
    Never fabricates account balances, positions, or trading results.
    """

    def __init__(
        self,
        settings: Optional[AppSettings] = None,
        mt5_backend: Optional[MT5Backend] = None,
        journal: Optional[TradeJournalRepository] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._mt5_backend = mt5_backend
        self.connector = MT5Connector(self.settings.mt5, backend=mt5_backend)
        self.account_svc = AccountService(self.connector)
        self.market_data = MarketDataService(self.connector)
        self.positions = PositionService(self.connector)
        self.executor = MT5Executor(
            self.connector, self.market_data, self.positions, magic_number=self.settings.magic_number
        )
        self.journal = journal or TradeJournalRepository(self.settings.database_url)
        self.risk_guard = RiskGuard(self.settings.risk)
        self.model_registry = ModelRegistry(self.settings.models_dir)
        self.intelligence = MarketIntelligenceEngine()
        self.indicators = IndicatorEngine()
        self.smc = SMCAnalyzer()
        self.sr = SupportResistanceAnalyzer()
        self.scanner = CandlestickScanner(self.market_data)

        tg_enabled = os.getenv("TELEGRAM_ENABLED", "false").lower() == "true"
        tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
        tg_chat = os.getenv("TELEGRAM_CHAT_ID", "")
        self.telegram = TelegramNotifier(
            TelegramConfig(
                enabled=tg_enabled,
                bot_token=SecretStr(tg_token) if tg_token else None,
                chat_id=tg_chat,
            )
        )

        self._strategies = default_strategy_suite()
        self._strategy_enabled: dict[str, bool] = {s.name: True for s in self._strategies}
        self._backtest_reports: list[BacktestReportEnvelope] = []
        self._calendar_events: list[EconomicEvent] = []
        self._calendar_available: bool = True
        self._news_filter = EconomicNewsFilter(NewsFilterConfig())

        # Attempt non-fatal initial MT5 connection if backend was injected
        if mt5_backend is not None and not self.connector.is_initialized:
            try:
                self.connector.connect()
            except Exception as exc:
                logger.warning("Initial injected MT5 connect failed: %s", exc)

    # ------------------------------------------------------------------
    # Overview & MT5 Account Status
    # ------------------------------------------------------------------
    def get_mt5_status(self) -> dict[str, Any]:
        health = self.connector.check_health()
        account_data = None
        if health.connected:
            try:
                snap = self.account_svc.get_account_snapshot()
                account_data = snap.model_dump(mode="json")
            except Exception as exc:
                health.last_error_message = str(exc)

        return {
            "health": health.model_dump(mode="json"),
            "account": account_data,
            "configured_login": self.settings.mt5.login,
            "configured_server": self.settings.mt5.server,
            "configured_terminal_path": self.settings.mt5.terminal_path,
            "password_configured": bool(self.settings.mt5.password),
            "trading_mode": self.settings.trading_mode.value,
            "live_trading_enabled": self.settings.live_trading_enabled,
        }

    def connect_mt5(self, req: MT5ConnectRequest) -> dict[str, Any]:
        new_mt5 = MT5Settings(
            login=req.login if req.login is not None else self.settings.mt5.login,
            password=SecretStr(req.password) if req.password else self.settings.mt5.password,
            server=req.server if req.server is not None else self.settings.mt5.server,
            terminal_path=(
                req.terminal_path if req.terminal_path is not None else self.settings.mt5.terminal_path
            ),
            timeout_ms=self.settings.mt5.timeout_ms,
            portable=self.settings.mt5.portable,
        )
        self.settings.mt5 = new_mt5
        self.connector = MT5Connector(new_mt5, backend=self._mt5_backend)
        self.account_svc = AccountService(self.connector)
        self.market_data = MarketDataService(self.connector)
        self.positions = PositionService(self.connector)
        self.executor = MT5Executor(
            self.connector, self.market_data, self.positions, magic_number=self.settings.magic_number
        )
        self.scanner = CandlestickScanner(self.market_data)

        self.connector.connect()
        status = self.get_mt5_status()
        self.journal.log_audit(
            event_type="MT5_CONNECTED",
            message=f"Connected to MT5 server={new_mt5.server or 'auto'} login={new_mt5.login or 'terminal'}",
        )
        return status

    def disconnect_mt5(self) -> dict[str, Any]:
        self.connector.disconnect()
        self.journal.log_audit(event_type="MT5_DISCONNECTED", message="MT5 connection closed by user.")
        return self.get_mt5_status()

    def get_overview(self) -> dict[str, Any]:
        mt5_status = self.get_mt5_status()
        account = mt5_status["account"]
        open_positions = self.get_open_positions()
        trades = self.journal.get_all_trades()
        closed_trades = [t for t in trades if t.status == "CLOSED"]

        today_utc = datetime.now(timezone.utc).date()
        realized_total_pnl = round(sum(t.profit_loss + t.swap - t.commission for t in closed_trades), 2)
        realized_today_pnl = round(
            sum(
                t.profit_loss + t.swap - t.commission
                for t in closed_trades
                if t.closed_at_utc and t.closed_at_utc.date() == today_utc
            ),
            2,
        )
        floating_pnl = round(sum(float(p["profit"]) for p in open_positions), 2)

        wins = [t.profit_loss for t in closed_trades if t.profit_loss > 0]
        losses = [abs(t.profit_loss) for t in closed_trades if t.profit_loss < 0]
        win_rate = round(len(wins) / len(closed_trades) * 100.0, 2) if closed_trades else None
        profit_factor = (
            round(sum(wins) / sum(losses), 3)
            if losses
            else (99.9 if wins else None)
        )

        # Drawdown strictly from closed trade equity sequence (if any)
        max_dd_pct = 0.0
        if closed_trades:
            base = float(account["balance"]) if account else 10000.0
            chronological = sorted(closed_trades, key=lambda t: t.closed_at_utc or t.opened_at_utc)
            eq = base - realized_total_pnl
            peak = eq
            for t in chronological:
                eq += t.profit_loss + t.swap - t.commission
                peak = max(peak, eq)
                if peak > 0:
                    max_dd_pct = max(max_dd_pct, (peak - eq) / peak * 100.0)

        ai_status = self.model_registry.get_status_report()

        current_regime = "UNAVAILABLE"
        if mt5_status["health"]["connected"]:
            try:
                intel = self.get_market_intelligence(self.settings.symbols[0])
                current_regime = intel["market_regime"]
            except Exception:
                pass

        return {
            "trading_mode": self.settings.trading_mode.value,
            "live_trading_enabled": self.settings.live_trading_enabled,
            "emergency_stop_active": self.risk_guard.emergency_stop_active,
            "emergency_reason": self.risk_guard.emergency_reason,
            "mt5_connected": bool(mt5_status["health"]["connected"]),
            "trade_allowed": bool(mt5_status["health"]["trade_allowed"]),
            "account": account,
            "daily_pnl": round(realized_today_pnl + floating_pnl, 2) if (closed_trades or open_positions) else 0.0,
            "total_pnl": round(realized_total_pnl + floating_pnl, 2) if (closed_trades or open_positions) else 0.0,
            "open_trades_count": len(open_positions),
            "closed_trades_count": len(closed_trades),
            "win_rate_pct": win_rate,
            "profit_factor": profit_factor,
            "max_drawdown_pct": round(max_dd_pct, 2),
            "ai_status": ai_status.model_dump(mode="json"),
            "current_market_regime": current_regime,
            "symbols": self.settings.symbols,
            "data_integrity_note": "All figures reflect real MT5 & TradeJournal data only (no simulated account metrics).",
        }

    # ------------------------------------------------------------------
    # Market Charts, Intelligence, SMC, Candlestick Scanner, Signals
    # ------------------------------------------------------------------
    def _require_mt5_connected(self) -> None:
        health = self.connector.check_health()
        if not health.connected:
            raise ConnectionError(
                "MT5 terminal is not connected. Connect an MT5 demo terminal in MT5 Account Settings."
            )

    def get_chart_bundle(
        self,
        symbol: str,
        timeframe: Timeframe = Timeframe.H1,
        count: int = 180,
    ) -> dict[str, Any]:
        self._require_mt5_connected()
        sym = symbol.upper()
        df = self.market_data.get_ohlc_candles(sym, timeframe, count=count, completed_only=True)
        ind_df = self.indicators.compute(df)
        smc_rep = self.smc.analyze(df, timeframe=timeframe.value, precomputed_ind_df=ind_df)
        sr_rep = self.sr.analyze(df, timeframe=timeframe.value)
        tick = self.market_data.get_tick(sym)

        candles = []
        ema20 = []
        ema50 = []
        ema200 = []
        rsi14 = []
        for _, row in ind_df.iterrows():
            ts = int(row["time"].timestamp())
            candles.append(
                {
                    "time": ts,
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                }
            )
            if not pd.isna(row.get("ema_20")):
                ema20.append({"time": ts, "value": float(row["ema_20"])})
            if not pd.isna(row.get("ema_50")):
                ema50.append({"time": ts, "value": float(row["ema_50"])})
            if not pd.isna(row.get("ema_200")):
                ema200.append({"time": ts, "value": float(row["ema_200"])})
            if not pd.isna(row.get("rsi_14")):
                rsi14.append({"time": ts, "value": float(row["rsi_14"])})

        # Entry/Exit/SL/TP overlays from real open/closed DB trades for this symbol
        trades = [t for t in self.journal.get_all_trades() if t.symbol == sym][:20]
        markers = []
        for t in trades:
            if t.entry_price:
                markers.append(
                    {
                        "time": int(t.opened_at_utc.timestamp()),
                        "position": "belowBar" if t.side == "BUY" else "aboveBar",
                        "color": "#10B981" if t.side == "BUY" else "#EF4444",
                        "shape": "arrowUp" if t.side == "BUY" else "arrowDown",
                        "text": f"{t.side} {t.lot_size:.2f}",
                    }
                )
            if t.status == "CLOSED" and t.closed_at_utc and t.exit_price:
                markers.append(
                    {
                        "time": int(t.closed_at_utc.timestamp()),
                        "position": "aboveBar" if t.side == "BUY" else "belowBar",
                        "color": "#38BDF8",
                        "shape": "circle",
                        "text": f"EXIT {t.profit_loss:+.2f}",
                    }
                )

        open_sym_trades = [t for t in trades if t.status == "OPEN"]
        active_lines = []
        for ot in open_sym_trades:
            active_lines.append({"label": f"SL #{ot.position_ticket or ot.id}", "price": ot.current_sl, "color": "#EF4444"})
            active_lines.append({"label": f"TP #{ot.position_ticket or ot.id}", "price": ot.tp, "color": "#10B981"})

        return {
            "symbol": sym,
            "timeframe": timeframe.value,
            "tick": tick.model_dump(mode="json"),
            "candles": candles,
            "overlays": {
                "ema_20": ema20,
                "ema_50": ema50,
                "ema_200": ema200,
                "rsi_14": rsi14,
            },
            "support_resistance": {
                "supports": [z.model_dump(mode="json") for z in sr_rep.supports[:4]],
                "resistances": [z.model_dump(mode="json") for z in sr_rep.resistances[:4]],
                "nearest_support": sr_rep.nearest_support,
                "nearest_resistance": sr_rep.nearest_resistance,
            },
            "smc": {
                "order_blocks": [ob.model_dump(mode="json") for ob in smc_rep.order_blocks],
                "fair_value_gaps": [f.model_dump(mode="json") for f in smc_rep.fair_value_gaps],
                "pdh": smc_rep.pdh,
                "pdl": smc_rep.pdl,
                "pwh": smc_rep.pwh,
                "pwl": smc_rep.pwl,
            },
            "trade_markers": sorted(markers, key=lambda m: m["time"]),
            "active_sl_tp_lines": active_lines,
        }

    def get_market_intelligence(self, symbol: str) -> dict[str, Any]:
        self._require_mt5_connected()
        sym = symbol.upper()
        tick = self.market_data.get_tick(sym)
        dfs = {
            tf: self.market_data.get_ohlc_candles(sym, tf, count=200, completed_only=True)
            for tf in (Timeframe.H4, Timeframe.H1, Timeframe.M15, Timeframe.M5)
        }
        rep = self.intelligence.analyze(
            symbol=sym,
            candles_by_tf=dfs,
            as_of_utc=datetime.now(timezone.utc),
            current_spread_pips=tick.spread_pips,
        )
        return rep.model_dump(mode="json")

    def get_smc_analysis(self, symbol: str, timeframe: Timeframe = Timeframe.H1) -> dict[str, Any]:
        self._require_mt5_connected()
        df = self.market_data.get_ohlc_candles(symbol.upper(), timeframe, count=200, completed_only=True)
        return self.smc.analyze(df, timeframe=timeframe.value).model_dump(mode="json")

    def scan_candlesticks(
        self,
        symbols: Optional[list[str]] = None,
        timeframes: Optional[list[Timeframe]] = None,
    ) -> dict[str, Any]:
        self._require_mt5_connected()
        syms = symbols or self.settings.symbols
        tfs = timeframes or [Timeframe.M15, Timeframe.H1, Timeframe.H4]
        report = self.scanner.scan(symbols=syms, timeframes=tfs, candle_count=160, recent_bars_only=6)
        return {
            "scanned_at_utc": report.scanned_at_utc.isoformat(),
            "symbols": report.symbols,
            "timeframes": report.timeframes,
            "total_signals": report.total_signals,
            "orders_generated": report.orders_generated,
            "errors": report.errors,
            "records": scan_report_to_records(report),
        }

    def evaluate_signals(self, symbol: Optional[str] = None) -> dict[str, Any]:
        self._require_mt5_connected()
        target_symbols = [symbol.upper()] if symbol else self.settings.symbols[:4]
        account = self.account_svc.get_account_snapshot()
        active_strats = [s for s in self._strategies if self._strategy_enabled.get(s.name, True)]
        engine = EntryDecisionEngine(
            intelligence_engine=self.intelligence,
            news_filter=self._news_filter,
            risk_guard=self.risk_guard,
            strategies=active_strats,
            execution_enabled=False,
        )
        decisions = []
        for sym in target_symbols:
            try:
                spec = self.market_data.get_symbol_specification(sym)
                tick = self.market_data.get_tick(sym)
                dfs = {
                    tf: self.market_data.get_ohlc_candles(sym, tf, count=200, completed_only=True)
                    for tf in (Timeframe.H4, Timeframe.H1, Timeframe.M15, Timeframe.M5)
                }
                acct_state = AccountRiskState(
                    account_equity=account.equity,
                    account_balance=account.balance,
                    free_margin=account.free_margin,
                    leverage=account.leverage or 100,
                    day_start_equity=account.balance,
                    peak_equity=max(account.balance, account.equity),
                    terminal_connected=True,
                    trade_allowed=account.trade_allowed,
                    tick_age_seconds=tick.age_seconds,
                    spread_pips=tick.spread_pips,
                )
                dec = engine.decide(
                    symbol=sym,
                    candles_by_tf=dfs,
                    as_of_utc=datetime.now(timezone.utc),
                    spec=spec,
                    bid=tick.bid,
                    ask=tick.ask,
                    spread_pips=tick.spread_pips,
                    account_state=acct_state,
                    news_events=self._calendar_events,
                    calendar_available=self._calendar_available,
                )
                decisions.append(dec.model_dump(mode="json"))
            except Exception as exc:
                decisions.append({"symbol": sym, "action": "NO_TRADE", "rejected_reasons": [str(exc)]})

        return {"evaluated_at_utc": datetime.now(timezone.utc).isoformat(), "decisions": decisions}

    # ------------------------------------------------------------------
    # Strategies, Risk, Positions, Trades, Backtest, Logs, Telegram
    # ------------------------------------------------------------------
    def list_strategies(self) -> list[StrategyRuntimeState]:
        return [
            StrategyRuntimeState(
                strategy_name=s.name,
                enabled=self._strategy_enabled.get(s.name, True),
                primary_timeframe=s.primary_timeframe.value,
                compatible_regimes=[r.value for r in s.compatible_regimes],
                max_spread_pips=s.max_spread_pips,
                min_risk_reward=s.min_risk_reward,
                target_rr=s.target_rr,
                max_holding_minutes=s.max_holding_minutes,
            )
            for s in self._strategies
        ]

    def update_strategy(self, strategy_name: str, enabled: bool) -> list[StrategyRuntimeState]:
        if strategy_name not in self._strategy_enabled:
            raise KeyError(f"Unknown strategy '{strategy_name}'")
        self._strategy_enabled[strategy_name] = enabled
        self.journal.log_audit(
            event_type="STRATEGY_UPDATED",
            message=f"Strategy '{strategy_name}' set enabled={enabled}.",
        )
        return self.list_strategies()

    def get_risk_state(self) -> dict[str, Any]:
        return {
            "settings": self.risk_guard.settings.model_dump(mode="json"),
            "emergency_stop_active": self.risk_guard.emergency_stop_active,
            "emergency_reason": self.risk_guard.emergency_reason,
        }

    def update_risk_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        merged = self.risk_guard.settings.model_dump()
        for k in (
            "risk_per_trade_pct",
            "max_daily_loss_pct",
            "max_total_drawdown_pct",
            "max_simultaneous_trades",
            "max_aggregate_risk_pct",
            "min_risk_reward",
            "max_spread_pips",
            "max_tick_age_seconds",
        ):
            if k in updates and updates[k] is not None:
                merged[k] = updates[k]
        # Invariants stay locked False
        merged.pop("martingale_enabled", None)
        merged.pop("grid_recovery_enabled", None)
        new_risk = RiskSettings(**merged)
        self.settings.risk = new_risk
        self.risk_guard = RiskGuard(new_risk)
        self.journal.log_audit(
            event_type="RISK_SETTINGS_UPDATED",
            message="Updated risk parameters.",
            details=new_risk.model_dump(mode="json"),
        )
        return self.get_risk_state()

    def trigger_emergency_stop(self, reason: str, close_positions: bool = False) -> dict[str, Any]:
        self.risk_guard.trigger_emergency_stop(reason)
        self.journal.log_audit(
            event_type="EMERGENCY_SHUTDOWN",
            severity="CRITICAL",
            message=reason,
            details={"close_positions": close_positions},
        )
        if close_positions and self.connector.check_health().connected:
            for pos in self.positions.get_open_positions(magic=self.settings.magic_number):
                self.executor.close_position(pos.ticket, reason="emergency_stop")
        self.telegram.send_message("EMERGENCY_SHUTDOWN", reason)
        return self.get_risk_state()

    def reset_emergency_stop(self) -> dict[str, Any]:
        self.risk_guard.reset_emergency_stop()
        self.journal.log_audit(event_type="EMERGENCY_STOP_RESET", message="Emergency stop reset by operator.")
        return self.get_risk_state()

    def get_open_positions(self) -> list[dict[str, Any]]:
        if not self.connector.check_health().connected:
            return []
        try:
            pos = self.positions.get_open_positions()
            return [p.model_dump(mode="json") for p in pos]
        except Exception:
            return []

    def close_position_by_ticket(self, ticket: int) -> dict[str, Any]:
        self._require_mt5_connected()
        account = self.account_svc.get_account_snapshot()
        if account.trade_mode != AccountTradeMode.DEMO and not self.settings.live_trading_enabled:
            raise PermissionError("Refusing manual close on non-DEMO account while live trading is disabled.")
        res = self.executor.close_position(ticket=ticket, reason="dashboard_manual_close")
        self.journal.log_audit(
            event_type="MANUAL_POSITION_CLOSE",
            message=f"Manual close ticket={ticket}: success={res.success} ({res.retcode_description})",
        )
        return res.model_dump(mode="json")

    def get_trade_history(self) -> list[dict[str, Any]]:
        trades = self.journal.get_all_trades()
        return [
            {
                "id": t.id,
                "client_order_id": t.client_order_id,
                "symbol": t.symbol,
                "side": t.side,
                "status": t.status,
                "trading_mode": t.trading_mode,
                "position_ticket": t.position_ticket,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "sl": t.current_sl,
                "tp": t.tp,
                "lot_size": t.lot_size,
                "risk_amount": t.risk_amount,
                "profit_loss": t.profit_loss,
                "commission": t.commission,
                "swap": t.swap,
                "slippage_points": t.slippage_points,
                "strategy_name": t.strategy_name,
                "exit_reason": t.exit_reason,
                "opened_at_utc": t.opened_at_utc.isoformat() if t.opened_at_utc else None,
                "closed_at_utc": t.closed_at_utc.isoformat() if t.closed_at_utc else None,
            }
            for t in trades
        ]

    def run_backtest(self, req: BacktestRunRequest) -> BacktestReportEnvelope:
        sym = req.symbol.upper()
        if req.data_source == "MT5_BROKER_HISTORY":
            self._require_mt5_connected()
            spec = self.market_data.get_symbol_specification(sym)
            candles_by_tf = {
                tf: self.market_data.get_ohlc_candles(sym, tf, count=req.bars, completed_only=True)
                for tf in (Timeframe.H4, Timeframe.H1, Timeframe.M15, Timeframe.M5)
            }
            disclaimer = "Historical simulation on MT5 broker OHLC data (past results do not guarantee future returns)."
        elif req.data_source == "SYNTHETIC_VALIDATION_FIXTURE":
            spec = self._synthetic_spec(sym)
            candles_by_tf = self._synthetic_multi_tf_fixture(req.bars)
            disclaimer = "SYNTHETIC VALIDATION FIXTURE ONLY — not real broker history or live trading performance."
        else:
            raise ValueError(f"Unsupported data_source '{req.data_source}'")

        active_strats = [s for s in self._strategies if self._strategy_enabled.get(s.name, True)]
        bt_cfg = BacktestConfig(
            initial_balance=10000.0,
            commission_per_lot_round_turn=req.commission_per_lot,
            slippage_pips=req.slippage_pips,
            default_spread_pips=req.spread_pips,
            warmup_bars=50,
        )
        engine = BacktestEngine(config=bt_cfg, risk_settings=self.risk_guard.settings, strategies=active_strats)
        full = engine.run(sym, candles_by_tf, spec, base_timeframe=req.timeframe)

        wf = WalkForwardValidator(
            backtest_config=bt_cfg,
            risk_settings=self.risk_guard.settings,
            strategies=active_strats,
        )
        wf_rep = wf.evaluate(sym, candles_by_tf, spec, base_timeframe=req.timeframe, in_sample_ratio=req.in_sample_ratio)

        envelope = BacktestReportEnvelope(
            report_id=f"bt-{uuid.uuid4().hex[:8]}",
            created_at_utc=datetime.now(timezone.utc),
            symbol=sym,
            timeframe=req.timeframe.value,
            data_source=req.data_source,
            disclaimer=disclaimer,
            full_metrics=full.metrics.model_dump(mode="json"),
            in_sample_metrics=wf_rep.splits[0].in_sample_metrics.model_dump(mode="json"),
            out_of_sample_metrics=wf_rep.aggregate_oos_metrics.model_dump(mode="json"),
            passed_oos_validation=wf_rep.passed_validation,
            rejection_reasons=wf_rep.rejection_reasons,
            equity_curve=full.equity_curve,
            trades_sample=[t.model_dump(mode="json") for t in full.trades[:50]],
        )
        self._backtest_reports.insert(0, envelope)
        return envelope

    def list_backtest_reports(self) -> list[BacktestReportEnvelope]:
        return list(self._backtest_reports)

    def get_ai_performance(self) -> dict[str, Any]:
        return self.model_registry.get_status_report().model_dump(mode="json")

    def get_system_logs(self, limit: int = 100) -> dict[str, Any]:
        audits = [
            {
                "id": a.id,
                "timestamp_utc": a.timestamp_utc.isoformat(),
                "event_type": a.event_type,
                "severity": a.severity,
                "symbol": a.symbol,
                "client_order_id": a.client_order_id,
                "message": a.message,
                "details_json": a.details_json,
            }
            for a in self.journal.get_audit_logs(limit=limit)
        ]
        log_file = self.settings.logs_dir / "quant_ai.log"
        file_lines: list[str] = []
        if log_file.exists():
            try:
                file_lines = log_file.read_text(encoding="utf-8", errors="ignore").splitlines()[-limit:]
            except Exception:
                pass
        return {"audit_logs": audits, "file_tail": file_lines}

    def get_telegram_settings(self) -> dict[str, Any]:
        return self.telegram.masked_config_view()

    def update_telegram_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        cur = self.telegram.config.model_dump()
        for k in (
            "enabled",
            "chat_id",
            "notify_bot_lifecycle",
            "notify_mt5_disconnect",
            "notify_signals",
            "notify_order_executed",
            "notify_sl_modified",
            "notify_position_closed",
            "notify_daily_report",
            "notify_risk_limit",
            "notify_emergency_shutdown",
        ):
            if k in updates and updates[k] is not None:
                cur[k] = updates[k]
        if updates.get("bot_token"):
            cur["bot_token"] = SecretStr(str(updates["bot_token"]))
        self.telegram = TelegramNotifier(TelegramConfig(**cur))
        self.journal.log_audit(event_type="TELEGRAM_SETTINGS_UPDATED", message="Updated Telegram notification preferences.")
        return self.get_telegram_settings()

    def send_test_telegram(self) -> dict[str, Any]:
        res = self.telegram.send_message("TEST_PING", "QUANT AI dashboard test notification.")
        return res.model_dump(mode="json")

    def get_calendar_state(self) -> dict[str, Any]:
        return {
            "calendar_available": self._calendar_available,
            "policy": self._news_filter.config.model_dump(mode="json"),
            "events": [e.model_dump(mode="json") for e in sorted(self._calendar_events, key=lambda x: x.scheduled_utc)],
        }

    def add_calendar_event(self, payload: dict[str, Any]) -> dict[str, Any]:
        ev = EconomicEvent(
            event_id=payload.get("event_id") or f"ev-{uuid.uuid4().hex[:8]}",
            title=str(payload["title"]),
            currency=str(payload["currency"]).upper(),
            category=EconomicCategory(payload.get("category", "OTHER")),
            impact=EventImpact(payload.get("impact", "HIGH")),
            scheduled_utc=datetime.fromisoformat(str(payload["scheduled_utc"]).replace("Z", "+00:00")),
            source=str(payload.get("source", "operator_calendar")),
        )
        self._calendar_events.append(ev)
        self._calendar_available = True
        self.journal.log_audit("CALENDAR_EVENT_ADDED", f"Added macro event {ev.currency} {ev.title} @ {ev.scheduled_utc.isoformat()}")
        return self.get_calendar_state()

    def delete_calendar_event(self, event_id: str) -> dict[str, Any]:
        self._calendar_events = [e for e in self._calendar_events if e.event_id != event_id]
        return self.get_calendar_state()

    def update_calendar_policy(self, updates: dict[str, Any]) -> dict[str, Any]:
        if "calendar_available" in updates:
            self._calendar_available = bool(updates["calendar_available"])
        cur = self._news_filter.config.model_dump()
        for k in ("pre_event_minutes", "post_event_minutes", "block_medium_impact", "require_calendar_data"):
            if k in updates and updates[k] is not None:
                cur[k] = updates[k]
        self._news_filter = EconomicNewsFilter(NewsFilterConfig(**cur))
        return self.get_calendar_state()

    def get_general_settings(self) -> dict[str, Any]:
        return {
            "trading_mode": self.settings.trading_mode.value,
            "live_trading_enabled": self.settings.live_trading_enabled,
            "symbols": self.settings.symbols,
            "magic_number": self.settings.magic_number,
            "log_level": self.settings.log_level,
            "api_host": self.settings.api_host,
            "api_port": self.settings.api_port,
            "database_backend": "postgresql" if "postgresql" in self.settings.database_url else "sqlite",
        }

    def update_general_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        if "symbols" in updates and updates["symbols"] is not None:
            raw_syms = updates["symbols"]
            if isinstance(raw_syms, str):
                parsed = [s.strip().upper() for s in raw_syms.split(",") if s.strip()]
            else:
                parsed = [str(s).strip().upper() for s in raw_syms if str(s).strip()]
            if not parsed:
                raise ValueError("At least one trading symbol is required.")
            self.settings.symbols = parsed
        if "log_level" in updates and updates["log_level"]:
            self.settings.log_level = str(updates["log_level"]).upper()
        self.journal.log_audit("GENERAL_SETTINGS_UPDATED", f"Updated symbols={self.settings.symbols}")
        return self.get_general_settings()

    @staticmethod
    def _synthetic_spec(symbol: str) -> SymbolSpecification:
        is_jpy = symbol.endswith("JPY")
        return SymbolSpecification(
            symbol=symbol,
            digits=3 if is_jpy else 5,
            point=0.001 if is_jpy else 0.00001,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
            contract_size=100000.0,
            tick_size=0.001 if is_jpy else 0.00001,
            tick_value=1.0,
            tick_value_profit=1.0,
            tick_value_loss=1.0,
            stops_level=20,
            freeze_level=0,
            allowed_filling_modes=[FillingMode.IOC, FillingMode.FOK],
        )

    @staticmethod
    def _synthetic_multi_tf_fixture(m15_bars: int) -> dict[Timeframe, pd.DataFrame]:
        start_dt = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
        rows = []
        p = 1.0900
        t = start_dt
        idx = 0
        while len(rows) < m15_bars:
            wd = t.weekday()
            if wd == 5 or (wd == 4 and t.hour >= 22) or (wd == 6 and t.hour < 21):
                t += timedelta(minutes=15)
                continue
            phase = idx % 24
            body = (0.00024 + 0.00010 * np.sin(idx * 0.7)) if phase < 16 else -(0.00022 + 0.00008 * np.cos(idx * 0.6))
            o = p
            c = o + body
            rows.append(
                {
                    "time": t,
                    "open": round(o, 5),
                    "high": round(max(o, c) + 0.00035, 5),
                    "low": round(min(o, c) - 0.00035, 5),
                    "close": round(c, 5),
                    "tick_volume": 150,
                    "spread": 12,
                    "real_volume": 0,
                }
            )
            p = c
            idx += 1
            t += timedelta(minutes=15)

        df_m15 = pd.DataFrame(rows)

        def _res(df: pd.DataFrame, rule: str) -> pd.DataFrame:
            return (
                df.set_index("time")
                .resample(rule)
                .agg({"open": "first", "high": "max", "low": "min", "close": "last", "tick_volume": "sum", "spread": "mean", "real_volume": "sum"})
                .dropna()
                .reset_index()
            )

        prior_h1 = []
        cp = 1.0900 - 160 * 0.00072
        th1 = start_dt - timedelta(hours=160)
        for k in range(160):
            o = cp
            c = o + 0.00072
            prior_h1.append({"time": th1 + timedelta(hours=k), "open": round(o, 5), "high": round(max(o, c) + 0.0006, 5), "low": round(min(o, c) - 0.0006, 5), "close": round(c, 5), "tick_volume": 600, "spread": 12, "real_volume": 0})
            cp = c
        ph1 = pd.DataFrame(prior_h1)
        h1_full = pd.concat([ph1, _res(df_m15, "1h")], ignore_index=True).drop_duplicates(subset=["time"]).reset_index(drop=True)
        h4_full = pd.concat([_res(ph1, "4h"), _res(df_m15, "4h")], ignore_index=True).drop_duplicates(subset=["time"]).reset_index(drop=True)

        rows_m5 = []
        for _, r in df_m15.iterrows():
            t0 = r["time"]
            o, h, l, c = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])
            m1, m2 = o + (c - o) * 0.35, o + (c - o) * 0.70
            rows_m5.extend([
                {"time": t0, "open": o, "high": max(o, m1) + 0.0001, "low": min(o, m1) - 0.0001, "close": m1, "tick_volume": 50, "spread": 12, "real_volume": 0},
                {"time": t0 + timedelta(minutes=5), "open": m1, "high": h, "low": l, "close": m2, "tick_volume": 50, "spread": 12, "real_volume": 0},
                {"time": t0 + timedelta(minutes=10), "open": m2, "high": max(m2, c) + 0.0001, "low": min(m2, c) - 0.0001, "close": c, "tick_volume": 50, "spread": 12, "real_volume": 0},
            ])

        return {Timeframe.H4: h4_full, Timeframe.H1: h1_full, Timeframe.M15: df_m15, Timeframe.M5: pd.DataFrame(rows_m5)}

