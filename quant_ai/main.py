"""
QUANT AI entry point.

Phase 1 provides configuration validation, structured logging, emergency-stop
guards, and MetaTrader 5 demo connectivity verification.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from quant_ai.analysis import CandlestickScanner, format_scan_table
from quant_ai.config import Timeframe, TradingMode, get_settings
from quant_ai.execution import DemoOrderManager
from quant_ai.logging_config import setup_logging
from quant_ai.mt5.account import AccountService
from quant_ai.mt5.connector import MT5ConnectionError, MT5Connector
from quant_ai.mt5.market_data import MarketDataService
from quant_ai.mt5.positions import PositionService


def check_mt5_demo_connection() -> int:
    """Connect to the local MT5 terminal, verify demo mode, and print diagnostics."""
    settings = get_settings()
    logger = setup_logging(settings.log_level, settings.logs_dir)

    logger.info(
        "Starting QUANT AI MT5 connectivity check (mode=%s)",
        settings.trading_mode.value,
    )
    if settings.trading_mode == TradingMode.LIVE_AUTO:
        logger.warning(
            "LIVE_AUTO mode is enabled. Real capital execution is active!"
        )

    connector = MT5Connector(settings.mt5)
    try:
        health = connector.connect()
        account_svc = AccountService(connector)
        account = account_svc.verify_trading_mode_alignment(
            configured_mode=settings.trading_mode,
            live_trading_enabled=settings.live_trading_enabled,
        )
        market_svc = MarketDataService(connector)
        pos_svc = PositionService(connector)

        symbol_sample = settings.symbols[0]
        spec = market_svc.get_symbol_specification(symbol_sample)
        tick = market_svc.get_tick(symbol_sample)
        open_positions = pos_svc.get_open_positions(magic=settings.magic_number)

        summary = {
            "terminal_connected": health.terminal_connected,
            "trade_allowed": health.trade_allowed,
            "terminal_build": health.terminal_build,
            "account_login": account.login,
            "account_server": account.server,
            "account_mode": account.trade_mode.value,
            "balance": account.balance,
            "equity": account.equity,
            "free_margin": account.free_margin,
            "margin_level": account.margin_level,
            "sample_symbol": spec.symbol,
            "sample_bid": tick.bid,
            "sample_ask": tick.ask,
            "sample_spread_pips": tick.spread_pips,
            "open_positions_count": len(open_positions),
        }
        print(json.dumps(summary, indent=2))
        return 0
    except (MT5ConnectionError, PermissionError, Exception) as exc:
        logger.error("MT5 verification failed: %s", exc)
        return 1
    finally:
        connector.disconnect()


def run_candle_scan() -> int:
    """Connect to MT5 and scan configured Forex pairs/timeframes for candlestick patterns."""
    settings = get_settings()
    logger = setup_logging(settings.log_level, settings.logs_dir)
    connector = MT5Connector(settings.mt5)
    try:
        connector.connect()
        market_svc = MarketDataService(connector)
        scanner = CandlestickScanner(market_svc)
        report = scanner.scan(
            symbols=settings.symbols,
            timeframes=[Timeframe.M5, Timeframe.M15, Timeframe.H1, Timeframe.H4],
            candle_count=200,
            recent_bars_only=5,
        )
        print(format_scan_table(report))
        return 0
    except Exception as exc:
        logger.error("Candlestick scan failed: %s", exc)
        return 1
    finally:
        connector.disconnect()


def run_demo_trading_cycle(loop: bool = False, interval_seconds: int = 60) -> int:
    """Run one cycle (or continuous loop) of DEMO-only MT5 automated trading."""
    settings = get_settings()
    logger = setup_logging(settings.log_level, settings.logs_dir)
    if settings.trading_mode == TradingMode.LIVE_AUTO or settings.live_trading_enabled:
        logger.error("LIVE_AUTO mode is blocked in DEMO-ONLY integration mode.")
        return 1

    connector = MT5Connector(settings.mt5)
    try:
        connector.connect()
        manager = DemoOrderManager(settings=settings, connector=connector)
        while True:
            report = manager.run_cycle()
            print(report.model_dump_json(indent=2))
            if not loop or report.emergency_stop_active:
                break
            time.sleep(max(5, interval_seconds))
        return 0
    except KeyboardInterrupt:
        logger.info("Demo loop interrupted by user.")
        return 0
    except Exception as exc:
        logger.error("Demo trading cycle failed: %s", exc)
        return 1
    finally:
        connector.disconnect()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QUANT AI Forex Trading Platform")
    parser.add_argument(
        "--check-mt5",
        action="store_true",
        help="Connect to MT5 terminal, verify demo account and market data, then exit.",
    )
    parser.add_argument(
        "--scan-candles",
        action="store_true",
        help="Scan all configured Forex pairs and timeframes for candlestick patterns.",
    )
    parser.add_argument(
        "--run-demo-cycle",
        action="store_true",
        help="Run a single automated QUANT AI decision + execution cycle on MT5 DEMO.",
    )
    parser.add_argument(
        "--demo-loop",
        action="store_true",
        help="Run continuous automated QUANT AI DEMO loop (Ctrl+C to stop).",
    )
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=60,
        help="Polling interval in seconds when using --demo-loop.",
    )
    parser.add_argument(
        "--serve-api",
        action="store_true",
        help="Launch FastAPI backend + WebSocket + built React dashboard server.",
    )
    parser.add_argument(
        "--run-24x7",
        action="store_true",
        help="Launch FastAPI dashboard with MT5 auto-reconnect and continuous DEMO trading loop.",
    )
    parser.add_argument(
        "--auto-connect-mt5",
        action="store_true",
        help="Automatically connect/reconnect MT5 when running --serve-api.",
    )
    parser.add_argument(
        "--with-demo-loop",
        action="store_true",
        help="Run autonomous DEMO execution loop inside --serve-api.",
    )
    args = parser.parse_args(argv)

    if args.serve_api or args.run_24x7:
        import uvicorn

        if args.run_24x7 or args.auto_connect_mt5:
            os.environ["QUANT_AI_AUTO_CONNECT_MT5"] = "true"
        if args.run_24x7 or args.with_demo_loop:
            os.environ["QUANT_AI_AUTO_DEMO_LOOP"] = "true"
            os.environ["QUANT_AI_DEMO_LOOP_INTERVAL_SECONDS"] = str(max(15, args.interval_seconds))

        settings = get_settings()
        setup_logging(settings.log_level, settings.logs_dir)
        uvicorn.run(
            "quant_ai.backend.api:app",
            host=settings.api_host,
            port=settings.api_port,
            reload=False,
        )
        return 0

    if args.check_mt5:
        return check_mt5_demo_connection()
    if args.scan_candles:
        return run_candle_scan()
    if args.run_demo_cycle:
        return run_demo_trading_cycle(loop=False)
    if args.demo_loop:
        return run_demo_trading_cycle(loop=True, interval_seconds=args.interval_seconds)

    settings = get_settings()
    logger = setup_logging(settings.log_level, settings.logs_dir)
    logger.info(
        "QUANT AI initialized in %s mode for symbols=%s",
        settings.trading_mode.value,
        settings.symbols,
    )
    print(
        f"QUANT AI v0.1.0 ready (mode={settings.trading_mode.value}). "
        "Run with --check-mt5 to verify MetaTrader 5 demo connectivity."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

