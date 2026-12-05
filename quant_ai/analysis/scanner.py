"""Multi-pair, multi-timeframe Candlestick Pattern Scanner for QUANT AI."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable, Optional, Protocol

import pandas as pd
from pydantic import BaseModel, Field

from quant_ai.analysis.candle_models import CandlestickConfig, CandlestickPatternSignal
from quant_ai.analysis.candles import CandlestickEngine
from quant_ai.config import Timeframe


class OHLCDataProvider(Protocol):
    """Protocol satisfied by MarketDataService and offline/synthetic candle providers."""

    def get_ohlc_candles(
        self,
        symbol: str,
        timeframe: Timeframe,
        count: int = 500,
        completed_only: bool = True,
    ) -> pd.DataFrame: ...


class ScanReport(BaseModel):
    """Structured output from scanning configured pairs and timeframes."""

    scanned_at_utc: datetime
    symbols: list[str]
    timeframes: list[str]
    candles_per_series: int
    total_signals: int
    signals: list[CandlestickPatternSignal] = Field(default_factory=list)
    errors: dict[str, str] = Field(default_factory=dict)
    orders_generated: int = Field(default=0, frozen=True)


class CandlestickScanner:
    """
    Scans configured Forex pairs and timeframes for candlestick patterns.

    Strictly analytical: produces pattern diagnostics with timestamps, prices,
    strength, and confirmation status without generating trading orders.
    """

    def __init__(
        self,
        data_provider: OHLCDataProvider,
        config: Optional[CandlestickConfig] = None,
    ) -> None:
        self._provider = data_provider
        self._engine = CandlestickEngine(config=config)

    def scan(
        self,
        symbols: Iterable[str],
        timeframes: Iterable[Timeframe],
        candle_count: int = 200,
        recent_bars_only: Optional[int] = None,
        min_strength: float = 0.0,
    ) -> ScanReport:
        """
        Scan every (symbol, timeframe) pair using completed candles only.

        `recent_bars_only`: if set (e.g. 5), keeps only patterns whose `bar_index`
        is within the last N completed candles of that series.
        """
        sym_list = [s.strip().upper() for s in symbols if s.strip()]
        tf_list = list(timeframes)
        all_signals: list[CandlestickPatternSignal] = []
        errors: dict[str, str] = {}

        for symbol in sym_list:
            for tf in tf_list:
                key = f"{symbol}:{tf.value}"
                try:
                    df = self._provider.get_ohlc_candles(
                        symbol=symbol,
                        timeframe=tf,
                        count=candle_count,
                        completed_only=True,
                    )
                    detected = self._engine.detect_patterns(
                        df=df,
                        symbol=symbol,
                        timeframe=tf.value,
                        completed_only=True,
                    )
                    if recent_bars_only is not None and len(df) > 0:
                        cutoff_idx = max(0, len(df) - recent_bars_only)
                        detected = [s for s in detected if s.bar_index >= cutoff_idx]

                    if min_strength > 0.0:
                        detected = [s for s in detected if s.strength_score >= min_strength]

                    all_signals.extend(detected)
                except Exception as exc:
                    errors[key] = str(exc)

        all_signals.sort(key=lambda s: (s.timestamp, s.symbol, s.timeframe, -s.strength_score), reverse=True)

        return ScanReport(
            scanned_at_utc=datetime.now(timezone.utc),
            symbols=sym_list,
            timeframes=[tf.value for tf in tf_list],
            candles_per_series=candle_count,
            total_signals=len(all_signals),
            signals=all_signals,
            errors=errors,
        )


def format_scan_table(report: ScanReport, max_rows: int = 50) -> str:
    """Format a ScanReport into an aligned table for CLI/log inspection."""
    header = (
        f"QUANT AI Candlestick Scanner | Pairs={len(report.symbols)} | "
        f"TFs={','.join(report.timeframes)} | Signals={report.total_signals} | "
        f"OrdersGenerated={report.orders_generated}"
    )
    if not report.signals:
        err_note = f"\nErrors: {report.errors}" if report.errors else ""
        return f"{header}\nNo patterns detected.{err_note}"

    cols = (
        f"{'Timestamp (UTC)':<20} | {'Pair':<7} | {'TF':<4} | {'Pattern':<20} | "
        f"{'Dir':<7} | {'Open':>9} | {'High':>9} | {'Low':>9} | {'Close':>9} | "
        f"{'Str':>6} | {'Confirm':<11}"
    )
    sep = "-" * len(cols)
    lines = [header, sep, cols, sep]

    for sig in report.signals[:max_rows]:
        ts_str = sig.timestamp.strftime("%Y-%m-%d %H:%M")
        m = sig.metrics
        lines.append(
            f"{ts_str:<20} | {sig.symbol:<7} | {sig.timeframe:<4} | "
            f"{sig.pattern_name:<20} | {sig.direction.value:<7} | "
            f"{m.open:>9.5f} | {m.high:>9.5f} | {m.low:>9.5f} | {m.close:>9.5f} | "
            f"{sig.strength_score:>6.1f} | {sig.confirmation_status.value:<11}"
        )

    if len(report.signals) > max_rows:
        lines.append(f"... ({len(report.signals) - max_rows} more patterns omitted)")
    if report.errors:
        lines.append(f"Errors: {report.errors}")
    return "\n".join(lines)


def scan_report_to_records(report: ScanReport) -> list[dict[str, object]]:
    """Serialize ScanReport signals into flat dictionaries for API/UI tables."""
    records: list[dict[str, object]] = []
    for sig in report.signals:
        records.append(
            {
                "timestamp": sig.timestamp.isoformat(),
                "symbol": sig.symbol,
                "timeframe": sig.timeframe,
                "pattern_name": sig.pattern_name,
                "arity": sig.arity.value,
                "direction": sig.direction.value,
                "open": sig.metrics.open,
                "high": sig.metrics.high,
                "low": sig.metrics.low,
                "close": sig.metrics.close,
                "body_ratio": round(sig.metrics.body_ratio, 4),
                "upper_wick_ratio": round(sig.metrics.upper_wick_ratio, 4),
                "lower_wick_ratio": round(sig.metrics.lower_wick_ratio, 4),
                "preceding_trend": sig.preceding_trend.value,
                "sr_context": sig.sr_context.value,
                "strength_score": sig.strength_score,
                "confirmation_status": sig.confirmation_status.value,
                "confirmation_price": sig.confirmation_price,
                "confirmation_rule": sig.confirmation_rule,
                "standalone_order_allowed": sig.standalone_order_allowed,
            }
        )
    return records

