"""Synchronizes local database trade records with live MT5 open positions."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from quant_ai.database.repository import TradeJournalRepository
from quant_ai.mt5.models import OrderSide
from quant_ai.mt5.positions import LocalTradeRecord, PositionService, ReconciliationReport


logger = logging.getLogger("quant_ai.execution.reconciliation")


class TradeReconciler:
    """Reconciles TradeJournalRepository open records with live MT5 positions."""

    def __init__(
        self,
        positions: PositionService,
        journal: TradeJournalRepository,
        magic_number: int = 20261205,
    ) -> None:
        self._positions = positions
        self._journal = journal
        self._magic = magic_number

    def sync(self) -> ReconciliationReport:
        open_records = self._journal.get_open_trades()
        local_items = [
            LocalTradeRecord(
                client_order_id=rec.client_order_id,
                position_ticket=rec.position_ticket,
                symbol=rec.symbol,
                side=OrderSide(rec.side),
                volume=rec.remaining_lots,
                sl=rec.current_sl,
                tp=rec.tp,
                magic=rec.magic_number,
            )
            for rec in open_records
        ]

        report = self._positions.reconcile(local_items, magic=self._magic)

        # Mark trades missing in MT5 as closed externally (e.g. broker SL/TP hit)
        for missing in report.missing_in_mt5:
            logger.info(
                "Position ticket=%s (%s) no longer open in MT5; marking CLOSED in journal.",
                missing.position_ticket,
                missing.symbol,
            )
            rec = self._journal.get_trade_by_client_id(missing.client_order_id)
            if rec is not None:
                self._journal.mark_trade_closed(
                    client_order_id=rec.client_order_id,
                    exit_price=rec.exit_price,
                    profit_loss=rec.profit_loss,
                    exit_reason="broker_closed_or_sl_tp",
                    closed_at_utc=datetime.now(timezone.utc),
                )
                self._journal.log_audit(
                    event_type="RECONCILE_EXTERNAL_CLOSE",
                    message=f"Marked {rec.symbol} ticket={rec.position_ticket} closed during MT5 sync.",
                    symbol=rec.symbol,
                    client_order_id=rec.client_order_id,
                )

        # Sync SL/TP/volume drift on matched positions
        for mismatch in report.mismatched_positions:
            cid = str(mismatch["client_order_id"])
            diffs = mismatch["diffs"]
            new_sl = diffs["sl"][1] if "sl" in diffs else None  # type: ignore[index]
            new_tp = diffs["tp"][1] if "tp" in diffs else None  # type: ignore[index]
            new_vol = diffs["volume"][1] if "volume" in diffs else None  # type: ignore[index]
            self._journal.update_trade_sl_tp(
                client_order_id=cid,
                new_sl=float(new_sl) if new_sl is not None else None,
                new_tp=float(new_tp) if new_tp is not None else None,
                remaining_lots=float(new_vol) if new_vol is not None else None,
            )
            self._journal.log_audit(
                event_type="RECONCILE_DRIFT_SYNC",
                message=f"Synchronized local trade {cid} with live MT5 state.",
                client_order_id=cid,
                details={"diffs": diffs},
            )

        for untracked in report.untracked_in_local:
            logger.warning(
                "Untracked MT5 position found: ticket=%s %s %s %.2f lots",
                untracked.ticket,
                untracked.symbol,
                untracked.side.value,
                untracked.volume,
            )
            self._journal.log_audit(
                event_type="RECONCILE_UNTRACKED_POSITION",
                severity="WARNING",
                symbol=untracked.symbol,
                message=f"Found untracked MT5 position ticket={untracked.ticket}.",
                details=untracked.model_dump(mode="json"),
            )

        return report

