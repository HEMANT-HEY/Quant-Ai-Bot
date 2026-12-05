"""Initial QUANT AI schema: market_snapshots, trade_decisions, trades, audit_logs.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-05
"""

from alembic import op
import sqlalchemy as sa


revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "market_snapshots",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("symbol", sa.String(length=20), nullable=False),
        sa.Column("captured_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("bid", sa.Float(), nullable=False),
        sa.Column("ask", sa.Float(), nullable=False),
        sa.Column("spread_pips", sa.Float(), nullable=False),
        sa.Column("market_direction", sa.String(length=20), nullable=False),
        sa.Column("market_regime", sa.String(length=32), nullable=False),
        sa.Column("trend_strength", sa.Float(), nullable=False),
        sa.Column("session_name", sa.String(length=32), nullable=False),
        sa.Column("should_trade", sa.Boolean(), nullable=False),
        sa.Column("no_trade_reasons_json", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_market_snapshots_symbol", "market_snapshots", ["symbol"])
    op.create_index("ix_market_snapshots_captured_at_utc", "market_snapshots", ["captured_at_utc"])

    op.create_table(
        "trade_decisions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("symbol", sa.String(length=20), nullable=False),
        sa.Column("decided_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("action", sa.String(length=16), nullable=False),
        sa.Column("selected_strategy", sa.String(length=64), nullable=True),
        sa.Column("entry_price", sa.Float(), nullable=True),
        sa.Column("sl_price", sa.Float(), nullable=True),
        sa.Column("tp_price", sa.Float(), nullable=True),
        sa.Column("risk_reward", sa.Float(), nullable=True),
        sa.Column("lot_size", sa.Float(), nullable=False),
        sa.Column("risk_amount", sa.Float(), nullable=False),
        sa.Column("model_version", sa.String(length=32), nullable=False),
        sa.Column("strategy_version", sa.String(length=32), nullable=False),
        sa.Column("accepted_reasons_json", sa.Text(), nullable=False),
        sa.Column("rejected_reasons_json", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_trade_decisions_symbol", "trade_decisions", ["symbol"])
    op.create_index("ix_trade_decisions_action", "trade_decisions", ["action"])

    op.create_table(
        "trades",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("client_order_id", sa.String(length=64), nullable=False),
        sa.Column("symbol", sa.String(length=20), nullable=False),
        sa.Column("side", sa.String(length=8), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("trading_mode", sa.String(length=24), nullable=False),
        sa.Column("magic_number", sa.Integer(), nullable=False),
        sa.Column("order_ticket", sa.Integer(), nullable=True),
        sa.Column("deal_ticket", sa.Integer(), nullable=True),
        sa.Column("position_ticket", sa.Integer(), nullable=True),
        sa.Column("requested_price", sa.Float(), nullable=True),
        sa.Column("entry_price", sa.Float(), nullable=True),
        sa.Column("exit_price", sa.Float(), nullable=True),
        sa.Column("initial_sl", sa.Float(), nullable=False),
        sa.Column("current_sl", sa.Float(), nullable=False),
        sa.Column("tp", sa.Float(), nullable=False),
        sa.Column("lot_size", sa.Float(), nullable=False),
        sa.Column("remaining_lots", sa.Float(), nullable=False),
        sa.Column("risk_amount", sa.Float(), nullable=False),
        sa.Column("risk_pct", sa.Float(), nullable=False),
        sa.Column("profit_loss", sa.Float(), nullable=False),
        sa.Column("commission", sa.Float(), nullable=False),
        sa.Column("swap", sa.Float(), nullable=False),
        sa.Column("slippage_points", sa.Float(), nullable=True),
        sa.Column("execution_retcode", sa.Integer(), nullable=True),
        sa.Column("execution_result", sa.String(length=255), nullable=False),
        sa.Column("strategy_name", sa.String(length=64), nullable=False),
        sa.Column("strategy_version", sa.String(length=32), nullable=False),
        sa.Column("model_version", sa.String(length=32), nullable=False),
        sa.Column("partial_taken", sa.Boolean(), nullable=False),
        sa.Column("exit_reason", sa.String(length=128), nullable=True),
        sa.Column("opened_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("closed_at_utc", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("client_order_id"),
    )
    op.create_index("ix_trades_symbol", "trades", ["symbol"])
    op.create_index("ix_trades_status", "trades", ["status"])
    op.create_index("ix_trades_position_ticket", "trades", ["position_ticket"])

    op.create_table(
        "audit_logs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("timestamp_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("event_type", sa.String(length=48), nullable=False),
        sa.Column("severity", sa.String(length=16), nullable=False),
        sa.Column("symbol", sa.String(length=20), nullable=True),
        sa.Column("client_order_id", sa.String(length=64), nullable=True),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("details_json", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_audit_logs_event_type", "audit_logs", ["event_type"])


def downgrade() -> None:
    op.drop_table("audit_logs")
    op.drop_table("trades")
    op.drop_table("trade_decisions")
    op.drop_table("market_snapshots")

