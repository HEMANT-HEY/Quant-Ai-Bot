"""Optional Telegram Bot API notifications for QUANT AI (never sends secrets/passwords)."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import httpx
from pydantic import BaseModel, Field, SecretStr

from quant_ai.logging_config import redact_secrets


logger = logging.getLogger("quant_ai.notifications.telegram")


class TelegramConfig(BaseModel):
    enabled: bool = False
    bot_token: Optional[SecretStr] = None
    chat_id: str = ""
    notify_bot_lifecycle: bool = True
    notify_mt5_disconnect: bool = True
    notify_signals: bool = True
    notify_order_executed: bool = True
    notify_sl_modified: bool = True
    notify_position_closed: bool = True
    notify_daily_report: bool = True
    notify_risk_limit: bool = True
    notify_emergency_shutdown: bool = True


class NotificationResult(BaseModel):
    sent: bool
    event_type: str
    message: str
    error: Optional[str] = None
    sent_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TelegramNotifier:
    """Async/sync Telegram Bot API sender with secret redaction."""

    def __init__(self, config: Optional[TelegramConfig] = None) -> None:
        self.config = config or TelegramConfig()

    def is_configured(self) -> bool:
        return bool(
            self.config.enabled
            and self.config.bot_token is not None
            and self.config.bot_token.get_secret_value().strip()
            and self.config.chat_id.strip()
        )

    def send_message(self, event_type: str, text: str) -> NotificationResult:
        safe_text = redact_secrets(text)
        if not self.is_configured():
            return NotificationResult(
                sent=False,
                event_type=event_type,
                message=safe_text,
                error="Telegram notifications disabled or missing bot_token/chat_id.",
            )

        assert self.config.bot_token is not None
        token = self.config.bot_token.get_secret_value().strip()
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = {
            "chat_id": self.config.chat_id.strip(),
            "text": f"[QUANT AI | {event_type}]\n{safe_text}",
            "disable_web_page_preview": True,
        }
        try:
            with httpx.Client(timeout=8.0) as client:
                resp = client.post(url, json=payload)
            if resp.status_code == 200:
                return NotificationResult(sent=True, event_type=event_type, message=safe_text)
            err = redact_secrets(f"HTTP {resp.status_code}: {resp.text[:200]}")
            logger.warning("Telegram send failed (%s): %s", event_type, err)
            return NotificationResult(sent=False, event_type=event_type, message=safe_text, error=err)
        except Exception as exc:
            err = redact_secrets(str(exc))
            logger.warning("Telegram exception (%s): %s", event_type, err)
            return NotificationResult(sent=False, event_type=event_type, message=safe_text, error=err)

    def masked_config_view(self) -> dict[str, object]:
        has_token = bool(self.config.bot_token and self.config.bot_token.get_secret_value().strip())
        return {
            "enabled": self.config.enabled,
            "bot_token_configured": has_token,
            "chat_id": self.config.chat_id,
            "notify_bot_lifecycle": self.config.notify_bot_lifecycle,
            "notify_mt5_disconnect": self.config.notify_mt5_disconnect,
            "notify_signals": self.config.notify_signals,
            "notify_order_executed": self.config.notify_order_executed,
            "notify_sl_modified": self.config.notify_sl_modified,
            "notify_position_closed": self.config.notify_position_closed,
            "notify_daily_report": self.config.notify_daily_report,
            "notify_risk_limit": self.config.notify_risk_limit,
            "notify_emergency_shutdown": self.config.notify_emergency_shutdown,
        }

