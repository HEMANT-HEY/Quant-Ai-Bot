"""
Central configuration management for QUANT AI.

All sensitive credentials (MT5 password, Telegram token, database URLs) are loaded
from environment variables / .env and never hardcoded or emitted to logs.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import List, Optional

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent


class TradingMode(str, Enum):
    """Supported execution modes. DEMO_AUTO is the default safe mode."""

    BACKTEST = "BACKTEST"
    SIGNAL_ONLY = "SIGNAL_ONLY"
    DEMO_AUTO = "DEMO_AUTO"
    LIVE_AUTO = "LIVE_AUTO"


class Timeframe(str, Enum):
    """Supported MT5 analysis timeframes."""

    M1 = "M1"
    M5 = "M5"
    M15 = "M15"
    M30 = "M30"
    H1 = "H1"
    H4 = "H4"
    D1 = "D1"
    W1 = "W1"


class MT5Settings(BaseSettings):
    """MetaTrader 5 terminal & broker credentials loaded from environment."""

    model_config = SettingsConfigDict(
        env_prefix="MT5_",
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    terminal_path: Optional[str] = Field(
        default=None,
        description="Optional path to MetaTrader 5 terminal64.exe",
    )
    login: Optional[int] = Field(
        default=None,
        description="MT5 account login number",
    )
    password: Optional[SecretStr] = Field(
        default=None,
        description="MT5 account password (kept secret)",
    )
    server: Optional[str] = Field(
        default=None,
        description="Broker server name (e.g. MetaQuotes-Demo)",
    )
    timeout_ms: int = Field(default=60000, ge=5000, le=300000)
    portable: bool = Field(default=False)

    @field_validator("login", mode="before")
    @classmethod
    def _empty_login_to_none(cls, v):
        if v == "" or v is None:
            return None
        return int(v)

    @field_validator("terminal_path", "server", mode="before")
    @classmethod
    def _empty_str_to_none(cls, v):
        if isinstance(v, str) and not v.strip():
            return None
        return v

    def has_credentials(self) -> bool:
        return bool(self.login and self.password and self.server)


class RiskSettings(BaseSettings):
    """Conservative risk management settings. Martingale/grid are permanently disabled."""

    model_config = SettingsConfigDict(
        env_prefix="QUANT_AI_",
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    risk_per_trade_pct: float = Field(default=0.25, gt=0.0, le=2.0)
    max_daily_loss_pct: float = Field(default=1.0, gt=0.0, le=10.0)
    max_total_drawdown_pct: float = Field(default=5.0, gt=0.0, le=25.0)
    max_simultaneous_trades: int = Field(default=2, ge=1, le=20)
    max_aggregate_risk_pct: float = Field(default=0.50, gt=0.0, le=5.0)
    min_risk_reward: float = Field(default=1.5, ge=1.0, le=10.0)
    max_spread_pips: float = Field(default=2.5, gt=0.0, le=20.0)
    max_tick_age_seconds: int = Field(default=10, ge=1, le=300)

    # Hardcoded safety invariants (never enable loss-recovery gambling)
    martingale_enabled: bool = Field(default=False, frozen=True)
    grid_recovery_enabled: bool = Field(default=False, frozen=True)

    @model_validator(mode="after")
    def _validate_risk_hierarchy(self) -> "RiskSettings":
        if self.max_aggregate_risk_pct < self.risk_per_trade_pct:
            raise ValueError(
                "max_aggregate_risk_pct must be >= risk_per_trade_pct"
            )
        if self.max_daily_loss_pct > self.max_total_drawdown_pct:
            raise ValueError(
                "max_daily_loss_pct must not exceed max_total_drawdown_pct"
            )
        return self


class AppSettings(BaseSettings):
    """Top-level QUANT AI application configuration."""

    model_config = SettingsConfigDict(
        env_prefix="QUANT_AI_",
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    trading_mode: TradingMode = Field(default=TradingMode.DEMO_AUTO)
    live_trading_enabled: bool = Field(default=False)
    live_trading_confirmation: str = Field(default="")

    symbols: List[str] = Field(
        default_factory=lambda: [
            "EURUSD",
            "GBPUSD",
            "USDJPY",
            "USDCHF",
            "USDCAD",
            "AUDUSD",
            "NZDUSD",
        ]
    )
    magic_number: int = Field(default=20261205, ge=1)

    database_url: str = Field(default=f"sqlite:///{(BASE_DIR / 'data' / 'quant_ai.db').as_posix()}")
    redis_url: Optional[str] = Field(default=None)

    log_level: str = Field(default="INFO")
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, ge=1, le=65535)
    auto_connect_mt5: bool = Field(default=False)
    auto_demo_loop: bool = Field(default=False)
    demo_loop_interval_seconds: int = Field(default=60, ge=15, le=3600)

    # Nested settings
    mt5: MT5Settings = Field(default_factory=MT5Settings)
    risk: RiskSettings = Field(default_factory=RiskSettings)

    @field_validator("symbols", mode="before")
    @classmethod
    def _parse_symbols(cls, v):
        if isinstance(v, str):
            return [s.strip().upper() for s in v.split(",") if s.strip()]
        return [str(s).strip().upper() for s in v]

    @model_validator(mode="after")
    def _validate_live_mode_safety(self) -> "AppSettings":
        if self.trading_mode == TradingMode.LIVE_AUTO:
            if not self.live_trading_enabled:
                raise ValueError(
                    "LIVE_AUTO mode is blocked: QUANT_AI_LIVE_TRADING_ENABLED must be true."
                )
            if self.live_trading_confirmation.strip() != "I_UNDERSTAND_LIVE_TRADING_RISK":
                raise ValueError(
                    "LIVE_AUTO mode is blocked: explicit confirmation string "
                    "'I_UNDERSTAND_LIVE_TRADING_RISK' is required."
                )
        return self

    @property
    def logs_dir(self) -> Path:
        return BASE_DIR / "logs"

    @property
    def models_dir(self) -> Path:
        return BASE_DIR / "models"

    @property
    def data_dir(self) -> Path:
        return BASE_DIR / "data"


def get_settings() -> AppSettings:
    """Create and validate an AppSettings instance from environment variables."""
    return AppSettings()

