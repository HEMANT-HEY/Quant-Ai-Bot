"""Automated tests for AI Feature Engineering, Calibration, ML Training, Hybrid Inference & Monte Carlo."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quant_ai.ai import (
    FEATURE_COLUMNS,
    FeatureEngineer,
    HybridAIPredictor,
    MLTrainingPipeline,
    ModelRegistry,
    RegisteredModelInfo,
    TrainingGates,
)
from quant_ai.analysis import MarketIntelligenceEngine
from quant_ai.backend import QuantAIService, create_app
from quant_ai.backtesting import MonteCarloAnalyzer, ParameterSensitivityAnalyzer
from quant_ai.config import AppSettings, Timeframe, TradingMode
from quant_ai.risk import AccountRiskState
from quant_ai.strategies import EntryDecisionEngine
from quant_ai.tests.test_strategies_backtest import _build_multi_tf_trend_data, _eurusd_spec


def _make_ml_ohlc(n: int = 360) -> pd.DataFrame:
    t0 = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    rng = np.random.default_rng(7)
    rows = []
    p = 1.1000
    for i in range(n):
        # Alternating regime cycles with moderate noise so all 3 classes (SELL, NO_TRADE, BUY) appear
        cyc = 0.0011 * np.sin(i * 0.28)
        noise = float(rng.normal(0.0, 0.00045))
        o = p
        c = max(0.8, o + cyc + noise)
        h = max(o, c) + float(abs(rng.normal(0.0003, 0.0001)))
        l = min(o, c) - float(abs(rng.normal(0.0003, 0.0001)))
        rows.append(
            {
                "time": t0 + timedelta(hours=i),
                "open": round(o, 5),
                "high": round(h, 5),
                "low": round(l, 5),
                "close": round(c, 5),
                "tick_volume": 120 + (i % 40),
                "spread": 12,
                "real_volume": 0,
            }
        )
        p = c
    return pd.DataFrame(rows)


def test_feature_engineering_is_strictly_causal():
    df = _make_ml_ohlc(150)
    fe = FeatureEngineer()
    f_prefix = fe.build_features(df.iloc[:100])

    mutated = df.copy()
    mutated.loc[100:, ["open", "high", "low", "close"]] *= 1.5
    f_mutated = fe.build_features(mutated)

    for col in FEATURE_COLUMNS:
        v1 = float(f_prefix.iloc[99][col])
        v2 = float(f_mutated.iloc[99][col])
        assert v1 == pytest.approx(v2, rel=1e-9), f"Look-ahead leak in feature {col}"


def test_ml_training_calibration_and_hybrid_inference(tmp_path):
    df = _make_ml_ohlc(380)
    models_dir = tmp_path / "models"
    pipeline = MLTrainingPipeline(
        models_dir=models_dir,
        gates=TrainingGates(min_oos_roc_auc=0.45, max_oos_brier=0.40, min_oos_accuracy=0.25),
    )
    report = pipeline.train_and_evaluate(df, horizon_bars=4, atr_move_threshold=0.5, promote_best=True)

    assert report.sample_count >= 120
    assert report.train_count + report.val_count + report.oos_test_count == report.sample_count
    assert {o.algorithm for o in report.outcomes} == {
        "LogisticRegression",
        "RandomForest",
        "XGBoost",
        "LightGBM",
    }
    assert any(o.passed_validation for o in report.outcomes)
    assert report.promoted_model_id is not None

    # Registry blocks unvalidated / uncalibrated promotion
    reg = ModelRegistry(models_dir)
    with pytest.raises(ValueError, match="unvalidated or uncalibrated"):
        reg.register_model(
            RegisteredModelInfo(
                model_id="bad_model",
                model_name="Unvalidated",
                algorithm="XGBoost",
                version="v0",
                trained_at_utc=datetime.now(timezone.utc),
                calibrated=False,
                oos_validated=False,
                is_production=True,
            )
        )

    # Hybrid prediction with promoted calibrated model
    data = _build_multi_tf_trend_data(datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc), m15_bars=260, bullish=True)
    as_of = data[Timeframe.M15]["time"].iloc[-1].to_pydatetime() + timedelta(minutes=15)
    last_close = float(data[Timeframe.M15]["close"].iloc[-1])
    intel = MarketIntelligenceEngine().analyze("EURUSD", data, as_of_utc=as_of, current_spread_pips=1.1)
    dec = EntryDecisionEngine().decide(
        symbol="EURUSD",
        candles_by_tf=data,
        as_of_utc=as_of,
        spec=_eurusd_spec(),
        bid=last_close,
        ask=last_close + 0.00011,
        spread_pips=1.1,
        account_state=AccountRiskState(
            account_equity=10000.0,
            account_balance=10000.0,
            free_margin=10000.0,
            day_start_equity=10000.0,
            peak_equity=10000.0,
        ),
        precomputed_intelligence=intel,
    )

    predictor = HybridAIPredictor(models_dir=models_dir, min_calibrated_probability=0.30)
    pred = predictor.predict(data[Timeframe.M15], intel, dec, spread_pips=1.1)
    assert pred.is_probability_calibrated is True
    assert pred.estimated_probability is not None
    assert 0.0 <= pred.estimated_probability <= 1.0


def test_monte_carlo_and_parameter_sensitivity():
    mc = MonteCarloAnalyzer(seed=123)
    positive_trades = [45.0, -25.0, 52.0, 38.0, -25.0, 48.0, 40.0, -24.0, 55.0, 42.0]
    rep = mc.simulate(positive_trades, initial_balance=10000.0, n_simulations=500)
    assert rep.simulations == 500
    assert rep.p50_final_equity > 10000.0
    assert rep.robust is True

    losing_trades = [-25.0, -26.0, 10.0, -25.0, -24.0, -25.0]
    bad_rep = mc.simulate(losing_trades, initial_balance=10000.0, n_simulations=300)
    assert bad_rep.robust is False

    sens = ParameterSensitivityAnalyzer.evaluate(
        "atr_multiplier",
        [1.2, 1.4, 1.6, 1.8],
        lambda v: (150.0 - abs(v - 1.5) * 40.0, 1.8, 1.5),
    )
    assert sens.stable is True
    assert sens.profitable_fraction == 1.0


def test_calendar_and_settings_api_and_alembic_upgrade(tmp_path):
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import inspect
    from quant_ai.config import BASE_DIR
    from quant_ai.database import create_db_engine

    db_file = tmp_path / "alembic_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    alembic_cfg = Config(str(BASE_DIR / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(BASE_DIR / "database" / "migrations"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    engine = create_db_engine(db_url)
    tables = set(inspect(engine).get_table_names())
    assert {"market_snapshots", "trade_decisions", "trades", "audit_logs", "alembic_version"}.issubset(tables)

    settings = AppSettings(
        trading_mode=TradingMode.DEMO_AUTO,
        database_url=db_url,
    )
    svc = QuantAIService(settings=settings, mt5_backend=None)
    client = TestClient(create_app(svc))

    # Economic calendar routes
    ev_resp = client.post(
        "/api/calendar/events",
        json={
            "title": "US CPI",
            "currency": "USD",
            "category": "CPI",
            "impact": "HIGH",
            "scheduled_utc": "2026-12-05T13:30:00Z",
        },
    )
    assert ev_resp.status_code == 200
    events = ev_resp.json()["events"]
    assert len(events) == 1
    ev_id = events[0]["event_id"]

    del_resp = client.delete(f"/api/calendar/events/{ev_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["events"] == []

    # General settings routes
    upd = client.put("/api/settings", json={"symbols": "EURUSD, GBPUSD", "log_level": "DEBUG"})
    assert upd.status_code == 200
    assert upd.json()["symbols"] == ["EURUSD", "GBPUSD"]
    assert upd.json()["live_trading_enabled"] is False

