"""Hybrid AI Predictor combining deterministic rules with OOS-calibrated ML inference."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from quant_ai.ai.features import FEATURE_COLUMNS, FeatureEngineer
from quant_ai.ai.model_registry import ModelRegistry
from quant_ai.ai.train import MLTrainingPipeline
from quant_ai.analysis.market_intelligence import MarketIntelligenceReport
from quant_ai.strategies.base_strategy import DecisionAction, TradeDecision


class HybridPredictionOutput(BaseModel):
    candidate: DecisionAction
    estimated_probability: Optional[float] = None
    is_probability_calibrated: bool = False
    model_version: str
    market_regime: str
    supporting_features: dict[str, float] = Field(default_factory=dict)
    rejection_reasons: list[str] = Field(default_factory=list)


class HybridAIPredictor:
    """
    Combines rule-based `TradeDecision` with an independently OOS-validated
    and calibrated ML classifier when one is promoted in `ModelRegistry`.
    """

    def __init__(
        self,
        models_dir: Path,
        min_calibrated_probability: float = 0.52,
    ) -> None:
        self.models_dir = models_dir
        self.min_prob = min_calibrated_probability
        self.registry = ModelRegistry(models_dir)
        self._fe = FeatureEngineer()
        self._loaded_bundle: Optional[dict] = None
        self._loaded_version: Optional[str] = None

    def _load_production_model(self) -> Optional[tuple[dict, str]]:
        status = self.registry.get_status_report()
        if not status.ml_inference_active:
            return None
        prod = next((m for m in status.models if m.is_production and m.oos_validated and m.calibrated), None)
        if prod is None:
            return None

        if self._loaded_bundle is not None and self._loaded_version == prod.version:
            return self._loaded_bundle, prod.version

        candidate_path = self.models_dir / f"{prod.algorithm.lower()}_{prod.version}.joblib"
        if not candidate_path.exists():
            return None
        self._loaded_bundle = joblib.load(candidate_path)
        self._loaded_version = prod.version
        return self._loaded_bundle, prod.version

    def predict(
        self,
        ohlc_df: pd.DataFrame,
        intelligence: MarketIntelligenceReport,
        rule_decision: TradeDecision,
        spread_pips: float = 1.2,
    ) -> HybridPredictionOutput:
        feats = self._fe.build_features(ohlc_df, default_spread_pips=spread_pips)
        last_row = feats.iloc[-1]
        supporting = {
            k: round(float(last_row[k]), 5)
            for k in ("ret_4", "rsi_14", "adx", "di_spread", "ema20_dist_atr", "vol_percentile")
            if not pd.isna(last_row.get(k))
        }

        loaded = self._load_production_model()
        if loaded is None:
            return HybridPredictionOutput(
                candidate=rule_decision.action,
                estimated_probability=None,
                is_probability_calibrated=False,
                model_version="deterministic_rules_v1",
                market_regime=intelligence.market_regime.value,
                supporting_features=supporting,
                rejection_reasons=list(rule_decision.rejected_reasons),
            )

        bundle, version = loaded
        X_last = feats.iloc[[-1]][list(FEATURE_COLUMNS)]
        if X_last.isna().any(axis=None):
            return HybridPredictionOutput(
                candidate=DecisionAction.NO_TRADE,
                estimated_probability=None,
                is_probability_calibrated=False,
                model_version=version,
                market_regime=intelligence.market_regime.value,
                supporting_features=supporting,
                rejection_reasons=["Incomplete warmup features for ML inference."],
            )

        raw_probs = MLTrainingPipeline._aligned_predict_proba(bundle["estimator"], X_last)
        cal_probs = bundle["calibrator"].predict_proba(raw_probs)[0]
        p_sell, p_notrade, p_buy = float(cal_probs[0]), float(cal_probs[1]), float(cal_probs[2])

        rejections = list(rule_decision.rejected_reasons)
        candidate = rule_decision.action
        est_prob: Optional[float] = None

        if rule_decision.action == DecisionAction.BUY:
            est_prob = round(p_buy, 4)
            if p_buy < self.min_prob or p_sell > p_buy:
                candidate = DecisionAction.NO_TRADE
                rejections.append(
                    f"Calibrated ML rejected BUY (p_buy={p_buy:.2f} < {self.min_prob:.2f}, p_sell={p_sell:.2f})."
                )
        elif rule_decision.action == DecisionAction.SELL:
            est_prob = round(p_sell, 4)
            if p_sell < self.min_prob or p_buy > p_sell:
                candidate = DecisionAction.NO_TRADE
                rejections.append(
                    f"Calibrated ML rejected SELL (p_sell={p_sell:.2f} < {self.min_prob:.2f}, p_buy={p_buy:.2f})."
                )
        else:
            est_prob = round(p_notrade, 4)

        return HybridPredictionOutput(
            candidate=candidate,
            estimated_probability=est_prob,
            is_probability_calibrated=True,
            model_version=version,
            market_regime=intelligence.market_regime.value,
            supporting_features=supporting,
            rejection_reasons=list(dict.fromkeys(rejections)),
        )

