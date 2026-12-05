"""AI Model Registry & honest out-of-sample performance tracking for QUANT AI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class RegisteredModelInfo(BaseModel):
    model_id: str
    model_name: str
    algorithm: str
    version: str
    trained_at_utc: datetime
    calibrated: bool = False
    calibration_method: Optional[str] = None
    oos_validated: bool = False
    is_production: bool = False
    oos_accuracy: Optional[float] = None
    oos_brier_score: Optional[float] = None
    oos_roc_auc: Optional[float] = None
    feature_count: int = 0
    notes: str = ""


class AIStatusReport(BaseModel):
    status: str
    active_model_version: str
    ml_inference_active: bool
    models: list[RegisteredModelInfo] = Field(default_factory=list)
    supported_algorithms: list[str] = Field(
        default_factory=lambda: [
            "LogisticRegression",
            "RandomForest",
            "XGBoost",
            "LightGBM",
        ]
    )
    governance_note: str


class ModelRegistry:
    """
    Manages validated ML model metadata on disk without fabricating metrics.
    Unvalidated models are never auto-promoted to production.
    """

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self.manifest_path = models_dir / "registry.json"

    def list_models(self) -> list[RegisteredModelInfo]:
        if not self.manifest_path.exists():
            return []
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            return [RegisteredModelInfo(**item) for item in raw]
        except Exception:
            return []

    def register_model(self, model: RegisteredModelInfo) -> RegisteredModelInfo:
        if model.is_production and not (model.oos_validated and model.calibrated):
            raise ValueError(
                "Cannot promote unvalidated or uncalibrated model to production."
            )
        self.models_dir.mkdir(parents=True, exist_ok=True)
        existing = [m for m in self.list_models() if m.model_id != model.model_id]
        existing.append(model)
        self.manifest_path.write_text(
            json.dumps([m.model_dump(mode="json") for m in existing], indent=2),
            encoding="utf-8",
        )
        return model

    def get_status_report(self) -> AIStatusReport:
        models = self.list_models()
        prod = next((m for m in models if m.is_production and m.oos_validated), None)
        if prod is None:
            return AIStatusReport(
                status="RULES_ENGINE_ACTIVE_NO_TRAINED_ML",
                active_model_version="deterministic_rules_v1",
                ml_inference_active=False,
                models=models,
                governance_note=(
                    "No independently out-of-sample validated ML model is currently deployed. "
                    "System operates transparently on deterministic rule-based strategies."
                ),
            )
        return AIStatusReport(
            status="HYBRID_AI_ACTIVE",
            active_model_version=prod.version,
            ml_inference_active=True,
            models=models,
            governance_note=(
                f"Hybrid AI active with OOS-validated & calibrated model {prod.model_name} ({prod.version})."
            ),
        )

