"""AI and machine learning engine package."""

from quant_ai.ai.calibration import CalibrationReport, MultiClassPlattCalibrator, expected_calibration_error
from quant_ai.ai.features import FEATURE_COLUMNS, FeatureEngineer
from quant_ai.ai.model_registry import AIStatusReport, ModelRegistry, RegisteredModelInfo
from quant_ai.ai.prediction import HybridAIPredictor, HybridPredictionOutput
from quant_ai.ai.regime import AIRegimePredictor
from quant_ai.ai.train import (
    MLTrainingPipeline,
    ModelTrainingOutcome,
    TrainingGates,
    TrainingPipelineReport,
)

__all__ = [
    "AIRegimePredictor",
    "AIStatusReport",
    "CalibrationReport",
    "FEATURE_COLUMNS",
    "FeatureEngineer",
    "HybridAIPredictor",
    "HybridPredictionOutput",
    "MLTrainingPipeline",
    "ModelRegistry",
    "ModelTrainingOutcome",
    "MultiClassPlattCalibrator",
    "RegisteredModelInfo",
    "TrainingGates",
    "TrainingPipelineReport",
    "expected_calibration_error",
]

