"""
Chronological Walk-Forward ML Training & Validation Pipeline for QUANT AI.

Trains Logistic Regression, Random Forest, XGBoost, and LightGBM strictly on
chronological splits with validation-only Platt probability calibration and
out-of-sample acceptance gates. Never promotes unvalidated models.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from quant_ai.ai.calibration import CalibrationReport, MultiClassPlattCalibrator
from quant_ai.ai.features import FEATURE_COLUMNS, FeatureEngineer
from quant_ai.ai.model_registry import ModelRegistry, RegisteredModelInfo


class TrainingGates(BaseModel):
    min_oos_roc_auc: float = 0.52
    max_oos_brier: float = 0.30
    min_oos_accuracy: float = 0.36


class ModelTrainingOutcome(BaseModel):
    algorithm: str
    oos_accuracy: float
    calibration: CalibrationReport
    walk_forward_fold_accuracies: list[float] = Field(default_factory=list)
    passed_validation: bool
    rejection_reasons: list[str] = Field(default_factory=list)
    artifact_path: Optional[str] = None


class TrainingPipelineReport(BaseModel):
    trained_at_utc: datetime
    sample_count: int
    train_count: int
    val_count: int
    oos_test_count: int
    outcomes: list[ModelTrainingOutcome] = Field(default_factory=list)
    promoted_model_id: Optional[str] = None


class MLTrainingPipeline:
    """Chronological train/val/test & walk-forward trainer with strict OOS gates."""

    def __init__(
        self,
        models_dir: Path,
        gates: Optional[TrainingGates] = None,
    ) -> None:
        self.models_dir = models_dir
        self.gates = gates or TrainingGates()
        self.registry = ModelRegistry(models_dir)
        self._fe = FeatureEngineer()

    def train_and_evaluate(
        self,
        ohlc_df: pd.DataFrame,
        horizon_bars: int = 4,
        atr_move_threshold: float = 0.6,
        promote_best: bool = False,
        version_tag: str = "ml_v1",
    ) -> TrainingPipelineReport:
        feats = self._fe.build_features(ohlc_df)
        X, y = self._fe.build_training_dataset(
            feats, ohlc_df, horizon_bars=horizon_bars, atr_move_threshold=atr_move_threshold
        )
        n = len(X)
        if n < 120:
            raise ValueError(f"Insufficient deduplicated training samples ({n} < 120).")

        # Strict chronological 60% train / 20% val (calibration) / 20% unseen OOS test
        i_tr = int(n * 0.60)
        i_val = int(n * 0.80)

        X_train, y_train = X.iloc[:i_tr], y.iloc[:i_tr]
        X_val, y_val = X.iloc[i_tr:i_val], y.iloc[i_tr:i_val]
        X_test, y_test = X.iloc[i_val:], y.iloc[i_val:]

        candidates = self._build_candidate_estimators()
        outcomes: list[ModelTrainingOutcome] = []
        best_bundle: Optional[tuple[ModelTrainingOutcome, Any, MultiClassPlattCalibrator]] = None

        self.models_dir.mkdir(parents=True, exist_ok=True)

        for alg_name, estimator in candidates.items():
            # Fit strictly on chronological training partition
            est = self._clone_and_fit(estimator, X_train, y_train)
            val_probs = self._aligned_predict_proba(est, X_val)

            calibrator = MultiClassPlattCalibrator(classes=(0, 1, 2))
            calibrator.fit(val_probs, y_val.to_numpy())

            test_raw = self._aligned_predict_proba(est, X_test)
            cal_rep = calibrator.evaluate(test_raw, y_test.to_numpy())
            test_cal = calibrator.predict_proba(test_raw)
            test_preds = np.argmax(test_cal, axis=1)
            oos_acc = float(accuracy_score(y_test.to_numpy(), test_preds))

            wf_accs = self._walk_forward_cv(alg_name, X.iloc[:i_val], y.iloc[:i_val], n_splits=3)

            reasons: list[str] = []
            if cal_rep.roc_auc_ovr < self.gates.min_oos_roc_auc:
                reasons.append(f"OOS ROC-AUC {cal_rep.roc_auc_ovr:.3f} < {self.gates.min_oos_roc_auc:.3f}")
            if cal_rep.brier_score_after > self.gates.max_oos_brier:
                reasons.append(f"OOS Brier {cal_rep.brier_score_after:.4f} > {self.gates.max_oos_brier:.4f}")
            if oos_acc < self.gates.min_oos_accuracy:
                reasons.append(f"OOS accuracy {oos_acc:.3f} < {self.gates.min_oos_accuracy:.3f}")

            passed = len(reasons) == 0
            artifact_path: Optional[str] = None
            if passed:
                fname = self.models_dir / f"{alg_name.lower()}_{version_tag}.joblib"
                joblib.dump(
                    {
                        "algorithm": alg_name,
                        "version": version_tag,
                        "feature_columns": list(FEATURE_COLUMNS),
                        "estimator": est,
                        "calibrator": calibrator,
                    },
                    fname,
                )
                artifact_path = str(fname)

            outcome = ModelTrainingOutcome(
                algorithm=alg_name,
                oos_accuracy=round(oos_acc, 4),
                calibration=cal_rep,
                walk_forward_fold_accuracies=wf_accs,
                passed_validation=passed,
                rejection_reasons=reasons,
                artifact_path=artifact_path,
            )
            outcomes.append(outcome)

            if passed:
                if best_bundle is None or cal_rep.roc_auc_ovr > best_bundle[0].calibration.roc_auc_ovr:
                    best_bundle = (outcome, est, calibrator)

        promoted_id: Optional[str] = None
        for outcome in outcomes:
            is_best = best_bundle is not None and outcome.algorithm == best_bundle[0].algorithm
            model_id = f"{outcome.algorithm.lower()}_{version_tag}"
            should_promote = bool(promote_best and is_best and outcome.passed_validation)
            if should_promote:
                promoted_id = model_id
            self.registry.register_model(
                RegisteredModelInfo(
                    model_id=model_id,
                    model_name=f"QUANT AI {outcome.algorithm}",
                    algorithm=outcome.algorithm,
                    version=version_tag,
                    trained_at_utc=datetime.now(timezone.utc),
                    calibrated=True,
                    calibration_method=outcome.calibration.method,
                    oos_validated=outcome.passed_validation,
                    is_production=should_promote,
                    oos_accuracy=outcome.oos_accuracy,
                    oos_brier_score=outcome.calibration.brier_score_after,
                    oos_roc_auc=outcome.calibration.roc_auc_ovr,
                    feature_count=len(FEATURE_COLUMNS),
                    notes=(
                        f"artifact={outcome.artifact_path}"
                        if outcome.passed_validation
                        else f"Rejected: {'; '.join(outcome.rejection_reasons)}"
                    ),
                )
            )

        return TrainingPipelineReport(
            trained_at_utc=datetime.now(timezone.utc),
            sample_count=n,
            train_count=len(X_train),
            val_count=len(X_val),
            oos_test_count=len(X_test),
            outcomes=outcomes,
            promoted_model_id=promoted_id,
        )

    @staticmethod
    def _build_candidate_estimators() -> dict[str, Any]:
        return {
            "LogisticRegression": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, C=0.5)),
                ]
            ),
            "RandomForest": RandomForestClassifier(
                n_estimators=120,
                max_depth=5,
                min_samples_leaf=8,
                random_state=42,
            ),
            "XGBoost": XGBClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="mlogloss",
                random_state=42,
            ),
            "LightGBM": LGBMClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=10,
                verbose=-1,
                random_state=42,
            ),
        }

    @staticmethod
    def _clone_and_fit(estimator: Any, X: pd.DataFrame, y: pd.Series) -> Any:
        from sklearn.base import clone

        est = clone(estimator)
        if isinstance(est, XGBClassifier):
            # Ensure classes present cleanly even on small subsets
            est.fit(X.to_numpy(dtype=float), y.to_numpy(dtype=int))
        else:
            est.fit(X, y)
        return est

    @staticmethod
    def _aligned_predict_proba(estimator: Any, X: pd.DataFrame) -> np.ndarray:
        raw = estimator.predict_proba(X.to_numpy(dtype=float) if isinstance(estimator, XGBClassifier) else X)
        classes = list(getattr(estimator, "classes_", [0, 1, 2]))
        aligned = np.full((len(X), 3), 1e-6, dtype=float)
        for col_idx, cls in enumerate(classes):
            if int(cls) in (0, 1, 2):
                aligned[:, int(cls)] = raw[:, col_idx]
        aligned /= np.sum(aligned, axis=1, keepdims=True)
        return aligned

    def _walk_forward_cv(
        self,
        alg_name: str,
        X_sub: pd.DataFrame,
        y_sub: pd.Series,
        n_splits: int = 3,
    ) -> list[float]:
        accs: list[float] = []
        n = len(X_sub)
        if n < 60:
            return accs
        fold_size = n // (n_splits + 1)
        template = self._build_candidate_estimators()[alg_name]
        for k in range(1, n_splits + 1):
            tr_end = fold_size * k
            te_end = min(n, tr_end + fold_size)
            X_tr, y_tr = X_sub.iloc[:tr_end], y_sub.iloc[:tr_end]
            X_te, y_te = X_sub.iloc[tr_end:te_end], y_sub.iloc[tr_end:te_end]
            if len(np.unique(y_tr)) < 2 or len(X_te) < 5:
                continue
            est = self._clone_and_fit(template, X_tr, y_tr)
            probs = self._aligned_predict_proba(est, X_te)
            preds = np.argmax(probs, axis=1)
            accs.append(round(float(accuracy_score(y_te.to_numpy(), preds)), 4))
        return accs

