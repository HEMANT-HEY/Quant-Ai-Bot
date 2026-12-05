"""Out-of-sample probability calibration and calibration error evaluation."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


class CalibrationReport(BaseModel):
    method: str
    brier_score_before: float
    brier_score_after: float
    log_loss_after: float
    roc_auc_ovr: float
    ece: float


def expected_calibration_error(y_true_bin: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_bin)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(y_true_bin[mask]))
        conf = float(np.mean(y_prob[mask]))
        ece += (np.sum(mask) / n) * abs(acc - conf)
    return round(float(ece), 5)


class MultiClassPlattCalibrator:
    """
    Fits post-hoc Platt scaling (one-vs-rest logistic calibration) strictly on
    held-out validation probabilities, then normalizes calibrated class probabilities.
    """

    def __init__(self, classes: tuple[int, ...] = (0, 1, 2)) -> None:
        self.classes = classes
        self._calibrators: dict[int, LogisticRegression] = {}
        self._constant_probs: dict[int, float] = {}
        self.fitted = False

    def fit(self, raw_probs: np.ndarray, y_val: np.ndarray) -> "MultiClassPlattCalibrator":
        eps = 1e-6
        self._calibrators.clear()
        self._constant_probs.clear()

        for idx, cls in enumerate(self.classes):
            y_bin = (y_val == cls).astype(int)
            p_clipped = np.clip(raw_probs[:, idx], eps, 1.0 - eps)
            logits = np.log(p_clipped / (1.0 - p_clipped)).reshape(-1, 1)
            if len(np.unique(y_bin)) < 2:
                self._constant_probs[cls] = float(np.mean(y_bin))
                continue
            lr = LogisticRegression(C=1.0, max_iter=500)
            lr.fit(logits, y_bin)
            self._calibrators[cls] = lr

        self.fitted = True
        return self

    def predict_proba(self, raw_probs: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Calibrator must be fitted on validation data first.")
        eps = 1e-6
        n = raw_probs.shape[0]
        cal = np.zeros((n, len(self.classes)), dtype=float)
        for idx, cls in enumerate(self.classes):
            if cls in self._constant_probs:
                cal[:, idx] = self._constant_probs[cls]
            else:
                p_clipped = np.clip(raw_probs[:, idx], eps, 1.0 - eps)
                logits = np.log(p_clipped / (1.0 - p_clipped)).reshape(-1, 1)
                cal[:, idx] = self._calibrators[cls].predict_proba(logits)[:, 1]

        row_sums = np.sum(cal, axis=1, keepdims=True)
        row_sums = np.where(row_sums > 1e-12, row_sums, 1.0)
        return cal / row_sums

    def evaluate(
        self,
        raw_probs: np.ndarray,
        y_test: np.ndarray,
    ) -> CalibrationReport:
        cal_probs = self.predict_proba(raw_probs)

        # Multi-class Brier score average across classes
        brier_before = float(
            np.mean([brier_score_loss((y_test == c).astype(int), raw_probs[:, i]) for i, c in enumerate(self.classes)])
        )
        brier_after = float(
            np.mean([brier_score_loss((y_test == c).astype(int), cal_probs[:, i]) for i, c in enumerate(self.classes)])
        )
        cal_safe = np.clip(cal_probs, 1e-6, 1.0)
        cal_safe = cal_safe / np.sum(cal_safe, axis=1, keepdims=True)
        ll = float(log_loss(y_test, cal_safe, labels=list(self.classes)))

        try:
            auc = float(roc_auc_score(y_test, cal_probs, multi_class="ovr", labels=list(self.classes)))
        except ValueError:
            auc = 0.5

        top_pred = np.argmax(cal_probs, axis=1)
        top_conf = np.max(cal_probs, axis=1)
        correct_bin = (np.array([self.classes[i] for i in top_pred]) == y_test).astype(float)
        ece = expected_calibration_error(correct_bin, top_conf)

        return CalibrationReport(
            method="platt_sigmoid_ovr",
            brier_score_before=round(brier_before, 5),
            brier_score_after=round(brier_after, 5),
            log_loss_after=round(ll, 5),
            roc_auc_ovr=round(auc, 4),
            ece=ece,
        )

