"""AI Market Regime Helper combining deterministic rules with optional calibrated ML."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from quant_ai.analysis.regime import MarketRegime, MarketRegimeClassifier, RegimeClassification


class AIRegimePredictor:
    """Wraps deterministic MarketRegimeClassifier with optional ML confidence context."""

    def __init__(self, classifier: Optional[MarketRegimeClassifier] = None) -> None:
        self._classifier = classifier or MarketRegimeClassifier()

    def predict_regime(self, df: pd.DataFrame, timeframe: str = "H1") -> RegimeClassification:
        return self._classifier.classify(df, timeframe=timeframe)

    @staticmethod
    def regime_is_favorable_for_trend(regime: MarketRegime) -> bool:
        return regime in (
            MarketRegime.STRONG_BULLISH,
            MarketRegime.WEAK_BULLISH,
            MarketRegime.STRONG_BEARISH,
            MarketRegime.WEAK_BEARISH,
        )

