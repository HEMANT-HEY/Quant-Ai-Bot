"""
Complete mathematical Candlestick Pattern Recognition Engine for QUANT AI.

Implements all 39 single-, two-, and three-candle patterns with:
- Causal body/wick/range ratio rules
- Causal preceding trend & support/resistance context (no future lookahead)
- Explicit confirmation rules & non-repainting confirmation status
- Quantitative strength scoring (0-100)
- Same-bar overlap deduplication (preserving historical immutability)
- Strict safeguard: candlestick patterns never generate standalone trade orders
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import pandas as pd

from quant_ai.analysis.candle_context import (
    compute_candle_metrics_df,
    detect_causal_sr_context,
    infer_preceding_trend,
    row_to_metrics,
)
from quant_ai.analysis.candle_models import (
    CandleMetrics,
    CandlestickConfig,
    CandlestickPatternSignal,
    ConfirmationStatus,
    PatternArity,
    PatternDirection,
    SRContext,
    TrendContext,
)


ALL_PATTERN_NAMES: tuple[str, ...] = (
    # Single-candle (13)
    "Doji",
    "Dragonfly Doji",
    "Gravestone Doji",
    "Long-Legged Doji",
    "Hammer",
    "Inverted Hammer",
    "Hanging Man",
    "Shooting Star",
    "Bullish Marubozu",
    "Bearish Marubozu",
    "Bullish Pin Bar",
    "Bearish Pin Bar",
    "Spinning Top",
    # Two-candle (14)
    "Bullish Engulfing",
    "Bearish Engulfing",
    "Bullish Harami",
    "Bearish Harami",
    "Piercing Line",
    "Dark Cloud Cover",
    "Tweezer Top",
    "Tweezer Bottom",
    "Bullish Kicker",
    "Bearish Kicker",
    "Inside Bar",
    "Outside Bar",
    "Matching Low",
    "Matching High",
    # Three-candle / multi-candle (12)
    "Morning Star",
    "Evening Star",
    "Morning Doji Star",
    "Evening Doji Star",
    "Three White Soldiers",
    "Three Black Crows",
    "Three Inside Up",
    "Three Inside Down",
    "Three Outside Up",
    "Three Outside Down",
    "Abandoned Baby",
    "Three Line Strike",
)

# Same-bar specificity: key subsumes values when both detect on the exact same bar_index.
# Never removes patterns from earlier bar_index values, preserving strict non-repainting.
SAME_BAR_SUBSUMPTIONS: dict[str, tuple[str, ...]] = {
    "Dragonfly Doji": ("Doji",),
    "Gravestone Doji": ("Doji",),
    "Long-Legged Doji": ("Doji",),
    "Hammer": ("Bullish Pin Bar",),
    "Shooting Star": ("Bearish Pin Bar",),
    "Bullish Engulfing": ("Outside Bar",),
    "Bearish Engulfing": ("Outside Bar",),
    "Bullish Harami": ("Inside Bar",),
    "Bearish Harami": ("Inside Bar",),
    "Morning Doji Star": ("Morning Star",),
    "Evening Doji Star": ("Evening Star",),
    "Abandoned Baby": ("Morning Doji Star", "Evening Doji Star", "Morning Star", "Evening Star"),
}


@dataclass
class _CandidateMatch:
    pattern_name: str
    arity: PatternArity
    direction: PatternDirection
    start_idx: int
    end_idx: int
    geometry_score: float
    confirmation_rule: str
    confirmation_price: Optional[float]
    confirm_fn: Callable[[pd.DataFrame, int], ConfirmationStatus]
    explanation: str


def _is_valid_candle(row: pd.Series, cfg: CandlestickConfig) -> bool:
    rng = float(row["candle_range"])
    if rng <= 1e-12:
        return False
    atr = float(row["atr"])
    if cfg.min_range_atr_ratio > 0 and atr > 1e-12:
        if rng < cfg.min_range_atr_ratio * atr:
            return False
    return True


def _c_mid(row: pd.Series) -> float:
    return 0.5 * (float(row["open"]) + float(row["close"]))


def _body_top(row: pd.Series) -> float:
    return max(float(row["open"]), float(row["close"]))


def _body_bottom(row: pd.Series) -> float:
    return min(float(row["open"]), float(row["close"]))


def _confirm_close_above(level: float, require_bullish: bool = False) -> Callable[[pd.DataFrame, int], ConfirmationStatus]:
    def _fn(next_df: pd.DataFrame, invalidation_low_idx: int) -> ConfirmationStatus:
        for _, bar in next_df.iterrows():
            c = float(bar["close"])
            o = float(bar["open"])
            if c > level and (not require_bullish or c > o):
                return ConfirmationStatus.CONFIRMED
        return ConfirmationStatus.PENDING

    return _fn


def _confirm_close_below(level: float, require_bearish: bool = False) -> Callable[[pd.DataFrame, int], ConfirmationStatus]:
    def _fn(next_df: pd.DataFrame, invalidation_high_idx: int) -> ConfirmationStatus:
        for _, bar in next_df.iterrows():
            c = float(bar["close"])
            o = float(bar["open"])
            if c < level and (not require_bearish or c < o):
                return ConfirmationStatus.CONFIRMED
        return ConfirmationStatus.PENDING

    return _fn


def _confirm_directional_with_invalidation(
    direction: PatternDirection,
    confirm_level: float,
    invalidate_level: float,
    require_candle_color: bool = False,
) -> Callable[[pd.DataFrame, int], ConfirmationStatus]:
    def _fn(next_df: pd.DataFrame, _: int) -> ConfirmationStatus:
        for _, bar in next_df.iterrows():
            c = float(bar["close"])
            o = float(bar["open"])
            if direction == PatternDirection.BULLISH:
                if c < invalidate_level:
                    return ConfirmationStatus.INVALIDATED
                if c > confirm_level and (not require_candle_color or c > o):
                    return ConfirmationStatus.CONFIRMED
            elif direction == PatternDirection.BEARISH:
                if c > invalidate_level:
                    return ConfirmationStatus.INVALIDATED
                if c < confirm_level and (not require_candle_color or c < o):
                    return ConfirmationStatus.CONFIRMED
        return ConfirmationStatus.PENDING

    return _fn


def _confirm_breakout_either_side(high_level: float, low_level: float) -> Callable[[pd.DataFrame, int], ConfirmationStatus]:
    def _fn(next_df: pd.DataFrame, _: int) -> ConfirmationStatus:
        for _, bar in next_df.iterrows():
            c = float(bar["close"])
            if c > high_level or c < low_level:
                return ConfirmationStatus.CONFIRMED
        return ConfirmationStatus.PENDING

    return _fn


class CandlestickEngine:
    """
    Objective, non-repainting candlestick pattern detector covering all 39
    single-, two-, and three-candle patterns with causal context & confirmation.
    """

    def __init__(self, config: Optional[CandlestickConfig] = None) -> None:
        self.config = config or CandlestickConfig()

    def detect_patterns(
        self,
        df: pd.DataFrame,
        symbol: str = "UNKNOWN",
        timeframe: str = "H1",
        completed_only: bool = True,
        pattern_filter: Optional[set[str]] = None,
        start_bar_index: int = 0,
    ) -> list[CandlestickPatternSignal]:
        """
        Scan an OHLC DataFrame and return detected patterns in chronological order.

        If `completed_only=True` and `len(df) >= 2`, the caller is expected to pass
        completed candles (or if the last row is marked forming via `is_forming=True`,
        it is excluded automatically to prevent repainting).
        `start_bar_index`: optional causal lower bound for bars to evaluate (prior bars
        are still used for ATR, trend, and S/R context).
        """
        if df is None or len(df) == 0:
            return []

        work = df.copy().reset_index(drop=True)
        if completed_only and "is_forming" in work.columns:
            work = work[~work["is_forming"].astype(bool)].reset_index(drop=True)
        if len(work) == 0:
            return []

        metrics_df = compute_candle_metrics_df(work, atr_period=self.config.atr_period)
        signals: list[CandlestickPatternSignal] = []

        loop_start = max(0, start_bar_index)
        for i in range(loop_start, len(metrics_df)):
            if not _is_valid_candle(metrics_df.iloc[i], self.config):
                continue

            candidates: list[_CandidateMatch] = []

            # Preceding trend per pattern arity (strictly causal)
            trend_1 = infer_preceding_trend(
                metrics_df, i, self.config.trend_lookback, self.config.trend_min_atr_move
            )
            candidates.extend(self._detect_single(metrics_df, i, trend_1))

            if i >= 1 and _is_valid_candle(metrics_df.iloc[i - 1], self.config):
                trend_2 = infer_preceding_trend(
                    metrics_df, i - 1, self.config.trend_lookback, self.config.trend_min_atr_move
                )
                candidates.extend(self._detect_two_candle(metrics_df, i, trend_2))

            if (
                i >= 2
                and _is_valid_candle(metrics_df.iloc[i - 1], self.config)
                and _is_valid_candle(metrics_df.iloc[i - 2], self.config)
            ):
                trend_3 = infer_preceding_trend(
                    metrics_df, i - 2, self.config.trend_lookback, self.config.trend_min_atr_move
                )
                candidates.extend(self._detect_three_candle(metrics_df, i, trend_3))

            if pattern_filter is not None:
                candidates = [c for c in candidates if c.pattern_name in pattern_filter]

            if self.config.deduplicate_overlapping and len(candidates) > 1:
                candidates = self._deduplicate_same_bar(candidates)

            row_i = metrics_df.iloc[i]
            candle_metrics = row_to_metrics(row_i)
            ts = row_i["time"].to_pydatetime()

            for cand in candidates:
                preceding_trend = infer_preceding_trend(
                    metrics_df,
                    cand.start_idx,
                    self.config.trend_lookback,
                    self.config.trend_min_atr_move,
                )
                sr_ctx, nearest_sup, nearest_res = detect_causal_sr_context(
                    metrics_df,
                    pattern_start_idx=cand.start_idx,
                    pattern_end_idx_inclusive=cand.end_idx,
                    lookback=self.config.sr_lookback,
                    pivot_left=self.config.sr_pivot_left,
                    pivot_right=self.config.sr_pivot_right,
                    tolerance_atr=self.config.sr_tolerance_atr,
                )

                conf_status, conf_time = self._evaluate_confirmation(metrics_df, i, cand)
                strength = self._compute_strength_score(
                    cand.geometry_score,
                    cand.direction,
                    preceding_trend,
                    sr_ctx,
                    float(row_i["candle_range"]),
                    float(row_i["atr"]),
                )

                signals.append(
                    CandlestickPatternSignal(
                        symbol=symbol,
                        timeframe=timeframe,
                        pattern_name=cand.pattern_name,
                        arity=cand.arity,
                        direction=cand.direction,
                        timestamp=ts,
                        bar_index=i,
                        metrics=candle_metrics,
                        preceding_trend=preceding_trend,
                        sr_context=sr_ctx,
                        nearest_support=nearest_sup,
                        nearest_resistance=nearest_res,
                        confirmation_rule=cand.confirmation_rule,
                        confirmation_price=cand.confirmation_price,
                        confirmation_status=conf_status,
                        confirmed_at=conf_time,
                        strength_score=strength,
                        explanation=(
                            f"{cand.explanation} | trend={preceding_trend.value} | "
                            f"sr={sr_ctx.value} | status={conf_status.value}"
                        ),
                    )
                )

        return signals

    # ------------------------------------------------------------------
    # Single-Candle Patterns (13)
    # ------------------------------------------------------------------
    def _detect_single(
        self, df: pd.DataFrame, i: int, trend: TrendContext
    ) -> list[_CandidateMatch]:
        cfg = self.config
        r = df.iloc[i]
        o, h, l, c = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])
        rng = float(r["candle_range"])
        body = float(r["body_size"])
        uw = float(r["upper_wick"])
        lw = float(r["lower_wick"])
        br = float(r["body_ratio"])
        uwr = float(r["upper_wick_ratio"])
        lwr = float(r["lower_wick_ratio"])

        matches: list[_CandidateMatch] = []

        # 1. Doji & Doji variants (2, 3, 4)
        if br <= cfg.doji_body_ratio:
            base_geo = min(1.0, (cfg.doji_body_ratio - br) / cfg.doji_body_ratio * 0.4 + 0.6)
            matches.append(
                _CandidateMatch(
                    pattern_name="Doji",
                    arity=PatternArity.SINGLE,
                    direction=PatternDirection.NEUTRAL,
                    start_idx=i,
                    end_idx=i,
                    geometry_score=base_geo,
                    confirmation_rule=f"Next completed candle closes above {h:.5f} or below {l:.5f}",
                    confirmation_price=None,
                    confirm_fn=_confirm_breakout_either_side(h, l),
                    explanation=f"Doji (body_ratio={br:.2f})",
                )
            )

            if lwr >= cfg.dragonfly_lower_min_ratio and uwr <= cfg.dragonfly_upper_max_ratio:
                matches.append(
                    _CandidateMatch(
                        pattern_name="Dragonfly Doji",
                        arity=PatternArity.SINGLE,
                        direction=PatternDirection.BULLISH,
                        start_idx=i,
                        end_idx=i,
                        geometry_score=min(1.0, 0.5 + 0.5 * lwr),
                        confirmation_rule=f"Next bullish close above {h:.5f}",
                        confirmation_price=h,
                        confirm_fn=_confirm_directional_with_invalidation(
                            PatternDirection.BULLISH, h, l, require_candle_color=True
                        ),
                        explanation=f"Dragonfly Doji (body_ratio={br:.2f}, lower_wick_ratio={lwr:.2f})",
                    )
                )

            if uwr >= cfg.gravestone_upper_min_ratio and lwr <= cfg.gravestone_lower_max_ratio:
                matches.append(
                    _CandidateMatch(
                        pattern_name="Gravestone Doji",
                        arity=PatternArity.SINGLE,
                        direction=PatternDirection.BEARISH,
                        start_idx=i,
                        end_idx=i,
                        geometry_score=min(1.0, 0.5 + 0.5 * uwr),
                        confirmation_rule=f"Next bearish close below {l:.5f}",
                        confirmation_price=l,
                        confirm_fn=_confirm_directional_with_invalidation(
                            PatternDirection.BEARISH, l, h, require_candle_color=True
                        ),
                        explanation=f"Gravestone Doji (body_ratio={br:.2f}, upper_wick_ratio={uwr:.2f})",
                    )
                )

            if uwr >= cfg.long_legged_wick_min_ratio and lwr >= cfg.long_legged_wick_min_ratio:
                matches.append(
                    _CandidateMatch(
                        pattern_name="Long-Legged Doji",
                        arity=PatternArity.SINGLE,
                        direction=PatternDirection.NEUTRAL,
                        start_idx=i,
                        end_idx=i,
                        geometry_score=min(1.0, 0.5 + 0.5 * min(uwr, lwr) * 1.1),
                        confirmation_rule=f"Next close outside [{l:.5f}, {h:.5f}]",
                        confirmation_price=None,
                        confirm_fn=_confirm_breakout_either_side(h, l),
                        explanation=f"Long-Legged Doji (upper_ratio={uwr:.2f}, lower_ratio={lwr:.2f})",
                    )
                )

        # 5 & 7. Hammer (Downtrend) vs Hanging Man (Uptrend)
        if (
            0.0 < br <= cfg.hammer_max_body_ratio
            and lw >= cfg.hammer_wick_body_mult * body
            and lwr >= cfg.hammer_main_wick_min_ratio
            and uwr <= cfg.hammer_opp_wick_max_ratio
        ):
            geo = min(1.0, 0.55 + 0.45 * lwr)
            if trend == TrendContext.DOWNTREND:
                matches.append(
                    _CandidateMatch(
                        pattern_name="Hammer",
                        arity=PatternArity.SINGLE,
                        direction=PatternDirection.BULLISH,
                        start_idx=i,
                        end_idx=i,
                        geometry_score=geo,
                        confirmation_rule=f"Next candle closes bullish above {h:.5f}",
                        confirmation_price=h,
                        confirm_fn=_confirm_directional_with_invalidation(
                            PatternDirection.BULLISH, h, l, require_candle_color=True
                        ),
                        explanation=f"Hammer after downtrend (body={br:.2f}, lower_wick={lwr:.2f})",
                    )
                )
            elif trend == TrendContext.UPTREND:
                matches.append(
                    _CandidateMatch(
                        pattern_name="Hanging Man",
                        arity=PatternArity.SINGLE,
                        direction=PatternDirection.BEARISH,
                        start_idx=i,
                        end_idx=i,
                        geometry_score=geo,
                        confirmation_rule=f"Next candle closes bearish below {_body_bottom(r):.5f}",
                        confirmation_price=_body_bottom(r),
                        confirm_fn=_confirm_directional_with_invalidation(
                            PatternDirection.BEARISH, _body_bottom(r), h, require_candle_color=True
                        ),
                        explanation=f"Hanging Man after uptrend (body={br:.2f}, lower_wick={lwr:.2f})",
                    )
                )

        # 6 & 8. Inverted Hammer (Downtrend) vs Shooting Star (Uptrend)
        if (
            0.0 < br <= cfg.hammer_max_body_ratio
            and uw >= cfg.hammer_wick_body_mult * body
            and uwr >= cfg.hammer_main_wick_min_ratio
            and lwr <= cfg.hammer_opp_wick_max_ratio
        ):
            geo = min(1.0, 0.55 + 0.45 * uwr)
            if trend == TrendContext.DOWNTREND:
                matches.append(
                    _CandidateMatch(
                        pattern_name="Inverted Hammer",
                        arity=PatternArity.SINGLE,
                        direction=PatternDirection.BULLISH,
                        start_idx=i,
                        end_idx=i,
                        geometry_score=geo,
                        confirmation_rule=f"Next candle closes bullish above {_body_top(r):.5f}",
                        confirmation_price=_body_top(r),
                        confirm_fn=_confirm_directional_with_invalidation(
                            PatternDirection.BULLISH, _body_top(r), l, require_candle_color=True
                        ),
                        explanation=f"Inverted Hammer after downtrend (body={br:.2f}, upper_wick={uwr:.2f})",
                    )
                )
            elif trend == TrendContext.UPTREND:
                matches.append(
                    _CandidateMatch(
                        pattern_name="Shooting Star",
                        arity=PatternArity.SINGLE,
                        direction=PatternDirection.BEARISH,
                        start_idx=i,
                        end_idx=i,
                        geometry_score=geo,
                        confirmation_rule=f"Next candle closes bearish below {l:.5f}",
                        confirmation_price=l,
                        confirm_fn=_confirm_directional_with_invalidation(
                            PatternDirection.BEARISH, l, h, require_candle_color=True
                        ),
                        explanation=f"Shooting Star after uptrend (body={br:.2f}, upper_wick={uwr:.2f})",
                    )
                )

        # 9 & 10. Bullish / Bearish Marubozu
        if br >= cfg.marubozu_min_body_ratio and uwr <= cfg.marubozu_max_wick_ratio and lwr <= cfg.marubozu_max_wick_ratio:
            if c > o:
                matches.append(
                    _CandidateMatch(
                        pattern_name="Bullish Marubozu",
                        arity=PatternArity.SINGLE,
                        direction=PatternDirection.BULLISH,
                        start_idx=i,
                        end_idx=i,
                        geometry_score=min(1.0, br),
                        confirmation_rule=f"Next candle closes bullish above {c:.5f}",
                        confirmation_price=c,
                        confirm_fn=_confirm_directional_with_invalidation(
                            PatternDirection.BULLISH, c, _c_mid(r), require_candle_color=True
                        ),
                        explanation=f"Bullish Marubozu (body_ratio={br:.2f})",
                    )
                )
            elif c < o:
                matches.append(
                    _CandidateMatch(
                        pattern_name="Bearish Marubozu",
                        arity=PatternArity.SINGLE,
                        direction=PatternDirection.BEARISH,
                        start_idx=i,
                        end_idx=i,
                        geometry_score=min(1.0, br),
                        confirmation_rule=f"Next candle closes bearish below {c:.5f}",
                        confirmation_price=c,
                        confirm_fn=_confirm_directional_with_invalidation(
                            PatternDirection.BEARISH, c, _c_mid(r), require_candle_color=True
                        ),
                        explanation=f"Bearish Marubozu (body_ratio={br:.2f})",
                    )
                )

        # 11 & 12. Bullish / Bearish Pin Bar
        if br <= cfg.pin_bar_max_body_ratio:
            close_pos = (c - l) / rng
            open_pos = (o - l) / rng
            if lwr >= cfg.pin_bar_min_wick_ratio and uwr <= cfg.pin_bar_max_opp_wick_ratio and close_pos >= 0.66 and open_pos >= 0.60:
                matches.append(
                    _CandidateMatch(
                        pattern_name="Bullish Pin Bar",
                        arity=PatternArity.SINGLE,
                        direction=PatternDirection.BULLISH,
                        start_idx=i,
                        end_idx=i,
                        geometry_score=min(1.0, 0.5 + 0.5 * lwr),
                        confirmation_rule=f"Next candle closes above Pin Bar high {h:.5f}",
                        confirmation_price=h,
                        confirm_fn=_confirm_directional_with_invalidation(
                            PatternDirection.BULLISH, h, l
                        ),
                        explanation=f"Bullish Pin Bar (lower_wick_ratio={lwr:.2f}, close_pos={close_pos:.2f})",
                    )
                )

            close_from_top = (h - c) / rng
            open_from_top = (h - o) / rng
            if uwr >= cfg.pin_bar_min_wick_ratio and lwr <= cfg.pin_bar_max_opp_wick_ratio and close_from_top >= 0.66 and open_from_top >= 0.60:
                matches.append(
                    _CandidateMatch(
                        pattern_name="Bearish Pin Bar",
                        arity=PatternArity.SINGLE,
                        direction=PatternDirection.BEARISH,
                        start_idx=i,
                        end_idx=i,
                        geometry_score=min(1.0, 0.5 + 0.5 * uwr),
                        confirmation_rule=f"Next candle closes below Pin Bar low {l:.5f}",
                        confirmation_price=l,
                        confirm_fn=_confirm_directional_with_invalidation(
                            PatternDirection.BEARISH, l, h
                        ),
                        explanation=f"Bearish Pin Bar (upper_wick_ratio={uwr:.2f})",
                    )
                )

        # 13. Spinning Top
        if (
            cfg.doji_body_ratio < br <= cfg.spinning_top_max_body_ratio
            and uwr >= cfg.spinning_top_min_wick_ratio
            and lwr >= cfg.spinning_top_min_wick_ratio
        ):
            matches.append(
                _CandidateMatch(
                    pattern_name="Spinning Top",
                    arity=PatternArity.SINGLE,
                    direction=PatternDirection.NEUTRAL,
                    start_idx=i,
                    end_idx=i,
                    geometry_score=min(1.0, 0.5 + 0.5 * min(uwr, lwr)),
                    confirmation_rule=f"Next candle closes outside [{l:.5f}, {h:.5f}]",
                    confirmation_price=None,
                    confirm_fn=_confirm_breakout_either_side(h, l),
                    explanation=f"Spinning Top (body={br:.2f}, upper={uwr:.2f}, lower={lwr:.2f})",
                )
            )

        return matches

    # ------------------------------------------------------------------
    # Two-Candle Patterns (14)
    # ------------------------------------------------------------------
    def _detect_two_candle(
        self, df: pd.DataFrame, i: int, trend: TrendContext
    ) -> list[_CandidateMatch]:
        cfg = self.config
        c1 = df.iloc[i - 1]
        c2 = df.iloc[i]

        o1, h1, l1, cl1 = float(c1["open"]), float(c1["high"]), float(c1["low"]), float(c1["close"])
        o2, h2, l2, cl2 = float(c2["open"]), float(c2["high"]), float(c2["low"]), float(c2["close"])
        b1, b2 = float(c1["body_size"]), float(c2["body_size"])
        br1, br2 = float(c1["body_ratio"]), float(c2["body_ratio"])
        atr = float(c2["atr"]) if float(c2["atr"]) > 1e-12 else float(c2["candle_range"])
        eng_tol = cfg.engulfing_tolerance_atr * atr

        matches: list[_CandidateMatch] = []

        # 14. Bullish Engulfing
        if (
            cl1 < o1
            and cl2 > o2
            and br1 >= cfg.engulfing_min_prior_body_ratio
            and br2 >= cfg.strong_body_min_ratio
            and b2 > b1
            and o2 <= cl1 + eng_tol
            and cl2 >= o1 - eng_tol
        ):
            pat_low = min(l1, l2)
            matches.append(
                _CandidateMatch(
                    pattern_name="Bullish Engulfing",
                    arity=PatternArity.TWO_CANDLE,
                    direction=PatternDirection.BULLISH,
                    start_idx=i - 1,
                    end_idx=i,
                    geometry_score=min(1.0, 0.55 + 0.45 * min(1.0, b2 / max(b1, 1e-12) / 2.0)),
                    confirmation_rule=f"Next candle closes above {max(h1, h2):.5f}",
                    confirmation_price=max(h1, h2),
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BULLISH, max(h1, h2), pat_low
                    ),
                    explanation=f"Bullish Engulfing (c2_body={b2:.5f} > c1_body={b1:.5f})",
                )
            )

        # 15. Bearish Engulfing
        if (
            cl1 > o1
            and cl2 < o2
            and br1 >= cfg.engulfing_min_prior_body_ratio
            and br2 >= cfg.strong_body_min_ratio
            and b2 > b1
            and o2 >= cl1 - eng_tol
            and cl2 <= o1 + eng_tol
        ):
            pat_high = max(h1, h2)
            matches.append(
                _CandidateMatch(
                    pattern_name="Bearish Engulfing",
                    arity=PatternArity.TWO_CANDLE,
                    direction=PatternDirection.BEARISH,
                    start_idx=i - 1,
                    end_idx=i,
                    geometry_score=min(1.0, 0.55 + 0.45 * min(1.0, b2 / max(b1, 1e-12) / 2.0)),
                    confirmation_rule=f"Next candle closes below {min(l1, l2):.5f}",
                    confirmation_price=min(l1, l2),
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BEARISH, min(l1, l2), pat_high
                    ),
                    explanation=f"Bearish Engulfing (c2_body={b2:.5f} > c1_body={b1:.5f})",
                )
            )

        # 16. Bullish Harami
        if (
            cl1 < o1
            and cl2 > o2
            and br1 >= cfg.strong_body_min_ratio
            and b2 <= b1 * cfg.harami_max_child_ratio
            and o2 >= cl1
            and cl2 <= o1
        ):
            matches.append(
                _CandidateMatch(
                    pattern_name="Bullish Harami",
                    arity=PatternArity.TWO_CANDLE,
                    direction=PatternDirection.BULLISH,
                    start_idx=i - 1,
                    end_idx=i,
                    geometry_score=min(1.0, 0.5 + 0.5 * (1.0 - b2 / max(b1, 1e-12))),
                    confirmation_rule=f"Next candle closes above mother open {o1:.5f}",
                    confirmation_price=o1,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BULLISH, o1, l1
                    ),
                    explanation=f"Bullish Harami (child/mother={b2 / max(b1, 1e-12):.2f})",
                )
            )

        # 17. Bearish Harami
        if (
            cl1 > o1
            and cl2 < o2
            and br1 >= cfg.strong_body_min_ratio
            and b2 <= b1 * cfg.harami_max_child_ratio
            and o2 <= cl1
            and cl2 >= o1
        ):
            matches.append(
                _CandidateMatch(
                    pattern_name="Bearish Harami",
                    arity=PatternArity.TWO_CANDLE,
                    direction=PatternDirection.BEARISH,
                    start_idx=i - 1,
                    end_idx=i,
                    geometry_score=min(1.0, 0.5 + 0.5 * (1.0 - b2 / max(b1, 1e-12))),
                    confirmation_rule=f"Next candle closes below mother open {o1:.5f}",
                    confirmation_price=o1,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BEARISH, o1, h1
                    ),
                    explanation=f"Bearish Harami (child/mother={b2 / max(b1, 1e-12):.2f})",
                )
            )

        # 18. Piercing Line
        c1_mid = _c_mid(c1)
        if (
            trend == TrendContext.DOWNTREND
            and cl1 < o1
            and cl2 > o2
            and br1 >= cfg.strong_body_min_ratio
            and br2 >= cfg.strong_body_min_ratio
            and o2 < cl1
            and cl2 > c1_mid
            and cl2 < o1
        ):
            penetration = (cl2 - cl1) / max(b1, 1e-12)
            matches.append(
                _CandidateMatch(
                    pattern_name="Piercing Line",
                    arity=PatternArity.TWO_CANDLE,
                    direction=PatternDirection.BULLISH,
                    start_idx=i - 1,
                    end_idx=i,
                    geometry_score=min(1.0, 0.5 + 0.5 * penetration),
                    confirmation_rule=f"Next candle closes above {o1:.5f}",
                    confirmation_price=o1,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BULLISH, o1, min(l1, l2)
                    ),
                    explanation=f"Piercing Line (penetration={penetration:.2f})",
                )
            )

        # 19. Dark Cloud Cover
        if (
            trend == TrendContext.UPTREND
            and cl1 > o1
            and cl2 < o2
            and br1 >= cfg.strong_body_min_ratio
            and br2 >= cfg.strong_body_min_ratio
            and o2 > cl1
            and cl2 < c1_mid
            and cl2 > o1
        ):
            penetration = (cl1 - cl2) / max(b1, 1e-12)
            matches.append(
                _CandidateMatch(
                    pattern_name="Dark Cloud Cover",
                    arity=PatternArity.TWO_CANDLE,
                    direction=PatternDirection.BEARISH,
                    start_idx=i - 1,
                    end_idx=i,
                    geometry_score=min(1.0, 0.5 + 0.5 * penetration),
                    confirmation_rule=f"Next candle closes below {o1:.5f}",
                    confirmation_price=o1,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BEARISH, o1, max(h1, h2)
                    ),
                    explanation=f"Dark Cloud Cover (penetration={penetration:.2f})",
                )
            )

        # 20. Tweezer Top
        tw_tol = cfg.tweezer_tolerance_atr * atr
        if (
            trend == TrendContext.UPTREND
            and cl1 > o1
            and cl2 < o2
            and abs(h1 - h2) <= tw_tol
        ):
            matches.append(
                _CandidateMatch(
                    pattern_name="Tweezer Top",
                    arity=PatternArity.TWO_CANDLE,
                    direction=PatternDirection.BEARISH,
                    start_idx=i - 1,
                    end_idx=i,
                    geometry_score=max(0.55, 1.0 - abs(h1 - h2) / max(tw_tol, 1e-12) * 0.4),
                    confirmation_rule=f"Next candle closes below {min(l1, l2):.5f}",
                    confirmation_price=min(l1, l2),
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BEARISH, min(l1, l2), max(h1, h2)
                    ),
                    explanation=f"Tweezer Top (high_diff={abs(h1 - h2):.5f})",
                )
            )

        # 21. Tweezer Bottom
        if (
            trend == TrendContext.DOWNTREND
            and cl1 < o1
            and cl2 > o2
            and abs(l1 - l2) <= tw_tol
        ):
            matches.append(
                _CandidateMatch(
                    pattern_name="Tweezer Bottom",
                    arity=PatternArity.TWO_CANDLE,
                    direction=PatternDirection.BULLISH,
                    start_idx=i - 1,
                    end_idx=i,
                    geometry_score=max(0.55, 1.0 - abs(l1 - l2) / max(tw_tol, 1e-12) * 0.4),
                    confirmation_rule=f"Next candle closes above {max(h1, h2):.5f}",
                    confirmation_price=max(h1, h2),
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BULLISH, max(h1, h2), min(l1, l2)
                    ),
                    explanation=f"Tweezer Bottom (low_diff={abs(l1 - l2):.5f})",
                )
            )

        # 22. Bullish Kicker
        if (
            cl1 < o1
            and cl2 > o2
            and br1 >= cfg.kicker_min_body_ratio
            and br2 >= cfg.kicker_min_body_ratio
            and o2 >= o1
            and cl2 > h1
        ):
            matches.append(
                _CandidateMatch(
                    pattern_name="Bullish Kicker",
                    arity=PatternArity.TWO_CANDLE,
                    direction=PatternDirection.BULLISH,
                    start_idx=i - 1,
                    end_idx=i,
                    geometry_score=min(1.0, 0.5 * (br1 + br2) + 0.1),
                    confirmation_rule=f"Next candle holds above {o2:.5f} and closes bullish",
                    confirmation_price=cl2,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BULLISH, cl2, o2, require_candle_color=True
                    ),
                    explanation=f"Bullish Kicker (gap_open={o2:.5f} >= prior_open={o1:.5f})",
                )
            )

        # 23. Bearish Kicker
        if (
            cl1 > o1
            and cl2 < o2
            and br1 >= cfg.kicker_min_body_ratio
            and br2 >= cfg.kicker_min_body_ratio
            and o2 <= o1
            and cl2 < l1
        ):
            matches.append(
                _CandidateMatch(
                    pattern_name="Bearish Kicker",
                    arity=PatternArity.TWO_CANDLE,
                    direction=PatternDirection.BEARISH,
                    start_idx=i - 1,
                    end_idx=i,
                    geometry_score=min(1.0, 0.5 * (br1 + br2) + 0.1),
                    confirmation_rule=f"Next candle holds below {o2:.5f} and closes bearish",
                    confirmation_price=cl2,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BEARISH, cl2, o2, require_candle_color=True
                    ),
                    explanation=f"Bearish Kicker (gap_open={o2:.5f} <= prior_open={o1:.5f})",
                )
            )

        # 24. Inside Bar
        if h2 < h1 and l2 > l1:
            compression = 1.0 - float(c2["candle_range"]) / max(float(c1["candle_range"]), 1e-12)
            matches.append(
                _CandidateMatch(
                    pattern_name="Inside Bar",
                    arity=PatternArity.TWO_CANDLE,
                    direction=PatternDirection.NEUTRAL,
                    start_idx=i - 1,
                    end_idx=i,
                    geometry_score=min(1.0, 0.5 + 0.5 * compression),
                    confirmation_rule=f"Next candle closes outside mother range [{l1:.5f}, {h1:.5f}]",
                    confirmation_price=None,
                    confirm_fn=_confirm_breakout_either_side(h1, l1),
                    explanation=f"Inside Bar (compression={compression:.2f})",
                )
            )

        # 25. Outside Bar
        if h2 > h1 and l2 < l1:
            if cl2 > o2 and cl2 > h1:
                ob_dir = PatternDirection.BULLISH
                rule = f"Next candle closes above {h2:.5f}"
                c_price: Optional[float] = h2
                cfn = _confirm_directional_with_invalidation(PatternDirection.BULLISH, h2, l2)
            elif cl2 < o2 and cl2 < l1:
                ob_dir = PatternDirection.BEARISH
                rule = f"Next candle closes below {l2:.5f}"
                c_price = l2
                cfn = _confirm_directional_with_invalidation(PatternDirection.BEARISH, l2, h2)
            else:
                ob_dir = PatternDirection.NEUTRAL
                rule = f"Next candle closes outside [{l2:.5f}, {h2:.5f}]"
                c_price = None
                cfn = _confirm_breakout_either_side(h2, l2)

            matches.append(
                _CandidateMatch(
                    pattern_name="Outside Bar",
                    arity=PatternArity.TWO_CANDLE,
                    direction=ob_dir,
                    start_idx=i - 1,
                    end_idx=i,
                    geometry_score=min(1.0, 0.5 + 0.5 * br2),
                    confirmation_rule=rule,
                    confirmation_price=c_price,
                    confirm_fn=cfn,
                    explanation=f"Outside Bar ({ob_dir.value})",
                )
            )

        # 26. Matching Low
        m_tol = cfg.matching_tolerance_atr * atr
        if (
            trend == TrendContext.DOWNTREND
            and cl1 < o1
            and cl2 < o2
            and br1 >= 0.30
            and br2 >= 0.30
            and abs(cl1 - cl2) <= m_tol
            and abs(l1 - l2) <= m_tol
        ):
            matches.append(
                _CandidateMatch(
                    pattern_name="Matching Low",
                    arity=PatternArity.TWO_CANDLE,
                    direction=PatternDirection.BULLISH,
                    start_idx=i - 1,
                    end_idx=i,
                    geometry_score=max(0.55, 1.0 - abs(cl1 - cl2) / max(m_tol, 1e-12) * 0.4),
                    confirmation_rule=f"Next candle closes bullish above {h2:.5f}",
                    confirmation_price=h2,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BULLISH, h2, min(l1, l2), require_candle_color=True
                    ),
                    explanation=f"Matching Low (close_diff={abs(cl1 - cl2):.5f})",
                )
            )

        # 27. Matching High
        if (
            trend == TrendContext.UPTREND
            and cl1 > o1
            and cl2 > o2
            and br1 >= 0.30
            and br2 >= 0.30
            and abs(cl1 - cl2) <= m_tol
            and abs(h1 - h2) <= m_tol
        ):
            matches.append(
                _CandidateMatch(
                    pattern_name="Matching High",
                    arity=PatternArity.TWO_CANDLE,
                    direction=PatternDirection.BEARISH,
                    start_idx=i - 1,
                    end_idx=i,
                    geometry_score=max(0.55, 1.0 - abs(cl1 - cl2) / max(m_tol, 1e-12) * 0.4),
                    confirmation_rule=f"Next candle closes bearish below {l2:.5f}",
                    confirmation_price=l2,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BEARISH, l2, max(h1, h2), require_candle_color=True
                    ),
                    explanation=f"Matching High (close_diff={abs(cl1 - cl2):.5f})",
                )
            )

        return matches

    # ------------------------------------------------------------------
    # Three-Candle & Multi-Candle Patterns (12)
    # ------------------------------------------------------------------
    def _detect_three_candle(
        self, df: pd.DataFrame, i: int, trend: TrendContext
    ) -> list[_CandidateMatch]:
        cfg = self.config
        c1 = df.iloc[i - 2]
        c2 = df.iloc[i - 1]
        c3 = df.iloc[i]

        o1, h1, l1, cl1 = float(c1["open"]), float(c1["high"]), float(c1["low"]), float(c1["close"])
        o2, h2, l2, cl2 = float(c2["open"]), float(c2["high"]), float(c2["low"]), float(c2["close"])
        o3, h3, l3, cl3 = float(c3["open"]), float(c3["high"]), float(c3["low"]), float(c3["close"])
        b1, b2, b3 = float(c1["body_size"]), float(c2["body_size"]), float(c3["body_size"])
        br1, br2, br3 = float(c1["body_ratio"]), float(c2["body_ratio"]), float(c3["body_ratio"])
        uwr3, lwr3 = float(c3["upper_wick_ratio"]), float(c3["lower_wick_ratio"])

        matches: list[_CandidateMatch] = []
        c1_mid = _c_mid(c1)

        # 28 & 30. Morning Star & Morning Doji Star
        if (
            trend == TrendContext.DOWNTREND
            and cl1 < o1
            and br1 >= cfg.strong_body_min_ratio
            and br2 <= cfg.star_small_body_ratio
            and b2 < 0.5 * b1
            and _body_top(c2) <= cl1 + 0.1 * b1
            and cl3 > o3
            and br3 >= cfg.strong_body_min_ratio
            and cl3 >= c1_mid
        ):
            pat_low = min(l1, l2, l3)
            matches.append(
                _CandidateMatch(
                    pattern_name="Morning Star",
                    arity=PatternArity.THREE_CANDLE,
                    direction=PatternDirection.BULLISH,
                    start_idx=i - 2,
                    end_idx=i,
                    geometry_score=min(1.0, 0.5 + 0.25 * br1 + 0.25 * br3),
                    confirmation_rule=f"Next candle holds above {_c_mid(c3):.5f} and closes bullish above {cl3:.5f}",
                    confirmation_price=cl3,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BULLISH, cl3, pat_low, require_candle_color=True
                    ),
                    explanation=f"Morning Star (c3_close={cl3:.5f} >= c1_mid={c1_mid:.5f})",
                )
            )
            if br2 <= cfg.doji_body_ratio:
                matches.append(
                    _CandidateMatch(
                        pattern_name="Morning Doji Star",
                        arity=PatternArity.THREE_CANDLE,
                        direction=PatternDirection.BULLISH,
                        start_idx=i - 2,
                        end_idx=i,
                        geometry_score=min(1.0, 0.55 + 0.25 * br1 + 0.20 * br3),
                        confirmation_rule=f"Next candle closes bullish above {cl3:.5f}",
                        confirmation_price=cl3,
                        confirm_fn=_confirm_directional_with_invalidation(
                            PatternDirection.BULLISH, cl3, pat_low, require_candle_color=True
                        ),
                        explanation=f"Morning Doji Star (star_body_ratio={br2:.2f})",
                    )
                )

        # 29 & 31. Evening Star & Evening Doji Star
        if (
            trend == TrendContext.UPTREND
            and cl1 > o1
            and br1 >= cfg.strong_body_min_ratio
            and br2 <= cfg.star_small_body_ratio
            and b2 < 0.5 * b1
            and _body_bottom(c2) >= cl1 - 0.1 * b1
            and cl3 < o3
            and br3 >= cfg.strong_body_min_ratio
            and cl3 <= c1_mid
        ):
            pat_high = max(h1, h2, h3)
            matches.append(
                _CandidateMatch(
                    pattern_name="Evening Star",
                    arity=PatternArity.THREE_CANDLE,
                    direction=PatternDirection.BEARISH,
                    start_idx=i - 2,
                    end_idx=i,
                    geometry_score=min(1.0, 0.5 + 0.25 * br1 + 0.25 * br3),
                    confirmation_rule=f"Next candle closes bearish below {cl3:.5f}",
                    confirmation_price=cl3,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BEARISH, cl3, pat_high, require_candle_color=True
                    ),
                    explanation=f"Evening Star (c3_close={cl3:.5f} <= c1_mid={c1_mid:.5f})",
                )
            )
            if br2 <= cfg.doji_body_ratio:
                matches.append(
                    _CandidateMatch(
                        pattern_name="Evening Doji Star",
                        arity=PatternArity.THREE_CANDLE,
                        direction=PatternDirection.BEARISH,
                        start_idx=i - 2,
                        end_idx=i,
                        geometry_score=min(1.0, 0.55 + 0.25 * br1 + 0.20 * br3),
                        confirmation_rule=f"Next candle closes bearish below {cl3:.5f}",
                        confirmation_price=cl3,
                        confirm_fn=_confirm_directional_with_invalidation(
                            PatternDirection.BEARISH, cl3, pat_high, require_candle_color=True
                        ),
                        explanation=f"Evening Doji Star (star_body_ratio={br2:.2f})",
                    )
                )

        # 32. Three White Soldiers
        if (
            cl1 > o1
            and cl2 > o2
            and cl3 > o3
            and br1 >= cfg.soldier_min_body_ratio
            and br2 >= cfg.soldier_min_body_ratio
            and br3 >= cfg.soldier_min_body_ratio
            and float(c1["upper_wick_ratio"]) <= cfg.soldier_max_wick_ratio
            and float(c2["upper_wick_ratio"]) <= cfg.soldier_max_wick_ratio
            and uwr3 <= cfg.soldier_max_wick_ratio
            and cl3 > cl2 > cl1
            and o1 < o2 <= cl1 + 0.05 * b1
            and o2 < o3 <= cl2 + 0.05 * b2
        ):
            matches.append(
                _CandidateMatch(
                    pattern_name="Three White Soldiers",
                    arity=PatternArity.THREE_CANDLE,
                    direction=PatternDirection.BULLISH,
                    start_idx=i - 2,
                    end_idx=i,
                    geometry_score=min(1.0, (br1 + br2 + br3) / 3.0 + 0.1),
                    confirmation_rule=f"Next candle holds above {o3:.5f} or closes above {h3:.5f}",
                    confirmation_price=h3,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BULLISH, cl3, o3
                    ),
                    explanation="Three White Soldiers (3 progressive strong bullish candles)",
                )
            )

        # 33. Three Black Crows
        if (
            cl1 < o1
            and cl2 < o2
            and cl3 < o3
            and br1 >= cfg.soldier_min_body_ratio
            and br2 >= cfg.soldier_min_body_ratio
            and br3 >= cfg.soldier_min_body_ratio
            and float(c1["lower_wick_ratio"]) <= cfg.soldier_max_wick_ratio
            and float(c2["lower_wick_ratio"]) <= cfg.soldier_max_wick_ratio
            and lwr3 <= cfg.soldier_max_wick_ratio
            and cl3 < cl2 < cl1
            and cl1 - 0.05 * b1 <= o2 < o1
            and cl2 - 0.05 * b2 <= o3 < o2
        ):
            matches.append(
                _CandidateMatch(
                    pattern_name="Three Black Crows",
                    arity=PatternArity.THREE_CANDLE,
                    direction=PatternDirection.BEARISH,
                    start_idx=i - 2,
                    end_idx=i,
                    geometry_score=min(1.0, (br1 + br2 + br3) / 3.0 + 0.1),
                    confirmation_rule=f"Next candle holds below {o3:.5f} or closes below {l3:.5f}",
                    confirmation_price=l3,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BEARISH, cl3, o3
                    ),
                    explanation="Three Black Crows (3 progressive strong bearish candles)",
                )
            )

        # 34. Three Inside Up (Bullish Harami c1-c2 + bullish breakout c3 > o1)
        if (
            cl1 < o1
            and br1 >= cfg.strong_body_min_ratio
            and cl2 > o2
            and b2 <= b1 * cfg.harami_max_child_ratio
            and o2 >= cl1
            and cl2 <= o1
            and cl3 > o3
            and cl3 > o1
            and cl3 > cl2
        ):
            matches.append(
                _CandidateMatch(
                    pattern_name="Three Inside Up",
                    arity=PatternArity.THREE_CANDLE,
                    direction=PatternDirection.BULLISH,
                    start_idx=i - 2,
                    end_idx=i,
                    geometry_score=min(1.0, 0.55 + 0.45 * br3),
                    confirmation_rule=f"Next candle closes above {cl3:.5f} (or holds above {o1:.5f})",
                    confirmation_price=cl3,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BULLISH, cl3, min(l1, l2, l3)
                    ),
                    explanation=f"Three Inside Up (Bullish Harami confirmed by bar 3 close {cl3:.5f} > {o1:.5f})",
                )
            )

        # 35. Three Inside Down (Bearish Harami c1-c2 + bearish breakdown c3 < o1)
        if (
            cl1 > o1
            and br1 >= cfg.strong_body_min_ratio
            and cl2 < o2
            and b2 <= b1 * cfg.harami_max_child_ratio
            and o2 <= cl1
            and cl2 >= o1
            and cl3 < o3
            and cl3 < o1
            and cl3 < cl2
        ):
            matches.append(
                _CandidateMatch(
                    pattern_name="Three Inside Down",
                    arity=PatternArity.THREE_CANDLE,
                    direction=PatternDirection.BEARISH,
                    start_idx=i - 2,
                    end_idx=i,
                    geometry_score=min(1.0, 0.55 + 0.45 * br3),
                    confirmation_rule=f"Next candle closes below {cl3:.5f}",
                    confirmation_price=cl3,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BEARISH, cl3, max(h1, h2, h3)
                    ),
                    explanation=f"Three Inside Down (Bearish Harami confirmed by bar 3 close {cl3:.5f} < {o1:.5f})",
                )
            )

        # 36. Three Outside Up (Bullish Engulfing c1-c2 + bullish close c3 > cl2)
        atr = float(c3["atr"]) if float(c3["atr"]) > 1e-12 else float(c3["candle_range"])
        eng_tol = cfg.engulfing_tolerance_atr * atr
        if (
            cl1 < o1
            and cl2 > o2
            and br1 >= cfg.engulfing_min_prior_body_ratio
            and br2 >= cfg.strong_body_min_ratio
            and b2 > b1
            and o2 <= cl1 + eng_tol
            and cl2 >= o1 - eng_tol
            and cl3 > o3
            and cl3 > cl2
        ):
            matches.append(
                _CandidateMatch(
                    pattern_name="Three Outside Up",
                    arity=PatternArity.THREE_CANDLE,
                    direction=PatternDirection.BULLISH,
                    start_idx=i - 2,
                    end_idx=i,
                    geometry_score=min(1.0, 0.55 + 0.25 * br2 + 0.20 * br3),
                    confirmation_rule=f"Next candle closes above {h3:.5f}",
                    confirmation_price=h3,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BULLISH, h3, min(l1, l2, l3)
                    ),
                    explanation=f"Three Outside Up (Bullish Engulfing + higher close {cl3:.5f})",
                )
            )

        # 37. Three Outside Down (Bearish Engulfing c1-c2 + bearish close c3 < cl2)
        if (
            cl1 > o1
            and cl2 < o2
            and br1 >= cfg.engulfing_min_prior_body_ratio
            and br2 >= cfg.strong_body_min_ratio
            and b2 > b1
            and o2 >= cl1 - eng_tol
            and cl2 <= o1 + eng_tol
            and cl3 < o3
            and cl3 < cl2
        ):
            matches.append(
                _CandidateMatch(
                    pattern_name="Three Outside Down",
                    arity=PatternArity.THREE_CANDLE,
                    direction=PatternDirection.BEARISH,
                    start_idx=i - 2,
                    end_idx=i,
                    geometry_score=min(1.0, 0.55 + 0.25 * br2 + 0.20 * br3),
                    confirmation_rule=f"Next candle closes below {l3:.5f}",
                    confirmation_price=l3,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BEARISH, l3, max(h1, h2, h3)
                    ),
                    explanation=f"Three Outside Down (Bearish Engulfing + lower close {cl3:.5f})",
                )
            )

        # 38. Abandoned Baby (Bullish & Bearish true-gap Doji island reversals)
        if (
            trend == TrendContext.DOWNTREND
            and cl1 < o1
            and br1 >= cfg.strong_body_min_ratio
            and br2 <= cfg.doji_body_ratio
            and h2 < l1
            and l3 > h2
            and cl3 > o3
            and br3 >= cfg.strong_body_min_ratio
            and cl3 >= c1_mid
        ):
            matches.append(
                _CandidateMatch(
                    pattern_name="Abandoned Baby",
                    arity=PatternArity.THREE_CANDLE,
                    direction=PatternDirection.BULLISH,
                    start_idx=i - 2,
                    end_idx=i,
                    geometry_score=min(1.0, 0.70 + 0.30 * br3),
                    confirmation_rule=f"Next candle holds above gap {h2:.5f} and closes bullish",
                    confirmation_price=cl3,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BULLISH, cl3, h2, require_candle_color=True
                    ),
                    explanation="Bullish Abandoned Baby (gapped Doji island reversal)",
                )
            )
        elif (
            trend == TrendContext.UPTREND
            and cl1 > o1
            and br1 >= cfg.strong_body_min_ratio
            and br2 <= cfg.doji_body_ratio
            and l2 > h1
            and h3 < l2
            and cl3 < o3
            and br3 >= cfg.strong_body_min_ratio
            and cl3 <= c1_mid
        ):
            matches.append(
                _CandidateMatch(
                    pattern_name="Abandoned Baby",
                    arity=PatternArity.THREE_CANDLE,
                    direction=PatternDirection.BEARISH,
                    start_idx=i - 2,
                    end_idx=i,
                    geometry_score=min(1.0, 0.70 + 0.30 * br3),
                    confirmation_rule=f"Next candle holds below gap {l2:.5f} and closes bearish",
                    confirmation_price=cl3,
                    confirm_fn=_confirm_directional_with_invalidation(
                        PatternDirection.BEARISH, cl3, l2, require_candle_color=True
                    ),
                    explanation="Bearish Abandoned Baby (gapped Doji island reversal)",
                )
            )

        # 39. Three Line Strike (3 directional lines c0,c1,c2 + engulfing strike bar c3 at index i)
        if i >= 3 and _is_valid_candle(df.iloc[i - 3], cfg):
            c0 = df.iloc[i - 3]
            o0, cl0 = float(c0["open"]), float(c0["close"])
            # Bullish Three Line Strike: 3 declining bearish bars + 1 large bullish strike bar
            if (
                cl0 < o0
                and cl1 < o1
                and cl2 < o2
                and cl2 < cl1 < cl0
                and cl3 > o3
                and br3 >= cfg.strong_body_min_ratio
                and o3 <= cl2 + eng_tol
                and cl3 > o0
            ):
                matches.append(
                    _CandidateMatch(
                        pattern_name="Three Line Strike",
                        arity=PatternArity.THREE_CANDLE,
                        direction=PatternDirection.BULLISH,
                        start_idx=i - 3,
                        end_idx=i,
                        geometry_score=min(1.0, 0.65 + 0.35 * br3),
                        confirmation_rule=f"Next candle closes above {h3:.5f}",
                        confirmation_price=h3,
                        confirm_fn=_confirm_directional_with_invalidation(
                            PatternDirection.BULLISH, h3, l3
                        ),
                        explanation="Bullish Three Line Strike (3 bearish lines engulfed by bullish strike)",
                    )
                )
            # Bearish Three Line Strike: 3 advancing bullish bars + 1 large bearish strike bar
            elif (
                cl0 > o0
                and cl1 > o1
                and cl2 > o2
                and cl2 > cl1 > cl0
                and cl3 < o3
                and br3 >= cfg.strong_body_min_ratio
                and o3 >= cl2 - eng_tol
                and cl3 < o0
            ):
                matches.append(
                    _CandidateMatch(
                        pattern_name="Three Line Strike",
                        arity=PatternArity.THREE_CANDLE,
                        direction=PatternDirection.BEARISH,
                        start_idx=i - 3,
                        end_idx=i,
                        geometry_score=min(1.0, 0.65 + 0.35 * br3),
                        confirmation_rule=f"Next candle closes below {l3:.5f}",
                        confirmation_price=l3,
                        confirm_fn=_confirm_directional_with_invalidation(
                            PatternDirection.BEARISH, l3, h3
                        ),
                        explanation="Bearish Three Line Strike (3 bullish lines engulfed by bearish strike)",
                    )
                )

        return matches

    # ------------------------------------------------------------------
    # Confirmation, Strength Scoring & Same-Bar Deduplication
    # ------------------------------------------------------------------
    def _evaluate_confirmation(
        self,
        df: pd.DataFrame,
        bar_idx: int,
        cand: _CandidateMatch,
    ) -> tuple[ConfirmationStatus, Optional[object]]:
        if bar_idx + 1 >= len(df):
            return ConfirmationStatus.PENDING, None

        end_win = min(len(df), bar_idx + 1 + self.config.confirmation_window)
        for j in range(bar_idx + 1, end_win):
            sub = df.iloc[j : j + 1]
            status = cand.confirm_fn(sub, bar_idx)
            if status in (ConfirmationStatus.CONFIRMED, ConfirmationStatus.INVALIDATED):
                return status, df.iloc[j]["time"].to_pydatetime()
        return ConfirmationStatus.PENDING, None

    @staticmethod
    def _compute_strength_score(
        geometry_score: float,
        direction: PatternDirection,
        trend: TrendContext,
        sr_ctx: SRContext,
        candle_range: float,
        atr: float,
    ) -> float:
        # 55 pts from mathematical geometry
        score = 55.0 * max(0.0, min(1.0, geometry_score))

        # 20 pts from trend/reversal context
        if direction == PatternDirection.BULLISH:
            if trend == TrendContext.DOWNTREND:
                score += 18.0
            elif trend == TrendContext.UPTREND:
                score += 12.0
            elif trend == TrendContext.SIDEWAYS:
                score += 8.0
        elif direction == PatternDirection.BEARISH:
            if trend == TrendContext.UPTREND:
                score += 18.0
            elif trend == TrendContext.DOWNTREND:
                score += 12.0
            elif trend == TrendContext.SIDEWAYS:
                score += 8.0
        else:
            score += 10.0

        # 15 pts from Support / Resistance confluence
        if direction == PatternDirection.BULLISH and sr_ctx in (SRContext.AT_SUPPORT, SRContext.NEAR_BOTH):
            score += 15.0
        elif direction == PatternDirection.BEARISH and sr_ctx in (SRContext.AT_RESISTANCE, SRContext.NEAR_BOTH):
            score += 15.0
        elif sr_ctx != SRContext.NONE:
            score += 5.0

        # 10 pts from volatility significance vs ATR
        if atr > 1e-12:
            rel_atr = min(1.5, candle_range / atr) / 1.5
            score += 10.0 * rel_atr
        else:
            score += 5.0

        return round(min(100.0, max(0.0, score)), 2)

    @staticmethod
    def _deduplicate_same_bar(candidates: list[_CandidateMatch]) -> list[_CandidateMatch]:
        present = {c.pattern_name for c in candidates}
        suppressed: set[str] = set()
        for dominant, weaker_tuple in SAME_BAR_SUBSUMPTIONS.items():
            if dominant in present:
                suppressed.update(weaker_tuple)
        return [c for c in candidates if c.pattern_name not in suppressed]

