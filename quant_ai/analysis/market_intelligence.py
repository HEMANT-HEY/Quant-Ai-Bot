"""
Unified Multi-Timeframe Market Intelligence Engine for QUANT AI.

Integrates:
- Multi-timeframe OHLC analysis (strictly causal as of `as_of_utc`)
- Technical indicators
- Candlestick pattern recognition
- Market structure (HH/HL/LH/LL, BOS, CHoCH)
- Smart Money Concepts (OB, FVG, Liquidity Sweeps, EQH/EGL, Premium/Discount, PDH/PDL)
- Support, resistance, supply/demand & price action
- Market regime classification
- DST-aware Forex trading sessions

Produces a single transparent `MarketIntelligenceReport` with all 11 required
sections and explicit NO TRADE conditions when market conditions are uncertain.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Mapping, Optional

import pandas as pd
from pydantic import BaseModel, Field

from quant_ai.analysis.candle_models import (
    CandlestickConfig,
    CandlestickPatternSignal,
    PatternDirection,
)
from quant_ai.analysis.candles import CandlestickEngine
from quant_ai.analysis.indicators import IndicatorConfig, IndicatorEngine, IndicatorSnapshot
from quant_ai.analysis.market_structure import (
    MarketStructureAnalyzer,
    MarketStructureReport,
    StructureBias,
)
from quant_ai.analysis.regime import (
    MarketDirection,
    MarketRegime,
    MarketRegimeClassifier,
    RegimeClassification,
)
from quant_ai.analysis.sessions import SessionActivity, SessionAnalyzer, SessionSnapshot
from quant_ai.analysis.smc import (
    SMCAnalyzer,
    SMCConfig,
    SMCDirection,
    SMCReport,
    ZoneDealingSide,
)
from quant_ai.analysis.support_resistance import (
    PriceActionEvent,
    SupportResistanceAnalyzer,
    SupportResistanceReport,
)
from quant_ai.analysis.volatility import VolatilityAnalyzer, VolatilityReport, VolatilityState
from quant_ai.config import Timeframe


TIMEFRAME_DURATION: dict[Timeframe, timedelta] = {
    Timeframe.M1: timedelta(minutes=1),
    Timeframe.M5: timedelta(minutes=5),
    Timeframe.M15: timedelta(minutes=15),
    Timeframe.M30: timedelta(minutes=30),
    Timeframe.H1: timedelta(hours=1),
    Timeframe.H4: timedelta(hours=4),
    Timeframe.D1: timedelta(days=1),
    Timeframe.W1: timedelta(weeks=1),
}

DEFAULT_RESEARCH_TIMEFRAMES: tuple[Timeframe, ...] = (
    Timeframe.H4,
    Timeframe.H1,
    Timeframe.M15,
    Timeframe.M5,
)

ALL_STRATEGIES: tuple[str, ...] = (
    "Trend Following",
    "Trend Pullback",
    "Breakout and Retest",
    "Support/Resistance Reversal",
    "Liquidity Sweep Reversal",
    "Order Block Retest",
    "FVG Retest",
    "Momentum Continuation",
    "Range Trading",
)


class TimeframeRoleConfig(BaseModel):
    """Configurable timeframe role assignment for multi-timeframe analysis."""

    direction_tf: Timeframe = Timeframe.H4
    structure_tf: Timeframe = Timeframe.H1
    setup_tf: Timeframe = Timeframe.M15
    entry_tf: Timeframe = Timeframe.M5
    strict_bar_close_causality: bool = True
    max_spread_pips: float = Field(default=2.5, gt=0.0)
    min_candles_required: int = Field(default=30, ge=10)
    max_lookback_bars: int = Field(default=240, ge=60, le=2000)


class TimeframeAnalysisSummary(BaseModel):
    timeframe: str
    candle_count: int
    latest_candle_time: Optional[datetime] = None
    indicators: Optional[IndicatorSnapshot] = None
    regime: Optional[RegimeClassification] = None
    volatility: Optional[VolatilityReport] = None


class LiquiditySummary(BaseModel):
    smc_by_timeframe: dict[str, SMCReport] = Field(default_factory=dict)
    active_bullish_obs: int = 0
    active_bearish_obs: int = 0
    active_bullish_fvgs: int = 0
    active_bearish_fvgs: int = 0
    recent_sweeps: list[str] = Field(default_factory=list)
    equal_highs_count: int = 0
    equal_lows_count: int = 0
    dealing_zone: ZoneDealingSide = ZoneDealingSide.UNKNOWN
    pdh: Optional[float] = None
    pdl: Optional[float] = None
    pwh: Optional[float] = None
    pwl: Optional[float] = None


class StrategySuitabilityItem(BaseModel):
    strategy_name: str
    suitable: bool
    suitability_score: float = Field(ge=0.0, le=100.0)
    reason: str


class MarketIntelligenceReport(BaseModel):
    """Unified multi-timeframe market intelligence output containing all 11 sections."""

    symbol: str
    as_of_utc: datetime
    timeframes_analyzed: list[str]
    session: SessionSnapshot

    # 1. Market direction
    market_direction: MarketDirection
    # 2. Market regime
    market_regime: MarketRegime
    secondary_regimes: list[MarketRegime] = Field(default_factory=list)
    # 3. Trend strength
    trend_strength: float = Field(ge=0.0, le=100.0)
    # 4. Bullish factors
    bullish_factors: list[str] = Field(default_factory=list)
    # 5. Bearish factors
    bearish_factors: list[str] = Field(default_factory=list)
    # 6. Candlestick patterns
    candlestick_patterns: list[CandlestickPatternSignal] = Field(default_factory=list)
    # 7. Market structure
    market_structure: dict[str, MarketStructureReport] = Field(default_factory=dict)
    # 8. Liquidity information
    liquidity_information: LiquiditySummary
    # 9. Key support and resistance
    key_support_resistance: SupportResistanceReport
    # 10. Strategy suitability
    strategy_suitability: list[StrategySuitabilityItem] = Field(default_factory=list)
    # 11. NO TRADE conditions
    no_trade_conditions: list[str] = Field(default_factory=list)
    should_trade: bool

    # Detailed per-timeframe context
    timeframe_summaries: dict[str, TimeframeAnalysisSummary] = Field(default_factory=dict)


class MarketIntelligenceEngine:
    """
    Combines all analysis modules into a strictly causal multi-timeframe report.
    """

    def __init__(
        self,
        role_config: Optional[TimeframeRoleConfig] = None,
        indicator_config: Optional[IndicatorConfig] = None,
        candle_config: Optional[CandlestickConfig] = None,
        smc_config: Optional[SMCConfig] = None,
    ) -> None:
        self.roles = role_config or TimeframeRoleConfig()
        self._indicators = IndicatorEngine(indicator_config)
        self._candles = CandlestickEngine(candle_config)
        self._structure = MarketStructureAnalyzer()
        self._smc = SMCAnalyzer(smc_config)
        self._sr = SupportResistanceAnalyzer()
        self._volatility = VolatilityAnalyzer()
        self._regime = MarketRegimeClassifier()
        self._sessions = SessionAnalyzer()

    def analyze(
        self,
        symbol: str,
        candles_by_tf: Mapping[Timeframe, pd.DataFrame],
        as_of_utc: Optional[datetime] = None,
        current_spread_pips: Optional[float] = None,
        pip_size: Optional[float] = None,
        tf_cache: Optional[dict[tuple[str, datetime, int], tuple]] = None,
    ) -> MarketIntelligenceReport:
        """
        Produce a unified market intelligence report using ONLY candles completed
        at or before `as_of_utc`.
        """
        ref_time = self._ensure_utc(as_of_utc or datetime.now(timezone.utc))
        inferred_pip = pip_size or (0.01 if symbol.upper().endswith("JPY") else 0.0001)

        # Slice every timeframe strictly causally
        causal_dfs: dict[Timeframe, pd.DataFrame] = {}
        for tf, raw_df in candles_by_tf.items():
            causal_dfs[tf] = self._slice_causal_completed(raw_df, tf, ref_time)

        tf_summaries: dict[str, TimeframeAnalysisSummary] = {}
        ms_reports: dict[str, MarketStructureReport] = {}
        smc_reports: dict[str, SMCReport] = {}
        recent_patterns: list[CandlestickPatternSignal] = []

        for tf, df in causal_dfs.items():
            tf_key = tf.value
            if len(df) < 10:
                tf_summaries[tf_key] = TimeframeAnalysisSummary(
                    timeframe=tf_key,
                    candle_count=len(df),
                    latest_candle_time=df["time"].iloc[-1].to_pydatetime() if len(df) else None,
                )
                continue

            last_ts = df["time"].iloc[-1].to_pydatetime()
            cache_key = (tf_key, last_ts, len(df))
            if tf_cache is not None and cache_key in tf_cache:
                summ, ms_rep, smc_rep, sigs = tf_cache[cache_key]
                tf_summaries[tf_key] = summ
                ms_reports[tf_key] = ms_rep
                smc_reports[tf_key] = smc_rep
                recent_patterns.extend(sigs)
                continue

            ind_df = self._indicators.compute(df)
            ind_snap = self._indicators.latest_snapshot(df, precomputed_ind_df=ind_df)
            vol_rep = self._volatility.analyze(df, precomputed_ind_df=ind_df)
            reg_cls = self._regime.classify(
                df, timeframe=tf_key, ind_snapshot=ind_snap, vol_report=vol_rep
            )
            ms_rep = self._structure.analyze(df, timeframe=tf_key)
            smc_rep = self._smc.analyze(df, timeframe=tf_key, precomputed_ind_df=ind_df)

            summ = TimeframeAnalysisSummary(
                timeframe=tf_key,
                candle_count=len(df),
                latest_candle_time=last_ts,
                indicators=ind_snap,
                regime=reg_cls,
                volatility=vol_rep,
            )
            cutoff = max(0, len(df) - 3)
            sigs = self._candles.detect_patterns(
                df,
                symbol=symbol,
                timeframe=tf_key,
                completed_only=True,
                start_bar_index=cutoff,
            )
            if tf_cache is not None:
                tf_cache[cache_key] = (summ, ms_rep, smc_rep, sigs)

            tf_summaries[tf_key] = summ
            ms_reports[tf_key] = ms_rep
            smc_reports[tf_key] = smc_rep
            recent_patterns.extend(sigs)

        recent_patterns.sort(key=lambda s: (s.timestamp, s.strength_score), reverse=True)

        # Choose primary anchor dataframes for S/R, regime, session
        dir_tf = self._pick_available_tf(causal_dfs, self.roles.direction_tf)
        struct_tf = self._pick_available_tf(causal_dfs, self.roles.structure_tf)
        setup_tf = self._pick_available_tf(causal_dfs, self.roles.setup_tf)
        entry_tf = self._pick_available_tf(causal_dfs, self.roles.entry_tf)

        sr_df = causal_dfs.get(setup_tf) if setup_tf else None
        if sr_df is None or len(sr_df) < 10:
            sr_df = causal_dfs.get(struct_tf) if struct_tf else None
        sr_report = (
            self._sr.analyze(sr_df, timeframe=(setup_tf or struct_tf).value)  # type: ignore[union-attr]
            if sr_df is not None and len(sr_df) >= 10
            else SupportResistanceReport()
        )

        sess_df = causal_dfs.get(entry_tf or setup_tf or struct_tf)  # type: ignore[arg-type]
        session_snap = self._sessions.analyze(ref_time, df=sess_df, pip_size=inferred_pip)

        # Aggregate directional bias & trend strength across configured timeframe hierarchy
        market_direction, market_regime, secondary_regimes, trend_strength = self._aggregate_direction_and_regime(
            tf_summaries, dir_tf, struct_tf, setup_tf
        )

        liquidity_summary = self._build_liquidity_summary(smc_reports, setup_tf or struct_tf)
        bullish_factors, bearish_factors = self._collect_factors(
            tf_summaries,
            ms_reports,
            smc_reports,
            sr_report,
            recent_patterns,
            session_snap,
            dir_tf,
            struct_tf,
            setup_tf,
        )

        no_trade_reasons = self._evaluate_no_trade_conditions(
            causal_dfs=causal_dfs,
            tf_summaries=tf_summaries,
            ms_reports=ms_reports,
            session=session_snap,
            market_direction=market_direction,
            market_regime=market_regime,
            trend_strength=trend_strength,
            current_spread_pips=current_spread_pips,
            dir_tf=dir_tf,
            struct_tf=struct_tf,
            setup_tf=setup_tf,
        )

        suitability = self._evaluate_strategy_suitability(
            market_direction=market_direction,
            market_regime=market_regime,
            trend_strength=trend_strength,
            liquidity=liquidity_summary,
            sr_report=sr_report,
            no_trade_reasons=no_trade_reasons,
        )

        return MarketIntelligenceReport(
            symbol=symbol.upper(),
            as_of_utc=ref_time,
            timeframes_analyzed=[tf.value for tf in causal_dfs.keys()],
            session=session_snap,
            market_direction=market_direction,
            market_regime=market_regime,
            secondary_regimes=secondary_regimes,
            trend_strength=trend_strength,
            bullish_factors=bullish_factors,
            bearish_factors=bearish_factors,
            candlestick_patterns=recent_patterns,
            market_structure=ms_reports,
            liquidity_information=liquidity_summary,
            key_support_resistance=sr_report,
            strategy_suitability=suitability,
            no_trade_conditions=no_trade_reasons,
            should_trade=(len(no_trade_reasons) == 0),
            timeframe_summaries=tf_summaries,
        )

    def _slice_causal_completed(
        self,
        df: pd.DataFrame,
        tf: Timeframe,
        as_of_utc: datetime,
    ) -> pd.DataFrame:
        if df is None or len(df) == 0:
            return pd.DataFrame(columns=["time", "open", "high", "low", "close"])

        cutoff = pd.Timestamp(
            as_of_utc - TIMEFRAME_DURATION[tf] if self.roles.strict_bar_close_causality else as_of_utc
        )
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize("UTC")
        else:
            cutoff = cutoff.tz_convert("UTC")

        # Fast O(log N) path when caller provides already sorted UTC candles without forming flags
        if (
            "is_forming" not in df.columns
            and pd.api.types.is_datetime64_any_dtype(df["time"])
            and df["time"].is_monotonic_increasing
        ):
            end_idx = int(df["time"].searchsorted(cutoff, side="right"))
            start_idx = max(0, end_idx - self.roles.max_lookback_bars)
            return df.iloc[start_idx:end_idx].reset_index(drop=True)

        work = df.copy()
        work["time"] = pd.to_datetime(work["time"], utc=True)
        if "is_forming" in work.columns:
            work = work[~work["is_forming"].astype(bool)]

        work = work[work["time"] <= cutoff]
        work = work.sort_values("time").drop_duplicates(subset=["time"])
        if len(work) > self.roles.max_lookback_bars:
            work = work.iloc[-self.roles.max_lookback_bars :]
        return work.reset_index(drop=True)

    @staticmethod
    def _ensure_utc(dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    @staticmethod
    def _pick_available_tf(
        dfs: Mapping[Timeframe, pd.DataFrame],
        preferred: Timeframe,
    ) -> Optional[Timeframe]:
        if preferred in dfs and len(dfs[preferred]) >= 10:
            return preferred
        for tf, df in dfs.items():
            if len(df) >= 10:
                return tf
        return next(iter(dfs.keys()), None)

    def _aggregate_direction_and_regime(
        self,
        summaries: dict[str, TimeframeAnalysisSummary],
        dir_tf: Optional[Timeframe],
        struct_tf: Optional[Timeframe],
        setup_tf: Optional[Timeframe],
    ) -> tuple[MarketDirection, MarketRegime, list[MarketRegime], float]:
        weights = {
            dir_tf.value if dir_tf else "": 0.45,
            struct_tf.value if struct_tf else "": 0.35,
            setup_tf.value if setup_tf else "": 0.20,
        }
        dir_score = 0.0
        strength_num = 0.0
        weight_sum = 0.0

        for tf_key, w in weights.items():
            if not tf_key or tf_key not in summaries:
                continue
            reg = summaries[tf_key].regime
            if reg is None:
                continue
            weight_sum += w
            strength_num += w * reg.trend_strength_score
            if reg.direction == MarketDirection.BULLISH:
                dir_score += w
            elif reg.direction == MarketDirection.BEARISH:
                dir_score -= w

        if weight_sum == 0.0:
            return MarketDirection.NEUTRAL, MarketRegime.CONSOLIDATION, [], 0.0

        norm_dir = dir_score / weight_sum
        trend_strength = round(strength_num / weight_sum, 2)

        if norm_dir >= 0.35:
            overall_dir = MarketDirection.BULLISH
        elif norm_dir <= -0.35:
            overall_dir = MarketDirection.BEARISH
        else:
            overall_dir = MarketDirection.NEUTRAL

        anchor_key = (struct_tf or dir_tf or setup_tf).value  # type: ignore[union-attr]
        anchor_reg = summaries.get(anchor_key).regime if anchor_key in summaries else None
        if anchor_reg is not None:
            regime = anchor_reg.regime
            secondary = list(anchor_reg.secondary_regimes)
        else:
            regime = MarketRegime.SIDEWAYS
            secondary = []

        # Align overall_dir if anchor says strong directional but HTF conflicted
        if overall_dir == MarketDirection.NEUTRAL and regime in (
            MarketRegime.STRONG_BULLISH,
            MarketRegime.STRONG_BEARISH,
            MarketRegime.WEAK_BULLISH,
            MarketRegime.WEAK_BEARISH,
        ):
            regime = MarketRegime.SIDEWAYS

        return overall_dir, regime, secondary, trend_strength

    @staticmethod
    def _build_liquidity_summary(
        smc_reports: dict[str, SMCReport],
        primary_tf: Optional[Timeframe],
    ) -> LiquiditySummary:
        bull_obs = 0
        bear_obs = 0
        bull_fvgs = 0
        bear_fvgs = 0
        sweeps: list[str] = []
        eqh = 0
        egl = 0

        for tf_key, rep in smc_reports.items():
            bull_obs += sum(1 for ob in rep.order_blocks if ob.direction == SMCDirection.BULLISH and not ob.invalidated and not ob.mitigated)
            bear_obs += sum(1 for ob in rep.order_blocks if ob.direction == SMCDirection.BEARISH and not ob.invalidated and not ob.mitigated)
            bull_fvgs += sum(1 for f in rep.fair_value_gaps if f.direction == SMCDirection.BULLISH and not f.invalidated and not f.mitigated)
            bear_fvgs += sum(1 for f in rep.fair_value_gaps if f.direction == SMCDirection.BEARISH and not f.invalidated and not f.mitigated)
            eqh += len(rep.equal_highs)
            egl += len(rep.equal_lows)
            for sw in rep.liquidity_sweeps[-2:]:
                sweeps.append(f"{tf_key} {sw.side} @ {sw.swept_level:.5f} ({sw.source_kind})")

        primary_rep = smc_reports.get(primary_tf.value) if primary_tf else None
        if primary_rep is None and smc_reports:
            primary_rep = next(iter(smc_reports.values()))

        return LiquiditySummary(
            smc_by_timeframe=smc_reports,
            active_bullish_obs=bull_obs,
            active_bearish_obs=bear_obs,
            active_bullish_fvgs=bull_fvgs,
            active_bearish_fvgs=bear_fvgs,
            recent_sweeps=sweeps,
            equal_highs_count=eqh,
            equal_lows_count=egl,
            dealing_zone=primary_rep.current_zone if primary_rep else ZoneDealingSide.UNKNOWN,
            pdh=primary_rep.pdh if primary_rep else None,
            pdl=primary_rep.pdl if primary_rep else None,
            pwh=primary_rep.pwh if primary_rep else None,
            pwl=primary_rep.pwl if primary_rep else None,
        )

    @staticmethod
    def _collect_factors(
        summaries: dict[str, TimeframeAnalysisSummary],
        ms_reports: dict[str, MarketStructureReport],
        smc_reports: dict[str, SMCReport],
        sr_report: SupportResistanceReport,
        patterns: list[CandlestickPatternSignal],
        session: SessionSnapshot,
        dir_tf: Optional[Timeframe],
        struct_tf: Optional[Timeframe],
        setup_tf: Optional[Timeframe],
    ) -> tuple[list[str], list[str]]:
        bullish: list[str] = []
        bearish: list[str] = []

        for tf in (dir_tf, struct_tf, setup_tf):
            if tf is None or tf.value not in summaries:
                continue
            k = tf.value
            summ = summaries[k]
            if summ.regime:
                if summ.regime.direction == MarketDirection.BULLISH:
                    bullish.append(f"{k} regime {summ.regime.regime.value} ({summ.regime.ema_alignment})")
                elif summ.regime.direction == MarketDirection.BEARISH:
                    bearish.append(f"{k} regime {summ.regime.regime.value} ({summ.regime.ema_alignment})")

            if summ.indicators:
                ind = summ.indicators
                if ind.rsi_14 is not None:
                    if ind.rsi_14 > 55.0:
                        bullish.append(f"{k} RSI={ind.rsi_14:.1f} bullish momentum")
                    elif ind.rsi_14 < 45.0:
                        bearish.append(f"{k} RSI={ind.rsi_14:.1f} bearish momentum")
                if ind.macd_hist is not None:
                    if ind.macd_hist > 0:
                        bullish.append(f"{k} MACD histogram positive")
                    elif ind.macd_hist < 0:
                        bearish.append(f"{k} MACD histogram negative")

            if k in ms_reports:
                ms = ms_reports[k]
                if ms.bias == StructureBias.BULLISH:
                    bullish.append(f"{k} market structure BULLISH ({ms.phase.value})")
                elif ms.bias == StructureBias.BEARISH:
                    bearish.append(f"{k} market structure BEARISH ({ms.phase.value})")

            if k in smc_reports:
                smc = smc_reports[k]
                if smc.current_zone == ZoneDealingSide.DISCOUNT:
                    bullish.append(f"{k} price in DISCOUNT zone (favorable for longs)")
                elif smc.current_zone == ZoneDealingSide.PREMIUM:
                    bearish.append(f"{k} price in PREMIUM zone (favorable for shorts)")
                for sw in smc.liquidity_sweeps[-1:]:
                    if sw.side == "SSL_SWEEP":
                        bullish.append(f"{k} sell-side liquidity sweep @ {sw.swept_level:.5f}")
                    elif sw.side == "BSL_SWEEP":
                        bearish.append(f"{k} buy-side liquidity sweep @ {sw.swept_level:.5f}")

        for pa in sr_report.price_action_events:
            if pa in (
                PriceActionEvent.BREAKOUT_UP,
                PriceActionEvent.RETEST_SUPPORT,
                PriceActionEvent.FALSE_BREAKOUT_DOWN,
                PriceActionEvent.REJECTION_LOW,
            ):
                bullish.append(f"Price action: {pa.value}")
            elif pa in (
                PriceActionEvent.BREAKOUT_DOWN,
                PriceActionEvent.RETEST_RESISTANCE,
                PriceActionEvent.FALSE_BREAKOUT_UP,
                PriceActionEvent.REJECTION_HIGH,
            ):
                bearish.append(f"Price action: {pa.value}")

        for pat in patterns[:5]:
            if pat.direction == PatternDirection.BULLISH:
                bullish.append(f"{pat.timeframe} {pat.pattern_name} (str={pat.strength_score:.0f}, {pat.confirmation_status.value})")
            elif pat.direction == PatternDirection.BEARISH:
                bearish.append(f"{pat.timeframe} {pat.pattern_name} (str={pat.strength_score:.0f}, {pat.confirmation_status.value})")

        if session.activity_level == SessionActivity.HIGH:
            note = f"Active {session.primary_session.value} session liquidity"
            if bullish and not bearish:
                bullish.append(note)
            elif bearish and not bullish:
                bearish.append(note)

        return list(dict.fromkeys(bullish)), list(dict.fromkeys(bearish))

    def _evaluate_no_trade_conditions(
        self,
        causal_dfs: Mapping[Timeframe, pd.DataFrame],
        tf_summaries: dict[str, TimeframeAnalysisSummary],
        ms_reports: dict[str, MarketStructureReport],
        session: SessionSnapshot,
        market_direction: MarketDirection,
        market_regime: MarketRegime,
        trend_strength: float,
        current_spread_pips: Optional[float],
        dir_tf: Optional[Timeframe],
        struct_tf: Optional[Timeframe],
        setup_tf: Optional[Timeframe],
    ) -> list[str]:
        reasons: list[str] = []

        if session.is_weekend_closed:
            reasons.append("Market closed (weekend)")
        if session.is_rollover_window:
            reasons.append("Daily NY 17:00 rollover window — elevated spread & thin liquidity")
        if current_spread_pips is not None and current_spread_pips > self.roles.max_spread_pips:
            reasons.append(
                f"Spread {current_spread_pips:.2f} pips exceeds max threshold {self.roles.max_spread_pips:.2f}"
            )

        # Insufficient data guard
        for tf in (dir_tf, struct_tf, setup_tf):
            if tf is not None and len(causal_dfs.get(tf, [])) < self.roles.min_candles_required:
                reasons.append(
                    f"Insufficient completed candles on {tf.value} ({len(causal_dfs.get(tf, []))} < {self.roles.min_candles_required})"
                )

        # Higher timeframe conflict check (H4 vs H1)
        if dir_tf and struct_tf and dir_tf != struct_tf:
            d_reg = tf_summaries.get(dir_tf.value, TimeframeAnalysisSummary(timeframe="", candle_count=0)).regime
            s_reg = tf_summaries.get(struct_tf.value, TimeframeAnalysisSummary(timeframe="", candle_count=0)).regime
            if d_reg and s_reg:
                if (
                    d_reg.direction == MarketDirection.BULLISH and s_reg.direction == MarketDirection.BEARISH
                ) or (
                    d_reg.direction == MarketDirection.BEARISH and s_reg.direction == MarketDirection.BULLISH
                ):
                    reasons.append(
                        f"Multi-timeframe conflict: {dir_tf.value}={d_reg.direction.value} vs {struct_tf.value}={s_reg.direction.value}"
                    )

        # Extreme erratic volatility without trend
        setup_summ = tf_summaries.get(setup_tf.value) if setup_tf else None
        if setup_summ and setup_summ.volatility and setup_summ.volatility.state == VolatilityState.EXTREME and trend_strength < 40.0:
            reasons.append("Extreme volatility spike without coherent directional trend")

        # Tight dead consolidation with no breakout
        if market_regime == MarketRegime.CONSOLIDATION and trend_strength < 25.0 and session.activity_level == SessionActivity.LOW:
            reasons.append("Low-activity tight consolidation — high chop risk")

        if market_direction == MarketDirection.NEUTRAL and market_regime not in (
            MarketRegime.SIDEWAYS,
            MarketRegime.CONSOLIDATION,
        ):
            reasons.append("Uncertain directional consensus across timeframes")

        return list(dict.fromkeys(reasons))

    @staticmethod
    def _evaluate_strategy_suitability(
        market_direction: MarketDirection,
        market_regime: MarketRegime,
        trend_strength: float,
        liquidity: LiquiditySummary,
        sr_report: SupportResistanceReport,
        no_trade_reasons: list[str],
    ) -> list[StrategySuitabilityItem]:
        is_trending = market_regime in (
            MarketRegime.STRONG_BULLISH,
            MarketRegime.STRONG_BEARISH,
            MarketRegime.WEAK_BULLISH,
            MarketRegime.WEAK_BEARISH,
        )
        is_strong_trend = market_regime in (
            MarketRegime.STRONG_BULLISH,
            MarketRegime.STRONG_BEARISH,
        )
        is_ranging = market_regime in (
            MarketRegime.SIDEWAYS,
            MarketRegime.CONSOLIDATION,
            MarketRegime.LOW_VOLATILITY,
        )
        blocked = len(no_trade_reasons) > 0

        items: list[StrategySuitabilityItem] = []
        for name in ALL_STRATEGIES:
            suitable = False
            score = 20.0
            reason = "Conditions do not favor this strategy"

            if name == "Trend Following":
                suitable = is_strong_trend and trend_strength >= 55.0
                score = trend_strength if suitable else 25.0
                reason = "Strong aligned trend & ADX momentum" if suitable else "Requires strong directional trend"
            elif name == "Trend Pullback":
                suitable = is_trending and market_direction != MarketDirection.NEUTRAL
                score = min(90.0, trend_strength + 10.0) if suitable else 20.0
                reason = "Directional trend allows pullback entries" if suitable else "No clear trend for pullback"
            elif name == "Breakout and Retest":
                has_bo = any(
                    e in sr_report.price_action_events
                    for e in (
                        PriceActionEvent.BREAKOUT_UP,
                        PriceActionEvent.BREAKOUT_DOWN,
                        PriceActionEvent.RETEST_SUPPORT,
                        PriceActionEvent.RETEST_RESISTANCE,
                    )
                )
                suitable = has_bo or market_regime == MarketRegime.CONSOLIDATION
                score = 78.0 if has_bo else (55.0 if suitable else 25.0)
                reason = "Active breakout/retest or compression setup" if suitable else "No breakout or compression edge"
            elif name == "Support/Resistance Reversal":
                has_rej = any(
                    e in sr_report.price_action_events
                    for e in (
                        PriceActionEvent.REJECTION_HIGH,
                        PriceActionEvent.REJECTION_LOW,
                        PriceActionEvent.FALSE_BREAKOUT_UP,
                        PriceActionEvent.FALSE_BREAKOUT_DOWN,
                    )
                )
                suitable = (is_ranging or has_rej) and not is_strong_trend
                score = 80.0 if has_rej else (60.0 if suitable else 20.0)
                reason = "S/R rejection in non-runaway market" if suitable else "Counter-trend reversal unsafe in strong trend"
            elif name == "Liquidity Sweep Reversal":
                has_sweep = len(liquidity.recent_sweeps) > 0
                suitable = has_sweep
                score = 82.0 if has_sweep else 20.0
                reason = f"Detected sweep(s): {', '.join(liquidity.recent_sweeps[:2])}" if has_sweep else "No recent liquidity sweep"
            elif name == "Order Block Retest":
                has_ob = (
                    (market_direction == MarketDirection.BULLISH and liquidity.active_bullish_obs > 0)
                    or (market_direction == MarketDirection.BEARISH and liquidity.active_bearish_obs > 0)
                )
                suitable = has_ob
                score = 76.0 if has_ob else 20.0
                reason = "Unmitigated directional Order Block available" if has_ob else "No aligned unmitigated Order Block"
            elif name == "FVG Retest":
                has_fvg = (
                    (market_direction == MarketDirection.BULLISH and liquidity.active_bullish_fvgs > 0)
                    or (market_direction == MarketDirection.BEARISH and liquidity.active_bearish_fvgs > 0)
                )
                suitable = has_fvg
                score = 74.0 if has_fvg else 20.0
                reason = "Unmitigated aligned Fair Value Gap available" if has_fvg else "No aligned unmitigated FVG"
            elif name == "Momentum Continuation":
                suitable = is_strong_trend and trend_strength >= 60.0
                score = min(92.0, trend_strength + 5.0) if suitable else 20.0
                reason = "Strong trend momentum continuation" if suitable else "Insufficient trend momentum"
            elif name == "Range Trading":
                suitable = is_ranging and (sr_report.range_width_atr or 0.0) >= 2.0
                score = 72.0 if suitable else 20.0
                reason = "Clear sideways range with sufficient width" if suitable else "Market not in a tradable range"

            if blocked:
                suitable = False
                score = min(score, 20.0)
                reason = f"Blocked by NO TRADE condition: {no_trade_reasons[0]}"

            items.append(
                StrategySuitabilityItem(
                    strategy_name=name,
                    suitable=suitable,
                    suitability_score=round(score, 2),
                    reason=reason,
                )
            )
        return items

