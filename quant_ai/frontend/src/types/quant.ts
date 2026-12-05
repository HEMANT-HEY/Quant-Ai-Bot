export type NavPage =
  | "overview"
  | "charts"
  | "intelligence"
  | "signals"
  | "candlesticks"
  | "smc"
  | "strategies"
  | "risk"
  | "positions"
  | "trades"
  | "backtesting"
  | "ai"
  | "mt5"
  | "logs"
  | "telegram"
  | "calendar"
  | "settings"
  | "about";

export interface AccountSnapshot {
  login: number;
  name: string;
  server: string;
  currency: string;
  leverage: number;
  balance: number;
  equity: number;
  margin: number;
  free_margin: number;
  margin_level: number | null;
  profit: number;
  trade_allowed: boolean;
  trade_expert: boolean;
  trade_mode: string;
  is_demo: boolean;
  retrieved_at_utc: string;
}

export interface AIStatusReport {
  status: string;
  active_model_version: string;
  ml_inference_active: boolean;
  models: Array<{
    model_id: string;
    model_name: string;
    algorithm: string;
    version: string;
    trained_at_utc: string;
    calibrated: boolean;
    calibration_method: string | null;
    oos_validated: boolean;
    is_production: boolean;
    oos_accuracy: number | null;
    oos_brier_score: number | null;
    oos_roc_auc: number | null;
    feature_count: number;
    notes: string;
  }>;
  supported_algorithms: string[];
  governance_note: string;
}

export interface OverviewResponse {
  trading_mode: string;
  live_trading_enabled: boolean;
  emergency_stop_active: boolean;
  emergency_reason: string | null;
  mt5_connected: boolean;
  mt5_error?: string | null;
  trade_allowed: boolean;
  account: AccountSnapshot | null;
  daily_pnl: number;
  total_pnl: number;
  open_trades_count: number;
  closed_trades_count: number;
  win_rate_pct: number | null;
  profit_factor: number | null;
  max_drawdown_pct: number;
  ai_status: AIStatusReport;
  current_market_regime: string;
  symbols: string[];
  data_integrity_note: string;
}

export interface ChartCandle {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
}

export interface LinePoint {
  time: number;
  value: number;
}

export interface ChartBundle {
  symbol: string;
  timeframe: string;
  tick: {
    bid: number;
    ask: number;
    spread_pips: number;
    time_utc: string;
    age_seconds: number;
  };
  candles: ChartCandle[];
  overlays: {
    ema_20: LinePoint[];
    ema_50: LinePoint[];
    ema_200: LinePoint[];
    rsi_14: LinePoint[];
  };
  support_resistance: {
    supports: Array<{ level: number; touches: number }>;
    resistances: Array<{ level: number; touches: number }>;
    nearest_support: number | null;
    nearest_resistance: number | null;
  };
  smc: {
    order_blocks: Array<{
      direction: string;
      low: number;
      high: number;
      mitigated: boolean;
      invalidated: boolean;
      tradable: boolean;
    }>;
    fair_value_gaps: Array<{
      direction: string;
      low: number;
      high: number;
      mitigated: boolean;
      invalidated: boolean;
      tradable: boolean;
    }>;
    pdh: number | null;
    pdl: number | null;
    pwh: number | null;
    pwl: number | null;
  };
  trade_markers: Array<{
    time: number;
    position: "aboveBar" | "belowBar";
    color: string;
    shape: "arrowUp" | "arrowDown" | "circle";
    text: string;
  }>;
  active_sl_tp_lines: Array<{ label: string; price: number; color: string }>;
}

export interface MarketIntelligenceResponse {
  symbol: string;
  as_of_utc: string;
  timeframes_analyzed: string[];
  session: {
    primary_session: string;
    active_sessions: string[];
    activity_level: string;
    liquidity_note: string;
    is_london_ny_overlap: boolean;
    is_rollover_window: boolean;
    is_weekend_closed: boolean;
  };
  market_direction: string;
  market_regime: string;
  secondary_regimes: string[];
  trend_strength: number;
  bullish_factors: string[];
  bearish_factors: string[];
  candlestick_patterns: Array<{
    pattern_name: string;
    timeframe: string;
    direction: string;
    strength_score: number;
    confirmation_status: string;
    timestamp: string;
  }>;
  market_structure: Record<
    string,
    {
      bias: string;
      phase: string;
      recent_labels: string[];
      last_swing_high: number | null;
      last_swing_low: number | null;
    }
  >;
  liquidity_information: {
    active_bullish_obs: number;
    active_bearish_obs: number;
    active_bullish_fvgs: number;
    active_bearish_fvgs: number;
    recent_sweeps: string[];
    equal_highs_count: number;
    equal_lows_count: number;
    dealing_zone: string;
    pdh: number | null;
    pdl: number | null;
    pwh: number | null;
    pwl: number | null;
  };
  key_support_resistance: {
    nearest_support: number | null;
    nearest_resistance: number | null;
    range_width_atr: number | null;
    price_action_events: string[];
  };
  strategy_suitability: Array<{
    strategy_name: string;
    suitable: boolean;
    suitability_score: number;
    reason: string;
  }>;
  no_trade_conditions: string[];
  should_trade: boolean;
}

export interface TradeDecisionItem {
  symbol: string;
  as_of_utc?: string;
  action: "BUY" | "SELL" | "NO_TRADE";
  selected_strategy?: string | null;
  entry_price?: number | null;
  sl_price?: number | null;
  tp_price?: number | null;
  tp1_price?: number | null;
  risk_reward?: number | null;
  lot_size?: number;
  risk_amount?: number;
  risk_pct?: number;
  invalidation_condition?: string | null;
  accepted_reasons?: string[];
  rejected_reasons?: string[];
}

export interface StrategyRuntimeState {
  strategy_name: string;
  enabled: boolean;
  primary_timeframe: string;
  compatible_regimes: string[];
  max_spread_pips: number;
  min_risk_reward: number;
  target_rr: number;
  max_holding_minutes: number;
}

export interface RiskStateResponse {
  settings: {
    risk_per_trade_pct: number;
    max_daily_loss_pct: number;
    max_total_drawdown_pct: number;
    max_simultaneous_trades: number;
    max_aggregate_risk_pct: number;
    min_risk_reward: number;
    max_spread_pips: number;
    max_tick_age_seconds: number;
    martingale_enabled: boolean;
    grid_recovery_enabled: boolean;
  };
  emergency_stop_active: boolean;
  emergency_reason: string | null;
}

export interface OpenPositionItem {
  ticket: number;
  symbol: string;
  side: "BUY" | "SELL";
  volume: number;
  price_open: number;
  price_current: number;
  sl: number;
  tp: number;
  profit: number;
  swap: number;
  commission: number;
  magic: number;
  comment: string;
  time_open_utc: string;
}

export interface TradeHistoryItem {
  id: number;
  client_order_id: string;
  symbol: string;
  side: string;
  status: string;
  trading_mode: string;
  position_ticket: number | null;
  entry_price: number | null;
  exit_price: number | null;
  sl: number;
  tp: number;
  lot_size: number;
  risk_amount: number;
  profit_loss: number;
  commission: number;
  swap: number;
  slippage_points: number | null;
  strategy_name: string;
  exit_reason: string | null;
  opened_at_utc: string | null;
  closed_at_utc: string | null;
}

export interface BacktestMetricsView {
  initial_balance: number;
  final_equity: number;
  net_profit: number;
  gross_profit: number;
  gross_loss: number;
  total_commission: number;
  total_swap: number;
  total_slippage_cost: number;
  total_spread_cost: number;
  total_trades: number;
  winning_trades: number;
  losing_trades: number;
  win_rate_pct: number;
  profit_factor: number;
  max_drawdown_abs: number;
  max_drawdown_pct: number;
  recovery_factor: number;
  expectancy: number;
  sharpe_ratio: number;
  sortino_ratio: number;
  average_win: number;
  average_loss: number;
  average_rr: number;
  max_consecutive_losses: number;
  by_pair: Record<string, { trades: number; win_rate_pct: number; net_profit: number; profit_factor: number }>;
  by_session: Record<string, { trades: number; win_rate_pct: number; net_profit: number; profit_factor: number }>;
  by_regime: Record<string, { trades: number; win_rate_pct: number; net_profit: number; profit_factor: number }>;
}

export interface BacktestReportEnvelope {
  report_id: string;
  created_at_utc: string;
  symbol: string;
  timeframe: string;
  data_source: string;
  disclaimer: string;
  full_metrics: BacktestMetricsView;
  in_sample_metrics: BacktestMetricsView;
  out_of_sample_metrics: BacktestMetricsView;
  passed_oos_validation: boolean;
  rejection_reasons: string[];
  equity_curve: number[];
  trades_sample: Array<Record<string, unknown>>;
}

