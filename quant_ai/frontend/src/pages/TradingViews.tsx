import { useCallback, useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import { quantApi } from "../api/client";
import { MarketChart } from "../components/MarketChart";
import { Badge, EmptyState, ErrorBanner, KpiCard, LoadingState, Panel } from "../components/ui";
import type {
  ChartBundle,
  MarketIntelligenceResponse,
  OverviewResponse,
  TradeDecisionItem,
} from "../types/quant";

const TIMEFRAMES = ["M5", "M15", "M30", "H1", "H4", "D1"];

export function OverviewPage({
  overview,
  apiError,
  onRefresh,
}: {
  overview: OverviewResponse | null;
  apiError?: string | null;
  onRefresh: () => void;
}) {
  if (!overview) {
    if (apiError) {
      return (
        <EmptyState
          title="Backend API Not Connected"
          detail="Start FastAPI on Windows (--serve-api or --run-24x7) and open http://127.0.0.1:8000, or set your HTTPS tunnel URL in General Settings."
        />
      );
    }
    return <LoadingState message="Loading live overview..." />;
  }

  const acct = overview.account;
  const fmtMoney = (v: number | null | undefined) =>
    v === null || v === undefined ? "—" : `$${v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-semibold text-slate-100">Institutional Overview</h1>
          <p className="text-xs text-slate-400">{overview.data_integrity_note}</p>
        </div>
        <button
          onClick={onRefresh}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-navy-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
        >
          <RefreshCw className="h-3.5 w-3.5" /> Refresh
        </button>
      </div>

      {!overview.mt5_connected && (
        <ErrorBanner
          message={
            overview.mt5_error
              ? `MT5 disconnected: ${overview.mt5_error}`
              : "MT5 terminal is disconnected. Account balance, equity, and live market feeds require an active MT5 connection."
          }
        />
      )}
      {overview.mt5_connected && overview.mt5_error && (
        <ErrorBanner message={`MT5 error: ${overview.mt5_error}`} />
      )}

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard label="Account Balance" value={fmtMoney(acct?.balance)} sublabel={acct ? `${acct.server} (${acct.trade_mode})` : "MT5 offline"} tone="info" />
        <KpiCard label="Equity" value={fmtMoney(acct?.equity)} sublabel={acct ? `Margin Lv: ${acct.margin_level?.toFixed(1) ?? "N/A"}%` : "No live feed"} />
        <KpiCard label="Free Margin" value={fmtMoney(acct?.free_margin)} sublabel={acct ? `Leverage 1:${acct.leverage}` : "—"} />
        <KpiCard
          label="Daily P/L"
          value={fmtMoney(overview.daily_pnl)}
          tone={overview.daily_pnl > 0 ? "positive" : overview.daily_pnl < 0 ? "negative" : "neutral"}
          sublabel="Realized + Floating (UTC today)"
        />
        <KpiCard
          label="Total P/L"
          value={fmtMoney(overview.total_pnl)}
          tone={overview.total_pnl > 0 ? "positive" : overview.total_pnl < 0 ? "negative" : "neutral"}
          sublabel={`${overview.closed_trades_count} closed trades`}
        />
        <KpiCard label="Open Trades" value={String(overview.open_trades_count)} sublabel={`Mode: ${overview.trading_mode}`} tone="info" />
        <KpiCard
          label="Win Rate"
          value={overview.win_rate_pct !== null ? `${overview.win_rate_pct.toFixed(1)}%` : "N/A (0 closed)"}
          sublabel={overview.profit_factor !== null ? `Profit Factor: ${overview.profit_factor.toFixed(2)}` : "No closed trades yet"}
          tone={overview.win_rate_pct !== null && overview.win_rate_pct >= 50 ? "positive" : "neutral"}
        />
        <KpiCard
          label="Max Drawdown"
          value={`${overview.max_drawdown_pct.toFixed(2)}%`}
          sublabel={`Regime: ${overview.current_market_regime}`}
          tone={overview.max_drawdown_pct >= 3 ? "negative" : "neutral"}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Panel title="AI & Execution Status" subtitle="System governance & connectivity">
          <div className="space-y-2.5 text-xs">
            <div className="flex items-center justify-between border-b border-slate-800/70 pb-2">
              <span className="text-slate-400">MT5 Terminal Connection</span>
              <Badge variant={overview.mt5_connected ? "green" : "red"}>
                {overview.mt5_connected ? "CONNECTED" : "DISCONNECTED"}
              </Badge>
            </div>
            <div className="flex items-center justify-between border-b border-slate-800/70 pb-2">
              <span className="text-slate-400">Trading Authorization</span>
              <Badge variant={overview.live_trading_enabled ? "red" : "blue"}>
                {overview.trading_mode} {overview.live_trading_enabled ? "(LIVE)" : "(DEMO SAFE)"}
              </Badge>
            </div>
            <div className="flex items-center justify-between border-b border-slate-800/70 pb-2">
              <span className="text-slate-400">AI Engine Status</span>
              <Badge variant={overview.ai_status.ml_inference_active ? "green" : "amber"}>
                {overview.ai_status.status}
              </Badge>
            </div>
            <div className="flex items-center justify-between border-b border-slate-800/70 pb-2">
              <span className="text-slate-400">Active Model Version</span>
              <span className="font-mono text-slate-200">{overview.ai_status.active_model_version}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Emergency Stop</span>
              <Badge variant={overview.emergency_stop_active ? "red" : "green"}>
                {overview.emergency_stop_active ? "ACTIVE — BLOCKED" : "STANDBY (NORMAL)"}
              </Badge>
            </div>
          </div>
        </Panel>

        <Panel title="Monitored Forex Universe" subtitle="Configured symbols & research posture">
          <div className="flex flex-wrap gap-2">
            {overview.symbols.map((s) => (
              <Badge key={s} variant="blue">
                {s}
              </Badge>
            ))}
          </div>
          <p className="mt-4 text-xs leading-relaxed text-slate-400">{overview.ai_status.governance_note}</p>
        </Panel>
      </div>
    </div>
  );
}

export function LiveChartsPage({ symbols }: { symbols: string[] }) {
  const [symbol, setSymbol] = useState(symbols[0] ?? "EURUSD");
  const [timeframe, setTimeframe] = useState("H1");
  const [showEma, setShowEma] = useState(true);
  const [showSr, setShowSr] = useState(true);
  const [showSmc, setShowSmc] = useState(true);
  const [chartData, setChartData] = useState<ChartBundle | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (symbols.length > 0 && !symbols.includes(symbol)) {
      setSymbol(symbols[0]);
    }
  }, [symbols, symbol]);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await quantApi.getChart(symbol, timeframe);
      setChartData(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load market chart");
      setChartData(null);
    } finally {
      setLoading(false);
    }
  }, [symbol, timeframe]);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="space-y-4">
      <Panel
        title="Live Market Terminal"
        subtitle="TradingView Lightweight Charts with EMA overlays, RSI(14), S/R, SMC Order Blocks & FVG zones"
        right={
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={symbol}
              onChange={(e) => setSymbol(e.target.value)}
              className="rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1.5 font-mono text-xs text-slate-100"
            >
              {(symbols.length > 0 ? symbols : [symbol]).map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
            <select
              value={timeframe}
              onChange={(e) => setTimeframe(e.target.value)}
              className="rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1.5 font-mono text-xs text-slate-100"
            >
              {TIMEFRAMES.map((tf) => (
                <option key={tf} value={tf}>{tf}</option>
              ))}
            </select>
            <button onClick={() => void load()} className="rounded-lg border border-slate-700 bg-navy-800 px-3 py-1.5 text-xs hover:bg-slate-800">
              Refresh
            </button>
          </div>
        }
      >
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-3">
            <label className="inline-flex items-center gap-1.5 text-slate-300">
              <input type="checkbox" checked={showEma} onChange={(e) => setShowEma(e.target.checked)} className="accent-sky-500" />
              EMA 20/50/200
            </label>
            <label className="inline-flex items-center gap-1.5 text-slate-300">
              <input type="checkbox" checked={showSr} onChange={(e) => setShowSr(e.target.checked)} className="accent-emerald-500" />
              Support / Resistance
            </label>
            <label className="inline-flex items-center gap-1.5 text-slate-300">
              <input type="checkbox" checked={showSmc} onChange={(e) => setShowSmc(e.target.checked)} className="accent-blue-500" />
              OB / FVG / PDH / PDL
            </label>
          </div>
          {chartData && (
            <div className="flex items-center gap-4 font-mono text-slate-300">
              <span>BID <strong className="text-emerald-400">{chartData.tick.bid.toFixed(5)}</strong></span>
              <span>ASK <strong className="text-red-400">{chartData.tick.ask.toFixed(5)}</strong></span>
              <span>SPREAD <strong className="text-sky-400">{chartData.tick.spread_pips.toFixed(2)}p</strong></span>
            </div>
          )}
        </div>

        {loading && <LoadingState message={`Fetching ${symbol} ${timeframe} candles...`} />}
        {error && <ErrorBanner message={error} onRetry={() => void load()} />}
        {!loading && !error && chartData && <MarketChart data={chartData} showEma={showEma} showSr={showSr} showSmc={showSmc} />}
      </Panel>
    </div>
  );
}

export function AIAnalysisPage({ symbols }: { symbols: string[] }) {
  const [symbol, setSymbol] = useState(symbols[0] ?? "EURUSD");
  const [data, setData] = useState<MarketIntelligenceResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (symbols.length > 0 && !symbols.includes(symbol)) {
      setSymbol(symbols[0]);
    }
  }, [symbols, symbol]);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await quantApi.getIntelligence(symbol));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to compute intelligence");
      setData(null);
    } finally {
      setLoading(false);
    }
  }, [symbol]);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-semibold">Unified Multi-Timeframe AI Analysis</h1>
          <p className="text-xs text-slate-400">H4 direction • H1 structure • M15 setup • M5 confirmation • DST sessions</p>
        </div>
        <div className="flex items-center gap-2">
          <select
            value={symbol}
            onChange={(e) => setSymbol(e.target.value)}
            className="rounded-lg border border-slate-700 bg-navy-900 px-3 py-1.5 font-mono text-xs"
          >
            {(symbols.length > 0 ? symbols : [symbol]).map((s) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
          <button onClick={() => void load()} className="rounded-lg border border-slate-700 bg-navy-800 px-3 py-1.5 text-xs hover:bg-slate-800">
            Analyze
          </button>
        </div>
      </div>

      {loading && <LoadingState message={`Analyzing ${symbol} across H4/H1/M15/M5...`} />}
      {error && <ErrorBanner message={error} onRetry={() => void load()} />}
      {!loading && !error && data && (
        <>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <KpiCard
              label="Market Direction"
              value={data.market_direction}
              tone={data.market_direction === "BULLISH" ? "positive" : data.market_direction === "BEARISH" ? "negative" : "neutral"}
              sublabel={`Session: ${data.session.primary_session}`}
            />
            <KpiCard label="Market Regime" value={data.market_regime} tone="info" sublabel={data.session.activity_level + " liquidity"} />
            <KpiCard label="Trend Strength" value={`${data.trend_strength.toFixed(1)} / 100`} sublabel={`Dealing Zone: ${data.liquidity_information.dealing_zone}`} />
            <KpiCard
              label="Trade Permission"
              value={data.should_trade ? "ALLOWED" : "NO TRADE"}
              tone={data.should_trade ? "positive" : "negative"}
              sublabel={`${data.no_trade_conditions.length} blocking condition(s)`}
            />
          </div>

          {data.no_trade_conditions.length > 0 && (
            <Panel title="NO TRADE Conditions Active">
              <ul className="list-disc space-y-1 pl-5 text-xs text-red-300">
                {data.no_trade_conditions.map((c, idx) => <li key={idx}>{c}</li>)}
              </ul>
            </Panel>
          )}

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <Panel title="Bullish Factors">
              {data.bullish_factors.length === 0 ? (
                <p className="text-xs text-slate-500">No bullish factors detected.</p>
              ) : (
                <ul className="space-y-1.5 text-xs text-emerald-300">
                  {data.bullish_factors.map((f, i) => <li key={i}>• {f}</li>)}
                </ul>
              )}
            </Panel>
            <Panel title="Bearish Factors">
              {data.bearish_factors.length === 0 ? (
                <p className="text-xs text-slate-500">No bearish factors detected.</p>
              ) : (
                <ul className="space-y-1.5 text-xs text-red-300">
                  {data.bearish_factors.map((f, i) => <li key={i}>• {f}</li>)}
                </ul>
              )}
            </Panel>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <Panel title="Market Structure by Timeframe">
              <div className="space-y-2 text-xs">
                {Object.entries(data.market_structure).map(([tf, ms]) => (
                  <div key={tf} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-navy-950/60 px-3 py-2">
                    <span className="font-mono font-semibold text-slate-200">{tf}</span>
                    <Badge variant={ms.bias === "BULLISH" ? "green" : ms.bias === "BEARISH" ? "red" : "neutral"}>{ms.bias}</Badge>
                    <span className="text-slate-400">{ms.phase}</span>
                    <span className="font-mono text-slate-500">{ms.recent_labels.join(" → ") || "—"}</span>
                  </div>
                ))}
              </div>
            </Panel>

            <Panel title="Strategy Suitability Matrix">
              <div className="space-y-1.5 text-xs">
                {data.strategy_suitability.map((s) => (
                  <div key={s.strategy_name} className="flex items-center justify-between gap-2 border-b border-slate-800/60 py-1.5">
                    <div>
                      <div className="font-medium text-slate-200">{s.strategy_name}</div>
                      <div className="text-[11px] text-slate-500">{s.reason}</div>
                    </div>
                    <Badge variant={s.suitable ? "green" : "neutral"}>
                      {s.suitable ? `FIT (${s.suitability_score.toFixed(0)})` : "UNSUITABLE"}
                    </Badge>
                  </div>
                ))}
              </div>
            </Panel>
          </div>
        </>
      )}
    </div>
  );
}

export function SignalsPage({ symbols }: { symbols: string[] }) {
  const [symbolFilter, setSymbolFilter] = useState<string>("");
  const [decisions, setDecisions] = useState<TradeDecisionItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await quantApi.getSignals(symbolFilter || undefined);
      setDecisions(res.decisions);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to evaluate signals");
      setDecisions([]);
    } finally {
      setLoading(false);
    }
  }, [symbolFilter]);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="space-y-4">
      <Panel
        title="AI Trading Signals & Decision Explanations"
        subtitle="Rule-engine + risk-validated BUY / SELL / NO TRADE decisions (signal-only inspection)"
        right={
          <div className="flex items-center gap-2">
            <select
              value={symbolFilter}
              onChange={(e) => setSymbolFilter(e.target.value)}
              className="rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1.5 font-mono text-xs"
            >
              <option value="">Top 4 Majors</option>
              {symbols.map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
            <button onClick={() => void load()} className="rounded-lg border border-slate-700 bg-navy-800 px-3 py-1.5 text-xs hover:bg-slate-800">
              Evaluate Now
            </button>
          </div>
        }
      >
        {loading && <LoadingState message="Evaluating multi-timeframe strategies & risk rules..." />}
        {error && <ErrorBanner message={error} onRetry={() => void load()} />}
        {!loading && !error && decisions.length === 0 && (
          <EmptyState title="No signal evaluations" detail="Click Evaluate Now when MT5 is connected." />
        )}
        {!loading && !error && decisions.length > 0 && (
          <div className="space-y-3">
            {decisions.map((d, idx) => (
              <div key={`${d.symbol}-${idx}`} className="rounded-xl border border-slate-800 bg-navy-950/70 p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <span className="font-mono text-base font-bold text-slate-100">{d.symbol}</span>
                    <Badge variant={d.action === "BUY" ? "green" : d.action === "SELL" ? "red" : "amber"}>
                      {d.action}
                    </Badge>
                    {d.selected_strategy && <Badge variant="blue">{d.selected_strategy}</Badge>}
                  </div>
                  {d.action !== "NO_TRADE" && (
                    <div className="flex flex-wrap gap-4 font-mono text-xs text-slate-300">
                      <span>Entry: <strong>{d.entry_price?.toFixed(5)}</strong></span>
                      <span>SL: <strong className="text-red-400">{d.sl_price?.toFixed(5)}</strong></span>
                      <span>TP: <strong className="text-emerald-400">{d.tp_price?.toFixed(5)}</strong></span>
                      <span>R:R: <strong className="text-sky-400">{d.risk_reward?.toFixed(2)}</strong></span>
                      <span>Lots: <strong>{d.lot_size?.toFixed(2)}</strong></span>
                    </div>
                  )}
                </div>
                {d.accepted_reasons && d.accepted_reasons.length > 0 && (
                  <div className="mt-2.5 text-xs text-emerald-300">
                    <strong>Accepted:</strong> {d.accepted_reasons.join(" • ")}
                  </div>
                )}
                {d.rejected_reasons && d.rejected_reasons.length > 0 && (
                  <div className="mt-2 text-xs text-slate-400">
                    <strong>Rejections:</strong> {d.rejected_reasons.slice(0, 4).join(" | ")}
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </Panel>
    </div>
  );
}

export function CandlestickScannerPage() {
  const [timeframes, setTimeframes] = useState("M15,H1,H4");
  const [records, setRecords] = useState<Array<Record<string, unknown>>>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await quantApi.scanCandlesticks(timeframes);
      setRecords(res.records);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Scanner failed");
      setRecords([]);
    } finally {
      setLoading(false);
    }
  }, [timeframes]);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <Panel
      title="Candlestick Pattern Scanner (39 Patterns)"
      subtitle="Causal completed-candle detection with trend, S/R context & confirmation status (Orders Generated: 0)"
      right={
        <div className="flex items-center gap-2">
          <input
            value={timeframes}
            onChange={(e) => setTimeframes(e.target.value)}
            className="w-32 rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1.5 font-mono text-xs"
          />
          <button onClick={() => void load()} className="rounded-lg border border-slate-700 bg-navy-800 px-3 py-1.5 text-xs hover:bg-slate-800">
            Scan Pairs
          </button>
        </div>
      }
    >
      {loading && <LoadingState message="Scanning Forex pairs for candlestick patterns..." />}
      {error && <ErrorBanner message={error} onRetry={() => void load()} />}
      {!loading && !error && records.length === 0 && (
        <EmptyState title="No recent patterns detected" detail="No qualifying patterns in the last 6 completed bars." />
      )}
      {!loading && !error && records.length > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-3">Timestamp (UTC)</th>
                <th className="py-2 pr-3">Pair</th>
                <th className="py-2 pr-3">TF</th>
                <th className="py-2 pr-3">Pattern</th>
                <th className="py-2 pr-3">Dir</th>
                <th className="py-2 pr-3 text-right">Close</th>
                <th className="py-2 pr-3 text-right">Strength</th>
                <th className="py-2 pr-3">Trend / S&R</th>
                <th className="py-2">Confirm</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono">
              {records.map((r, idx) => (
                <tr key={idx} className="hover:bg-navy-800/50">
                  <td className="py-2 pr-3 text-slate-400">{String(r.timestamp).slice(0, 16).replace("T", " ")}</td>
                  <td className="py-2 pr-3 font-semibold text-slate-100">{String(r.symbol)}</td>
                  <td className="py-2 pr-3">{String(r.timeframe)}</td>
                  <td className="py-2 pr-3 font-sans font-medium text-slate-200">{String(r.pattern_name)}</td>
                  <td className="py-2 pr-3">
                    <Badge variant={r.direction === "BULLISH" ? "green" : r.direction === "BEARISH" ? "red" : "neutral"}>
                      {String(r.direction)}
                    </Badge>
                  </td>
                  <td className="py-2 pr-3 text-right">{Number(r.close).toFixed(5)}</td>
                  <td className="py-2 pr-3 text-right text-sky-400">{Number(r.strength_score).toFixed(1)}</td>
                  <td className="py-2 pr-3 font-sans text-slate-400">{String(r.preceding_trend)} / {String(r.sr_context)}</td>
                  <td className="py-2">
                    <Badge variant={r.confirmation_status === "CONFIRMED" ? "green" : r.confirmation_status === "INVALIDATED" ? "red" : "amber"}>
                      {String(r.confirmation_status)}
                    </Badge>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}

export function SMCAnalysisPage({ symbols }: { symbols: string[] }) {
  const [symbol, setSymbol] = useState(symbols[0] ?? "EURUSD");
  const [timeframe, setTimeframe] = useState("H1");
  const [smc, setSmc] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (symbols.length > 0 && !symbols.includes(symbol)) {
      setSymbol(symbols[0]);
    }
  }, [symbols, symbol]);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setSmc(await quantApi.getSmc(symbol, timeframe));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load SMC analysis");
      setSmc(null);
    } finally {
      setLoading(false);
    }
  }, [symbol, timeframe]);

  useEffect(() => {
    void load();
  }, [load]);

  const obs = (smc?.order_blocks as Array<Record<string, unknown>>) ?? [];
  const fvgs = (smc?.fair_value_gaps as Array<Record<string, unknown>>) ?? [];
  const sweeps = (smc?.liquidity_sweeps as Array<Record<string, unknown>>) ?? [];

  return (
    <div className="space-y-4">
      <Panel
        title="Smart Money Concepts (SMC) Engine"
        subtitle="Order Blocks, Fair Value Gaps, Liquidity Sweeps, EQH/EGL, Premium/Discount, PDH/PDL/PWH/PWL"
        right={
          <div className="flex items-center gap-2">
            <select value={symbol} onChange={(e) => setSymbol(e.target.value)} className="rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1.5 font-mono text-xs">
              {(symbols.length > 0 ? symbols : [symbol]).map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
            <select value={timeframe} onChange={(e) => setTimeframe(e.target.value)} className="rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1.5 font-mono text-xs">
              {TIMEFRAMES.map((tf) => <option key={tf} value={tf}>{tf}</option>)}
            </select>
            <button onClick={() => void load()} className="rounded-lg border border-slate-700 bg-navy-800 px-3 py-1.5 text-xs">Refresh</button>
          </div>
        }
      >
        {loading && <LoadingState message="Computing non-repainting SMC zones..." />}
        {error && <ErrorBanner message={error} onRetry={() => void load()} />}
        {!loading && !error && smc && (
          <div className="space-y-4">
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <KpiCard label="Structure Bias" value={String(smc.structure_bias)} tone="info" />
              <KpiCard label="Dealing Zone" value={String(smc.current_zone)} />
              <KpiCard label="PDH / PDL" value={`${smc.pdh ? Number(smc.pdh).toFixed(5) : "—"} / ${smc.pdl ? Number(smc.pdl).toFixed(5) : "—"}`} />
              <KpiCard label="BOS / CHoCH" value={`${String(smc.bos_count)} / ${String(smc.choch_count)}`} />
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <div>
                <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">Order Blocks ({obs.length})</h3>
                <div className="space-y-2 text-xs">
                  {obs.length === 0 ? <p className="text-slate-500">None detected.</p> : obs.map((ob, i) => (
                    <div key={i} className="flex items-center justify-between rounded-lg border border-slate-800 bg-navy-950/60 px-3 py-2 font-mono">
                      <Badge variant={ob.direction === "BULLISH" ? "green" : "red"}>{String(ob.direction)}</Badge>
                      <span>{Number(ob.low).toFixed(5)} – {Number(ob.high).toFixed(5)}</span>
                      <Badge variant={ob.tradable ? "blue" : "neutral"}>
                        {ob.invalidated ? "INVALIDATED" : ob.mitigated ? "MITIGATED" : ob.tradable ? "TRADABLE" : "FILTERED"}
                      </Badge>
                    </div>
                  ))}
                </div>
              </div>
              <div>
                <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">Fair Value Gaps ({fvgs.length})</h3>
                <div className="space-y-2 text-xs">
                  {fvgs.length === 0 ? <p className="text-slate-500">None detected.</p> : fvgs.map((f, i) => (
                    <div key={i} className="flex items-center justify-between rounded-lg border border-slate-800 bg-navy-950/60 px-3 py-2 font-mono">
                      <Badge variant={f.direction === "BULLISH" ? "green" : "red"}>{String(f.direction)}</Badge>
                      <span>{Number(f.low).toFixed(5)} – {Number(f.high).toFixed(5)}</span>
                      <span className="text-slate-400">Fill {String(f.fill_pct)}%</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {sweeps.length > 0 && (
              <div>
                <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">Recent Liquidity Sweeps</h3>
                <div className="flex flex-wrap gap-2">
                  {sweeps.map((sw, i) => (
                    <Badge key={i} variant={sw.side === "SSL_SWEEP" ? "green" : "red"}>
                      {String(sw.side)} @ {Number(sw.swept_level).toFixed(5)} ({String(sw.source_kind)})
                    </Badge>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </Panel>
    </div>
  );
}

