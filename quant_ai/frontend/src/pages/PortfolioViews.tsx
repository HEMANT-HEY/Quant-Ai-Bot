import { useCallback, useEffect, useState } from "react";
import { ShieldAlert } from "lucide-react";
import { quantApi } from "../api/client";
import { Badge, EmptyState, ErrorBanner, KpiCard, LoadingState, Panel } from "../components/ui";
import type {
  BacktestReportEnvelope,
  OpenPositionItem,
  RiskStateResponse,
  StrategyRuntimeState,
  TradeHistoryItem,
} from "../types/quant";

export function StrategiesPage() {
  const [items, setItems] = useState<StrategyRuntimeState[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setItems(await quantApi.getStrategies());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load strategies");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const toggle = async (name: string, nextVal: boolean) => {
    try {
      setItems(await quantApi.toggleStrategy(name, nextVal));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to update strategy");
    }
  };

  return (
    <Panel title="Strategy Management (9 Modules)" subtitle="Enable/disable strategies and inspect regime compatibility & filters">
      {loading && <LoadingState />}
      {error && <ErrorBanner message={error} onRetry={() => void load()} />}
      {!loading && !error && (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
          {items.map((s) => (
            <div key={s.strategy_name} className="flex flex-col justify-between rounded-xl border border-slate-800 bg-navy-950/70 p-4">
              <div>
                <div className="flex items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-slate-100">{s.strategy_name}</h3>
                  <button
                    onClick={() => void toggle(s.strategy_name, !s.enabled)}
                    className={`rounded-md px-2.5 py-1 text-xs font-semibold ${
                      s.enabled ? "bg-emerald-500/20 text-emerald-400 border border-emerald-500/30" : "bg-slate-800 text-slate-400 border border-slate-700"
                    }`}
                  >
                    {s.enabled ? "ENABLED" : "DISABLED"}
                  </button>
                </div>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {s.compatible_regimes.map((r) => <Badge key={r} variant="blue">{r}</Badge>)}
                </div>
              </div>
              <div className="mt-3 grid grid-cols-3 gap-2 border-t border-slate-800/80 pt-2.5 font-mono text-[11px] text-slate-400">
                <span>TF: <strong className="text-slate-200">{s.primary_timeframe}</strong></span>
                <span>Min R:R: <strong className="text-slate-200">{s.min_risk_reward}</strong></span>
                <span>Spread≤<strong className="text-slate-200">{s.max_spread_pips}p</strong></span>
              </div>
            </div>
          ))}
        </div>
      )}
    </Panel>
  );
}

export function RiskManagementPage({ onOverviewRefresh }: { onOverviewRefresh: () => void }) {
  const [state, setState] = useState<RiskStateResponse | null>(null);
  const [form, setForm] = useState<Record<string, number>>({});
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await quantApi.getRisk();
      setState(res);
      setForm({
        risk_per_trade_pct: res.settings.risk_per_trade_pct,
        max_daily_loss_pct: res.settings.max_daily_loss_pct,
        max_total_drawdown_pct: res.settings.max_total_drawdown_pct,
        max_simultaneous_trades: res.settings.max_simultaneous_trades,
        max_aggregate_risk_pct: res.settings.max_aggregate_risk_pct,
        min_risk_reward: res.settings.min_risk_reward,
        max_spread_pips: res.settings.max_spread_pips,
        max_tick_age_seconds: res.settings.max_tick_age_seconds,
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load risk state");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const save = async () => {
    setSaving(true);
    setError(null);
    setMsg(null);
    try {
      const res = await quantApi.updateRisk(form);
      setState(res);
      setMsg("Risk parameters saved.");
      onOverviewRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to save risk settings");
    } finally {
      setSaving(false);
    }
  };

  const toggleEmergency = async () => {
    if (!state) return;
    try {
      const res = state.emergency_stop_active
        ? await quantApi.resetEmergencyStop()
        : await quantApi.triggerEmergencyStop("Dashboard operator emergency stop", false);
      setState(res);
      onOverviewRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Emergency control failed");
    }
  };

  return (
    <div className="space-y-4">
      {loading && <LoadingState />}
      {error && <ErrorBanner message={error} onRetry={() => void load()} />}
      {state && (
        <>
          <Panel
            title="Hard Emergency Stop & Loss-Recovery Locks"
            right={
              <button
                onClick={() => void toggleEmergency()}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-bold ${
                  state.emergency_stop_active
                    ? "bg-emerald-600 text-white hover:bg-emerald-500"
                    : "bg-red-600 text-white hover:bg-red-500"
                }`}
              >
                <ShieldAlert className="h-4 w-4" />
                {state.emergency_stop_active ? "RESET EMERGENCY STOP" : "TRIGGER EMERGENCY STOP"}
              </button>
            }
          >
            <div className="flex flex-wrap items-center gap-3 text-xs">
              <Badge variant={state.emergency_stop_active ? "red" : "green"}>
                EMERGENCY STOP: {state.emergency_stop_active ? "ACTIVE" : "INACTIVE"}
              </Badge>
              <Badge variant="neutral">MARTINGALE: {state.settings.martingale_enabled ? "ENABLED" : "PERMANENTLY DISABLED"}</Badge>
              <Badge variant="neutral">GRID LOSS RECOVERY: {state.settings.grid_recovery_enabled ? "ENABLED" : "PERMANENTLY DISABLED"}</Badge>
              {state.emergency_reason && <span className="text-red-300">Reason: {state.emergency_reason}</span>}
            </div>
          </Panel>

          <Panel title="Portfolio Risk Limits" subtitle="Risk engine always overrides AI/strategy signals">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {Object.entries(form).map(([k, v]) => (
                <label key={k} className="block space-y-1 text-xs">
                  <span className="text-slate-400">{k.replace(/_/g, " ").toUpperCase()}</span>
                  <input
                    type="number"
                    step="0.05"
                    value={v}
                    onChange={(e) => setForm((prev) => ({ ...prev, [k]: Number(e.target.value) }))}
                    className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 font-mono text-slate-100"
                  />
                </label>
              ))}
            </div>
            <div className="mt-4 flex items-center gap-3">
              <button
                disabled={saving}
                onClick={() => void save()}
                className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-500 disabled:opacity-50"
              >
                {saving ? "Saving..." : "Save Risk Rules"}
              </button>
              {msg && <span className="text-xs text-emerald-400">{msg}</span>}
            </div>
          </Panel>
        </>
      )}
    </div>
  );
}

export function OpenPositionsPage({ onOverviewRefresh }: { onOverviewRefresh: () => void }) {
  const [positions, setPositions] = useState<OpenPositionItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setPositions(await quantApi.getPositions());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load open positions");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const handleClose = async (ticket: number) => {
    try {
      await quantApi.closePosition(ticket);
      await load();
      onOverviewRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to close position");
    }
  };

  return (
    <Panel
      title="Open MT5 Positions"
      right={<button onClick={() => void load()} className="rounded-lg border border-slate-700 bg-navy-800 px-3 py-1.5 text-xs">Refresh</button>}
    >
      {loading && <LoadingState />}
      {error && <ErrorBanner message={error} onRetry={() => void load()} />}
      {!loading && !error && positions.length === 0 && (
        <EmptyState title="No open MT5 positions" detail="Open positions from your connected MT5 account appear here." />
      )}
      {!loading && !error && positions.length > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-3">Ticket</th>
                <th className="py-2 pr-3">Symbol</th>
                <th className="py-2 pr-3">Side</th>
                <th className="py-2 pr-3 text-right">Lots</th>
                <th className="py-2 pr-3 text-right">Open</th>
                <th className="py-2 pr-3 text-right">Current</th>
                <th className="py-2 pr-3 text-right">SL</th>
                <th className="py-2 pr-3 text-right">TP</th>
                <th className="py-2 pr-3 text-right">Profit</th>
                <th className="py-2 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono">
              {positions.map((p) => (
                <tr key={p.ticket}>
                  <td className="py-2 pr-3">#{p.ticket}</td>
                  <td className="py-2 pr-3 font-semibold">{p.symbol}</td>
                  <td className="py-2 pr-3"><Badge variant={p.side === "BUY" ? "green" : "red"}>{p.side}</Badge></td>
                  <td className="py-2 pr-3 text-right">{p.volume.toFixed(2)}</td>
                  <td className="py-2 pr-3 text-right">{p.price_open.toFixed(5)}</td>
                  <td className="py-2 pr-3 text-right">{p.price_current.toFixed(5)}</td>
                  <td className="py-2 pr-3 text-right text-red-400">{p.sl.toFixed(5)}</td>
                  <td className="py-2 pr-3 text-right text-emerald-400">{p.tp.toFixed(5)}</td>
                  <td className={`py-2 pr-3 text-right font-semibold ${p.profit >= 0 ? "text-emerald-400" : "text-red-400"}`}>
                    {p.profit >= 0 ? "+" : ""}{p.profit.toFixed(2)}
                  </td>
                  <td className="py-2 text-right">
                    <button
                      onClick={() => void handleClose(p.ticket)}
                      className="rounded border border-red-500/40 bg-red-500/15 px-2.5 py-1 text-[11px] text-red-300 hover:bg-red-500/30"
                    >
                      Close
                    </button>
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

export function TradeHistoryPage() {
  const [trades, setTrades] = useState<TradeHistoryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setTrades(await quantApi.getTrades());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load trade journal");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <Panel title="Immutable Trade Journal" subtitle="Every executed, rejected, and closed trade (losing trades are never omitted)">
      {loading && <LoadingState />}
      {error && <ErrorBanner message={error} onRetry={() => void load()} />}
      {!loading && !error && trades.length === 0 && (
        <EmptyState title="No trade journal entries yet" detail="Executed demo orders and reconciled closes are recorded here." />
      )}
      {!loading && !error && trades.length > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-3">ID</th>
                <th className="py-2 pr-3">Symbol</th>
                <th className="py-2 pr-3">Side</th>
                <th className="py-2 pr-3">Status</th>
                <th className="py-2 pr-3">Strategy</th>
                <th className="py-2 pr-3 text-right">Lots</th>
                <th className="py-2 pr-3 text-right">Entry</th>
                <th className="py-2 pr-3 text-right">Exit</th>
                <th className="py-2 pr-3 text-right">P/L</th>
                <th className="py-2">Exit Reason</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono">
              {trades.map((t) => (
                <tr key={t.id}>
                  <td className="py-2 pr-3 text-slate-400">{t.client_order_id}</td>
                  <td className="py-2 pr-3 font-semibold">{t.symbol}</td>
                  <td className="py-2 pr-3"><Badge variant={t.side === "BUY" ? "green" : "red"}>{t.side}</Badge></td>
                  <td className="py-2 pr-3"><Badge variant={t.status === "OPEN" ? "blue" : t.status === "CLOSED" ? "neutral" : "amber"}>{t.status}</Badge></td>
                  <td className="py-2 pr-3 font-sans">{t.strategy_name || "—"}</td>
                  <td className="py-2 pr-3 text-right">{t.lot_size.toFixed(2)}</td>
                  <td className="py-2 pr-3 text-right">{t.entry_price?.toFixed(5) ?? "—"}</td>
                  <td className="py-2 pr-3 text-right">{t.exit_price?.toFixed(5) ?? "—"}</td>
                  <td className={`py-2 pr-3 text-right font-semibold ${t.profit_loss >= 0 ? "text-emerald-400" : "text-red-400"}`}>
                    {t.profit_loss >= 0 ? "+" : ""}{t.profit_loss.toFixed(2)}
                  </td>
                  <td className="py-2 font-sans text-slate-400">{t.exit_reason ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}

export function BacktestingPage({ symbols }: { symbols: string[] }) {
  const [symbol, setSymbol] = useState(symbols[0] ?? "EURUSD");
  const [timeframe, setTimeframe] = useState("M15");
  const [dataSource, setDataSource] = useState("MT5_BROKER_HISTORY");
  const [spreadPips, setSpreadPips] = useState(1.2);
  const [commission, setCommission] = useState(7.0);
  const [slippagePips, setSlippagePips] = useState(0.2);
  const [reports, setReports] = useState<BacktestReportEnvelope[]>([]);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (symbols.length > 0 && !symbols.includes(symbol)) {
      setSymbol(symbols[0]);
    }
  }, [symbols, symbol]);

  useEffect(() => {
    void quantApi
      .getBacktestReports()
      .then(setReports)
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load backtest reports"));
  }, []);

  const run = async () => {
    setRunning(true);
    setError(null);
    try {
      const rep = await quantApi.runBacktest({
        symbol,
        timeframe,
        data_source: dataSource,
        bars: 320,
        in_sample_ratio: 0.65,
        commission_per_lot: commission,
        slippage_pips: slippagePips,
        spread_pips: spreadPips,
      });
      setReports((prev) => [rep, ...prev]);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Backtest run failed");
    } finally {
      setRunning(false);
    }
  };

  const latest = reports[0];

  return (
    <div className="space-y-4">
      <Panel title="Walk-Forward Backtesting Engine" subtitle="Chronological In-Sample / Out-of-Sample validation with realistic transaction costs">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-6">
          <label className="text-xs">
            <span className="text-slate-400">Symbol</span>
            <select value={symbol} onChange={(e) => setSymbol(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-2 font-mono">
              {(symbols.length > 0 ? symbols : [symbol]).map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
          </label>
          <label className="text-xs">
            <span className="text-slate-400">Timeframe</span>
            <select value={timeframe} onChange={(e) => setTimeframe(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-2 font-mono">
              <option value="M15">M15</option>
              <option value="H1">H1</option>
            </select>
          </label>
          <label className="text-xs">
            <span className="text-slate-400">Data Source</span>
            <select value={dataSource} onChange={(e) => setDataSource(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-2 text-xs">
              <option value="MT5_BROKER_HISTORY">MT5 Broker History (Live/Historical)</option>
            </select>
          </label>
          <label className="text-xs">
            <span className="text-slate-400">Spread (pips)</span>
            <input type="number" step="0.1" value={spreadPips} onChange={(e) => setSpreadPips(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-2 font-mono" />
          </label>
          <label className="text-xs">
            <span className="text-slate-400">Commission ($/lot)</span>
            <input type="number" step="0.5" value={commission} onChange={(e) => setCommission(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-2 font-mono" />
          </label>
          <label className="text-xs">
            <span className="text-slate-400">Slippage (pips)</span>
            <input type="number" step="0.1" value={slippagePips} onChange={(e) => setSlippagePips(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-2 font-mono" />
          </label>
        </div>
        <div className="mt-4 flex items-center gap-3">
          <button
            disabled={running}
            onClick={() => void run()}
            className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-500 disabled:opacity-50"
          >
            {running ? "Running Walk-Forward..." : "Run Backtest & OOS Validation"}
          </button>
        </div>
        {error && <div className="mt-3"><ErrorBanner message={error} /></div>}
      </Panel>

      {!latest ? (
        <EmptyState title="No backtest reports yet" detail="Run a walk-forward backtest on live MT5 broker OHLC history." />
      ) : (
        <Panel
          title={`Report ${latest.report_id} — ${latest.symbol} (${latest.timeframe})`}
          subtitle={latest.disclaimer}
          right={
            <div className="flex items-center gap-2">
              <Badge variant={latest.data_source === "MT5_BROKER_HISTORY" ? "blue" : "amber"}>{latest.data_source}</Badge>
              <Badge variant={latest.passed_oos_validation ? "green" : "red"}>
                {latest.passed_oos_validation ? "OOS VALIDATED" : "OOS REJECTED"}
              </Badge>
            </div>
          }
        >
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-6">
            <KpiCard label="Full Net P/L" value={`$${latest.full_metrics.net_profit.toFixed(2)}`} tone={latest.full_metrics.net_profit >= 0 ? "positive" : "negative"} />
            <KpiCard label="Full Trades" value={String(latest.full_metrics.total_trades)} sublabel={`Win ${latest.full_metrics.win_rate_pct.toFixed(1)}%`} />
            <KpiCard label="Profit Factor" value={latest.full_metrics.profit_factor.toFixed(2)} />
            <KpiCard label="Max Drawdown" value={`${latest.full_metrics.max_drawdown_pct.toFixed(2)}%`} />
            <KpiCard label="OOS Net P/L" value={`$${latest.out_of_sample_metrics.net_profit.toFixed(2)}`} tone={latest.out_of_sample_metrics.net_profit >= 0 ? "positive" : "negative"} sublabel={`OOS Trades: ${latest.out_of_sample_metrics.total_trades}`} />
            <KpiCard label="Costs (Comm+Spr+Slip)" value={`$${(latest.full_metrics.total_commission + latest.full_metrics.total_spread_cost + latest.full_metrics.total_slippage_cost).toFixed(2)}`} />
          </div>
          {latest.rejection_reasons.length > 0 && (
            <div className="mt-3 text-xs text-red-300">
              <strong>OOS Rejection Reasons:</strong> {latest.rejection_reasons.join(" | ")}
            </div>
          )}
        </Panel>
      )}
    </div>
  );
}

