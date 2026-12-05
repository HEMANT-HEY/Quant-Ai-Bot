import { useCallback, useEffect, useState } from "react";
import { getApiBaseUrl, quantApi, setApiBaseUrl } from "../api/client";
import { Badge, EmptyState, ErrorBanner, KpiCard, LoadingState, Panel } from "../components/ui";
import type { AIStatusReport } from "../types/quant";

export function AIPerformancePage() {
  const [ai, setAi] = useState<AIStatusReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setAi(await quantApi.getAiPerformance());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load AI status");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="space-y-4">
      {loading && <LoadingState />}
      {error && <ErrorBanner message={error} onRetry={() => void load()} />}
      {ai && (
        <>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <KpiCard label="AI Inference Mode" value={ai.ml_inference_active ? "HYBRID ML" : "RULES ONLY"} tone={ai.ml_inference_active ? "positive" : "warn"} />
            <KpiCard label="Active Version" value={ai.active_model_version} tone="info" />
            <KpiCard label="Validated Models" value={String(ai.models.filter((m) => m.oos_validated).length)} sublabel={`Total registered: ${ai.models.length}`} />
          </div>

          <Panel title="Model Governance & Calibration Registry" subtitle={ai.governance_note}>
            <div className="mb-3 flex flex-wrap gap-2">
              {ai.supported_algorithms.map((a) => <Badge key={a} variant="blue">{a}</Badge>)}
            </div>
            {ai.models.length === 0 ? (
              <EmptyState
                title="No trained ML models deployed yet"
                detail="Only out-of-sample validated & probability-calibrated models appear here. No fake accuracy numbers are displayed."
              />
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-2 pr-3">Model</th>
                      <th className="py-2 pr-3">Algorithm</th>
                      <th className="py-2 pr-3">Version</th>
                      <th className="py-2 pr-3">Calibrated</th>
                      <th className="py-2 pr-3">OOS Validated</th>
                      <th className="py-2 pr-3 text-right">OOS AUC</th>
                      <th className="py-2 text-right">Brier</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 font-mono">
                    {ai.models.map((m) => (
                      <tr key={m.model_id}>
                        <td className="py-2 pr-3 font-sans">{m.model_name}</td>
                        <td className="py-2 pr-3">{m.algorithm}</td>
                        <td className="py-2 pr-3">{m.version}</td>
                        <td className="py-2 pr-3"><Badge variant={m.calibrated ? "green" : "amber"}>{m.calibrated ? (m.calibration_method ?? "YES") : "NO"}</Badge></td>
                        <td className="py-2 pr-3"><Badge variant={m.oos_validated ? "green" : "red"}>{m.oos_validated ? "PASSED" : "UNVALIDATED"}</Badge></td>
                        <td className="py-2 pr-3 text-right">{m.oos_roc_auc?.toFixed(3) ?? "—"}</td>
                        <td className="py-2 text-right">{m.oos_brier_score?.toFixed(4) ?? "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Panel>
        </>
      )}
    </div>
  );
}

export function MT5AccountPage({ onOverviewRefresh }: { onOverviewRefresh: () => void }) {
  const [status, setStatus] = useState<Record<string, unknown> | null>(null);
  const [login, setLogin] = useState("");
  const [password, setPassword] = useState("");
  const [server, setServer] = useState("");
  const [terminalPath, setTerminalPath] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await quantApi.getMt5Status();
      setStatus(res);
      if (res.configured_login) setLogin(String(res.configured_login));
      if (res.configured_server) setServer(String(res.configured_server));
      if (res.configured_terminal_path) setTerminalPath(String(res.configured_terminal_path));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load MT5 status");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const handleConnect = async () => {
    const trimmedLogin = login.trim();
    if (trimmedLogin && !/^\d+$/.test(trimmedLogin)) {
      setError("MT5 Login must be digits only (your numeric MT5 Account ID, not an email address).");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const res = await quantApi.connectMt5({
        login: trimmedLogin ? Number(trimmedLogin) : null,
        password: password || undefined,
        server: server.trim() || undefined,
        terminal_path: terminalPath.trim() || undefined,
      });
      setStatus(res);
      setPassword("");
      onOverviewRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "MT5 connection failed");
    } finally {
      setBusy(false);
    }
  };

  const handleDisconnect = async () => {
    setBusy(true);
    setError(null);
    try {
      setStatus(await quantApi.disconnectMt5());
      onOverviewRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to disconnect MT5");
    } finally {
      setBusy(false);
    }
  };

  const health = (status?.health as Record<string, unknown>) ?? {};
  const account = (status?.account as Record<string, unknown> | null) ?? null;

  return (
    <div className="space-y-4">
      {loading && <LoadingState />}
      {error && <ErrorBanner message={error} onRetry={() => void load()} />}
      {status && (
        <>
          <Panel
            title="MetaTrader 5 Terminal Connection"
            subtitle="Default mode is DEMO_AUTO. Passwords are kept in memory/env and never returned in API responses."
            right={
              <Badge variant={health.connected ? "green" : "red"}>
                {health.connected ? "CONNECTED" : "DISCONNECTED"}
              </Badge>
            }
          >
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <label className="text-xs">
                <span className="text-slate-400">MT5 Login</span>
                <input value={login} onChange={(e) => setLogin(e.target.value)} placeholder="Demo Account ID" className="mt-1 w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 font-mono" />
              </label>
              <label className="text-xs">
                <span className="text-slate-400">Password (write-only)</span>
                <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} placeholder={status.password_configured ? "Configured (leave blank to reuse)" : "Enter demo password"} className="mt-1 w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 font-mono" />
              </label>
              <label className="text-xs">
                <span className="text-slate-400">Broker Server</span>
                <input value={server} onChange={(e) => setServer(e.target.value)} placeholder="MetaQuotes-Demo" className="mt-1 w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 font-mono" />
              </label>
              <label className="text-xs">
                <span className="text-slate-400">terminal64.exe Path (optional)</span>
                <input value={terminalPath} onChange={(e) => setTerminalPath(e.target.value)} placeholder="C:\\Program Files\\XM Global MT5\\terminal64.exe (or blank to auto-detect)" className="mt-1 w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 font-mono" />
              </label>
            </div>
            <div className="mt-4 flex flex-wrap items-center gap-3">
              <button disabled={busy} onClick={() => void handleConnect()} className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-500 disabled:opacity-50">
                {busy ? "Connecting..." : "Connect MT5 Terminal"}
              </button>
              <button disabled={busy} onClick={() => void handleDisconnect()} className="rounded-lg border border-slate-700 bg-navy-800 px-4 py-2 text-xs text-slate-200 hover:bg-slate-800">
                Disconnect
              </button>
              {health.last_error_message ? (
                <span className="text-xs text-amber-400">{String(health.last_error_message)}</span>
              ) : null}
            </div>
          </Panel>

          {account && (
            <Panel title="Verified Broker Account Details">
              <div className="grid grid-cols-2 gap-3 font-mono text-xs sm:grid-cols-4">
                <div><span className="text-slate-400">Login:</span> {String(account.login)}</div>
                <div><span className="text-slate-400">Mode:</span> <Badge variant={account.is_demo ? "green" : "red"}>{String(account.trade_mode)}</Badge></div>
                <div><span className="text-slate-400">Balance:</span> ${Number(account.balance).toFixed(2)}</div>
                <div><span className="text-slate-400">Equity:</span> ${Number(account.equity).toFixed(2)}</div>
              </div>
            </Panel>
          )}
        </>
      )}
    </div>
  );
}

export function SystemLogsPage() {
  const [audits, setAudits] = useState<Array<Record<string, unknown>>>([]);
  const [fileTail, setFileTail] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await quantApi.getLogs(120);
      setAudits(res.audit_logs);
      setFileTail(res.file_tail);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load logs");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="space-y-4">
      <Panel
        title="System & Audit Logs"
        right={<button onClick={() => void load()} className="rounded-lg border border-slate-700 bg-navy-800 px-3 py-1.5 text-xs">Refresh</button>}
      >
        {loading && <LoadingState />}
        {error && <ErrorBanner message={error} onRetry={() => void load()} />}
        {!loading && !error && (
          <div className="space-y-4">
            {audits.length === 0 ? (
              <EmptyState title="No audit logs recorded yet" detail="Orders, risk updates, reconnections, and emergency events appear here." />
            ) : (
              <div className="max-h-80 space-y-1.5 overflow-y-auto font-mono text-xs">
                {audits.map((a, i) => (
                  <div key={i} className="flex flex-wrap items-center gap-2 rounded border border-slate-800/80 bg-navy-950/60 px-3 py-1.5">
                    <span className="text-slate-500">{String(a.timestamp_utc).slice(0, 19).replace("T", " ")}</span>
                    <Badge variant={a.severity === "CRITICAL" || a.severity === "ERROR" ? "red" : a.severity === "WARNING" ? "amber" : "blue"}>
                      {String(a.event_type)}
                    </Badge>
                    <span className="font-sans text-slate-200">{String(a.message)}</span>
                  </div>
                ))}
              </div>
            )}

            {fileTail.length > 0 && (
              <div>
                <h3 className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">Log File Tail</h3>
                <pre className="max-h-56 overflow-auto rounded-lg border border-slate-800 bg-navy-950 p-3 font-mono text-[11px] text-slate-400">
                  {fileTail.join("\n")}
                </pre>
              </div>
            )}
          </div>
        )}
      </Panel>
    </div>
  );
}

export function TelegramSettingsPage() {
  const [cfg, setCfg] = useState<Record<string, unknown> | null>(null);
  const [botToken, setBotToken] = useState("");
  const [chatId, setChatId] = useState("");
  const [enabled, setEnabled] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await quantApi.getTelegram();
      setCfg(res);
      setEnabled(Boolean(res.enabled));
      setChatId(String(res.chat_id ?? ""));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load Telegram config");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const save = async () => {
    setError(null);
    setStatusMsg(null);
    try {
      const updated = await quantApi.updateTelegram({
        enabled,
        chat_id: chatId,
        ...(botToken ? { bot_token: botToken } : {}),
      });
      setCfg(updated);
      setBotToken("");
      setStatusMsg("Telegram configuration updated.");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to update Telegram config");
    }
  };

  const sendTest = async () => {
    setError(null);
    setStatusMsg(null);
    try {
      const res = await quantApi.testTelegram();
      if (res.sent) setStatusMsg("Test Telegram alert delivered.");
      else setError(String(res.error ?? "Failed to send Telegram alert"));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to send Telegram test alert");
    }
  };

  return (
    <Panel title="Telegram Alerting" subtitle="Optional real-time alerts (passwords and secrets are never transmitted)">
      {loading && <LoadingState />}
      {error && <div className="mb-3"><ErrorBanner message={error} /></div>}
      {cfg && (
        <div className="space-y-4">
          <label className="inline-flex items-center gap-2 text-xs text-slate-200">
            <input type="checkbox" checked={enabled} onChange={(e) => setEnabled(e.target.checked)} className="accent-blue-500" />
            Enable Telegram Bot Notifications
          </label>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <label className="text-xs">
              <span className="text-slate-400">Bot Token (write-only)</span>
              <input type="password" value={botToken} onChange={(e) => setBotToken(e.target.value)} placeholder={cfg.bot_token_configured ? "Configured (leave blank to keep)" : "123456:ABC..."} className="mt-1 w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 font-mono" />
            </label>
            <label className="text-xs">
              <span className="text-slate-400">Chat ID</span>
              <input value={chatId} onChange={(e) => setChatId(e.target.value)} placeholder="-1001234567890" className="mt-1 w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 font-mono" />
            </label>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <button onClick={() => void save()} className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-500">Save Settings</button>
            <button onClick={() => void sendTest()} className="rounded-lg border border-slate-700 bg-navy-800 px-4 py-2 text-xs text-slate-200 hover:bg-slate-800">Send Test Alert</button>
            {statusMsg && <span className="text-xs text-emerald-400">{statusMsg}</span>}
          </div>
        </div>
      )}
    </Panel>
  );
}

export function EconomicCalendarPage() {
  const [data, setData] = useState<Record<string, unknown> | null>(null);
  const [title, setTitle] = useState("");
  const [currency, setCurrency] = useState("USD");
  const [category, setCategory] = useState("NFP");
  const [impact, setImpact] = useState("HIGH");
  const [scheduledUtc, setScheduledUtc] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await quantApi.getCalendar());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load economic calendar");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const addEvent = async () => {
    if (!title || !scheduledUtc) return;
    setError(null);
    try {
      setData(await quantApi.addCalendarEvent({ title, currency, category, impact, scheduled_utc: scheduledUtc }));
      setTitle("");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to add event");
    }
  };

  const events = (data?.events as Array<Record<string, unknown>>) ?? [];
  const policy = (data?.policy as Record<string, unknown>) ?? {};

  return (
    <div className="space-y-4">
      {loading && <LoadingState />}
      {error && <ErrorBanner message={error} onRetry={() => void load()} />}
      {data && (
        <>
          <Panel
            title="Economic Calendar & Blackout Policy"
            subtitle="Events are never invented; add verified macro releases or require an active calendar feed"
            right={
              <Badge variant={data.calendar_available ? "green" : "amber"}>
                {data.calendar_available ? "FEED AVAILABLE" : "FEED UNAVAILABLE"}
              </Badge>
            }
          >
            <div className="mb-4 flex flex-wrap gap-3 text-xs text-slate-300">
              <span>Pre-Event Blackout: <strong className="font-mono">{String(policy.pre_event_minutes)}m</strong></span>
              <span>Post-Event Blackout: <strong className="font-mono">{String(policy.post_event_minutes)}m</strong></span>
              <label className="inline-flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={Boolean(policy.require_calendar_data)}
                  onChange={(e) =>
                    void quantApi
                      .updateCalendarPolicy({ require_calendar_data: e.target.checked })
                      .then(setData)
                      .catch((err) => setError(err instanceof Error ? err.message : "Failed to update calendar policy"))
                  }
                  className="accent-blue-500"
                />
                Block entries if calendar feed unavailable
              </label>
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-5">
              <input value={title} onChange={(e) => setTitle(e.target.value)} placeholder="Event title (e.g. US CPI)" className="rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-2 text-xs sm:col-span-2" />
              <input value={currency} onChange={(e) => setCurrency(e.target.value)} placeholder="USD" className="rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-2 font-mono text-xs" />
              <select value={category} onChange={(e) => setCategory(e.target.value)} className="rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-2 text-xs">
                {["CPI", "NFP", "FOMC", "INTEREST_RATE", "GDP", "UNEMPLOYMENT", "INFLATION", "CENTRAL_BANK", "OTHER"].map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>
              <select value={impact} onChange={(e) => setImpact(e.target.value)} className="rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-2 text-xs">
                <option value="HIGH">HIGH</option>
                <option value="MEDIUM">MEDIUM</option>
                <option value="LOW">LOW</option>
              </select>
            </div>
            <div className="mt-2 flex flex-wrap items-center gap-2">
              <input
                value={scheduledUtc}
                onChange={(e) => setScheduledUtc(e.target.value)}
                placeholder="2026-12-05T13:30:00Z"
                className="w-64 rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-2 font-mono text-xs"
              />
              <button onClick={() => void addEvent()} className="rounded-lg bg-blue-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-500">
                Add Event
              </button>
            </div>
          </Panel>

          <Panel title={`Scheduled Events (${events.length})`}>
            {events.length === 0 ? (
              <EmptyState title="No economic events registered" detail="Add scheduled macro releases above to activate pre/post-event blackouts." />
            ) : (
              <div className="space-y-2 text-xs">
                {events.map((ev) => (
                  <div key={String(ev.event_id)} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-navy-950/60 px-3 py-2">
                    <div className="flex items-center gap-2">
                      <Badge variant={ev.impact === "HIGH" ? "red" : "amber"}>{String(ev.impact)}</Badge>
                      <span className="font-mono font-bold text-slate-200">{String(ev.currency)}</span>
                      <span>{String(ev.title)}</span>
                    </div>
                    <div className="flex items-center gap-3 font-mono text-slate-400">
                      <span>{String(ev.scheduled_utc)}</span>
                      <button
                        onClick={() =>
                          void quantApi
                            .deleteCalendarEvent(String(ev.event_id))
                            .then(setData)
                            .catch((err) => setError(err instanceof Error ? err.message : "Failed to remove event"))
                        }
                        className="text-red-400 hover:text-red-300"
                      >
                        Remove
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Panel>
        </>
      )}
    </div>
  );
}

export function GeneralSettingsPage({ onOverviewRefresh }: { onOverviewRefresh: () => void }) {
  const [settings, setSettings] = useState<Record<string, unknown> | null>(null);
  const [symbolsText, setSymbolsText] = useState("");
  const [logLevel, setLogLevel] = useState("INFO");
  const [msg, setMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [backendUrl, setBackendUrl] = useState(getApiBaseUrl);
  const [backendMsg, setBackendMsg] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await quantApi.getSettings();
      setSettings(res);
      setSymbolsText(((res.symbols as string[]) ?? []).join(", "));
      setLogLevel(String(res.log_level ?? "INFO"));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load settings");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const save = async () => {
    setError(null);
    setMsg(null);
    try {
      const res = await quantApi.updateSettings({ symbols: symbolsText, log_level: logLevel });
      setSettings(res);
      setMsg("General settings saved.");
      onOverviewRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to save settings");
    }
  };

  const applyBackendUrl = () => {
    const saved = setApiBaseUrl(backendUrl);
    setBackendUrl(saved);
    setBackendMsg(saved ? `Backend URL saved (${saved}). Reconnecting...` : "Cleared custom backend URL (using same-origin).");
    onOverviewRefresh();
    void load();
  };

  return (
    <div className="space-y-4">
      <Panel
        title="Backend API Connection (GitHub Pages / Remote UI)"
        subtitle="Leave blank when served locally by FastAPI. Set your HTTPS tunnel URL (e.g. Cloudflare Tunnel) when viewing via github.io."
      >
        <div className="flex flex-col gap-2 sm:flex-row sm:items-end">
          <label className="flex-1 text-xs">
            <span className="text-slate-400">FastAPI Base URL</span>
            <input
              value={backendUrl}
              onChange={(e) => setBackendUrl(e.target.value)}
              placeholder="https://your-tunnel.trycloudflare.com"
              className="mt-1 w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 font-mono"
            />
          </label>
          <button
            onClick={applyBackendUrl}
            className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-500"
          >
            Save & Connect
          </button>
          <button
            onClick={() => {
              setBackendUrl("");
              setApiBaseUrl("");
              setBackendMsg("Cleared custom backend URL.");
              onOverviewRefresh();
            }}
            className="rounded-lg border border-slate-700 bg-navy-800 px-3 py-2 text-xs text-slate-300 hover:bg-slate-800"
          >
            Reset
          </button>
        </div>
        {backendMsg && <p className="mt-2 text-xs text-emerald-400">{backendMsg}</p>}
      </Panel>

      <Panel title="General Platform Settings" subtitle="Trading universe, logging level, and live-mode protection status">
        {loading && <LoadingState />}
        {error && <div className="mb-3"><ErrorBanner message={error} onRetry={() => void load()} /></div>}
        {settings && (
          <div className="space-y-4">
            <div className="flex flex-wrap gap-2 text-xs">
              <Badge variant="blue">Mode: {String(settings.trading_mode)}</Badge>
              <Badge variant={settings.live_trading_enabled ? "red" : "green"}>
                Live Trading: {settings.live_trading_enabled ? "ENABLED" : "DISABLED (SAFE)"}
              </Badge>
              <Badge variant="neutral">Database: {String(settings.database_backend)}</Badge>
              <Badge variant="neutral">Magic: {String(settings.magic_number)}</Badge>
            </div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <label className="text-xs">
                <span className="text-slate-400">Monitored Forex Pairs (comma-separated)</span>
                <input value={symbolsText} onChange={(e) => setSymbolsText(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 font-mono" />
              </label>
              <label className="text-xs">
                <span className="text-slate-400">Log Level</span>
                <select value={logLevel} onChange={(e) => setLogLevel(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 font-mono">
                  {["DEBUG", "INFO", "WARNING", "ERROR"].map((l) => <option key={l} value={l}>{l}</option>)}
                </select>
              </label>
            </div>
            <div className="flex items-center gap-3">
              <button onClick={() => void save()} className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-500">Save General Settings</button>
              {msg && <span className="text-xs text-emerald-400">{msg}</span>}
            </div>
          </div>
        )}
      </Panel>
    </div>
  );
}

