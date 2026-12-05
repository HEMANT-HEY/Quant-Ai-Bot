import { useEffect, useRef, useState } from "react";
import type {
  AIStatusReport,
  BacktestReportEnvelope,
  ChartBundle,
  MarketIntelligenceResponse,
  OpenPositionItem,
  OverviewResponse,
  RiskStateResponse,
  StrategyRuntimeState,
  TradeDecisionItem,
  TradeHistoryItem,
} from "../types/quant";

const API_BASE_STORAGE_KEY = "quant_ai_api_base";

function normalizeBaseUrl(raw: string): string {
  return raw.trim().replace(/\/+$/, "");
}

export function getApiBaseUrl(): string {
  if (typeof window !== "undefined") {
    const params = new URLSearchParams(window.location.search);
    if (params.has("api")) {
      const fromQuery = normalizeBaseUrl(params.get("api") ?? "");
      if (fromQuery) {
        window.localStorage.setItem(API_BASE_STORAGE_KEY, fromQuery);
      } else {
        window.localStorage.removeItem(API_BASE_STORAGE_KEY);
      }
      return fromQuery;
    }
    const stored = normalizeBaseUrl(window.localStorage.getItem(API_BASE_STORAGE_KEY) ?? "");
    if (stored) return stored;
  }
  const envBase = normalizeBaseUrl((import.meta.env?.VITE_API_BASE_URL as string | undefined) ?? "");
  return envBase;
}

export function setApiBaseUrl(url: string): string {
  const normalized = normalizeBaseUrl(url);
  if (typeof window !== "undefined") {
    if (normalized) {
      window.localStorage.setItem(API_BASE_STORAGE_KEY, normalized);
    } else {
      window.localStorage.removeItem(API_BASE_STORAGE_KEY);
    }
  }
  return normalized;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const method = (init?.method ?? "GET").toUpperCase();
  const base = getApiBaseUrl();
  const fullUrl = base ? `${base}${url}` : url;
  let res: Response;
  try {
    res = await fetch(fullUrl, {
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
      ...init,
    });
  } catch (err) {
    const reason = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
    throw new Error(`${method} ${fullUrl} network error: ${reason}`);
  }
  if (!res.ok) {
    const rawText = await res.text();
    let detail = rawText.trim();
    let isJsonDetail = false;
    if (detail) {
      try {
        const errBody = JSON.parse(detail) as { detail?: unknown; message?: unknown };
        if (errBody?.detail) {
          detail = typeof errBody.detail === "string" ? errBody.detail : JSON.stringify(errBody.detail);
          isJsonDetail = true;
        } else if (errBody?.message) {
          detail = String(errBody.message);
          isJsonDetail = true;
        }
      } catch {
        const titleMatch = detail.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
        const stripped = detail
          .replace(/<style[\s\S]*?<\/style>/gi, " ")
          .replace(/<script[\s\S]*?<\/script>/gi, " ")
          .replace(/<[^>]+>/g, " ")
          .replace(/&middot;/g, "·")
          .replace(/&amp;/g, "&")
          .replace(/&lt;/g, "<")
          .replace(/&gt;/g, ">")
          .replace(/&quot;/g, '"')
          .replace(/&#39;/g, "'")
          .replace(/\s+/g, " ")
          .trim();
        const title = titleMatch?.[1]?.replace(/&middot;/g, "·").replace(/\s+/g, " ").trim();
        detail = (title || stripped).slice(0, 200);
        if (res.status === 404 && !base && window.location.hostname.endsWith(".github.io")) {
          detail = `${detail || "Page not found"} — GitHub Pages serves static UI files only. Open http://127.0.0.1:8000 on your PC or set an HTTPS FastAPI backend URL in General Settings (?api=https://...).`;
        }
      }
    }
    if (isJsonDetail && res.status === 503) {
      throw new Error(`${detail} (HTTP 503)`);
    }
    const statusLabel = `${res.status}${res.statusText ? ` ${res.statusText}` : ""}`;
    throw new Error(detail ? `${method} ${url} -> HTTP ${statusLabel}: ${detail}` : `${method} ${url} -> HTTP ${statusLabel}`);
  }
  return (await res.json()) as T;
}

export const quantApi = {
  getOverview: () => requestJson<OverviewResponse>("/api/overview"),
  getChart: (symbol: string, timeframe: string, count = 180) =>
    requestJson<ChartBundle>(
      `/api/market/chart?symbol=${encodeURIComponent(symbol)}&timeframe=${encodeURIComponent(timeframe)}&count=${count}`
    ),
  getIntelligence: (symbol: string) =>
    requestJson<MarketIntelligenceResponse>(`/api/intelligence?symbol=${encodeURIComponent(symbol)}`),
  getSignals: (symbol?: string) =>
    requestJson<{ evaluated_at_utc: string; decisions: TradeDecisionItem[] }>(
      symbol ? `/api/signals?symbol=${encodeURIComponent(symbol)}` : "/api/signals"
    ),
  scanCandlesticks: (timeframes = "M15,H1,H4") =>
    requestJson<{
      scanned_at_utc: string;
      total_signals: number;
      orders_generated: number;
      errors: Record<string, string>;
      records: Array<Record<string, unknown>>;
    }>(`/api/candlesticks/scan?timeframes=${encodeURIComponent(timeframes)}`),
  getSmc: (symbol: string, timeframe: string) =>
    requestJson<Record<string, unknown>>(
      `/api/smc?symbol=${encodeURIComponent(symbol)}&timeframe=${encodeURIComponent(timeframe)}`
    ),
  getStrategies: () => requestJson<StrategyRuntimeState[]>("/api/strategies"),
  toggleStrategy: (name: string, enabled: boolean) =>
    requestJson<StrategyRuntimeState[]>(`/api/strategies/${encodeURIComponent(name)}`, {
      method: "PUT",
      body: JSON.stringify({ enabled }),
    }),
  getRisk: () => requestJson<RiskStateResponse>("/api/risk"),
  updateRisk: (updates: Record<string, number>) =>
    requestJson<RiskStateResponse>("/api/risk", {
      method: "PUT",
      body: JSON.stringify(updates),
    }),
  triggerEmergencyStop: (reason: string, closePositions = false) =>
    requestJson<RiskStateResponse>("/api/emergency-stop", {
      method: "POST",
      body: JSON.stringify({ reason, close_positions: closePositions }),
    }),
  resetEmergencyStop: () =>
    requestJson<RiskStateResponse>("/api/emergency-stop/reset", { method: "POST" }),
  getPositions: () => requestJson<OpenPositionItem[]>("/api/positions"),
  closePosition: (ticket: number) =>
    requestJson<Record<string, unknown>>(`/api/positions/${ticket}/close`, { method: "POST" }),
  getTrades: () => requestJson<TradeHistoryItem[]>("/api/trades"),
  runBacktest: (payload: {
    symbol: string;
    timeframe: string;
    data_source: string;
    bars: number;
    in_sample_ratio: number;
    commission_per_lot: number;
    slippage_pips: number;
    spread_pips: number;
  }) =>
    requestJson<BacktestReportEnvelope>("/api/backtest/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getBacktestReports: () => requestJson<BacktestReportEnvelope[]>("/api/backtest/reports"),
  getAiPerformance: () => requestJson<AIStatusReport>("/api/ai/performance"),
  getMt5Status: () => requestJson<Record<string, unknown>>("/api/mt5/status"),
  connectMt5: (payload: {
    login?: number | null;
    password?: string;
    server?: string;
    terminal_path?: string;
  }) =>
    requestJson<Record<string, unknown>>("/api/mt5/connect", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  disconnectMt5: () => requestJson<Record<string, unknown>>("/api/mt5/disconnect", { method: "POST" }),
  getLogs: (limit = 100) =>
    requestJson<{ audit_logs: Array<Record<string, unknown>>; file_tail: string[] }>(
      `/api/logs?limit=${limit}`
    ),
  getTelegram: () => requestJson<Record<string, unknown>>("/api/telegram"),
  updateTelegram: (payload: Record<string, unknown>) =>
    requestJson<Record<string, unknown>>("/api/telegram", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  testTelegram: () => requestJson<Record<string, unknown>>("/api/telegram/test", { method: "POST" }),
  getCalendar: () => requestJson<Record<string, unknown>>("/api/calendar"),
  addCalendarEvent: (payload: Record<string, unknown>) =>
    requestJson<Record<string, unknown>>("/api/calendar/events", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteCalendarEvent: (eventId: string) =>
    requestJson<Record<string, unknown>>(`/api/calendar/events/${encodeURIComponent(eventId)}`, {
      method: "DELETE",
    }),
  updateCalendarPolicy: (payload: Record<string, unknown>) =>
    requestJson<Record<string, unknown>>("/api/calendar/policy", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  getSettings: () => requestJson<Record<string, unknown>>("/api/settings"),
  updateSettings: (payload: Record<string, unknown>) =>
    requestJson<Record<string, unknown>>("/api/settings", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
};

export function useQuantWebSocket(
  onEvent: (event: string, data: unknown) => void,
  onError?: (error: string | null) => void
) {
  const [connected, setConnected] = useState(false);
  const cbRef = useRef(onEvent);
  const errRef = useRef(onError);
  cbRef.current = onEvent;
  errRef.current = onError;

  useEffect(() => {
    let active = true;
    let ws: WebSocket | null = null;
    let pingTimer: number | undefined;
    let reconnectTimer: number | undefined;

    const connect = () => {
      if (!active) return;
      const base = getApiBaseUrl();
      let wsUrl: string;
      if (base) {
        const wsBase = base.replace(/^http:/i, "ws:").replace(/^https:/i, "wss:");
        wsUrl = `${wsBase}/ws/stream`;
      } else {
        const proto = window.location.protocol === "https:" ? "wss" : "ws";
        wsUrl = `${proto}://${window.location.host}/ws/stream`;
      }
      ws = new WebSocket(wsUrl);

      ws.onopen = () => {
        if (!active) return;
        setConnected(true);
        errRef.current?.(null);
        pingTimer = window.setInterval(() => {
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send("ping");
          }
        }, 15000);
      };

      ws.onmessage = (ev) => {
        try {
          const parsed = JSON.parse(ev.data);
          cbRef.current(parsed.event, parsed.data);
        } catch (err) {
          errRef.current?.(`WebSocket malformed JSON from ${wsUrl}: ${err instanceof Error ? err.message : String(err)}`);
        }
      };

      ws.onclose = (ev) => {
        if (!active) return;
        setConnected(false);
        const reason = ev.reason ? ` (${ev.reason})` : "";
        errRef.current?.(`WebSocket ${wsUrl} closed [code=${ev.code}${reason}]`);
        if (pingTimer) window.clearInterval(pingTimer);
        reconnectTimer = window.setTimeout(connect, 5000);
      };

      ws.onerror = () => {
        errRef.current?.(`WebSocket connection error on ${wsUrl}`);
        ws?.close();
      };
    };

    connect();
    return () => {
      active = false;
      if (pingTimer) window.clearInterval(pingTimer);
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      ws?.close();
    };
  }, []);

  return connected;
}

