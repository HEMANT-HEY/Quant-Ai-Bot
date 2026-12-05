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

export function isStaticPagesWithoutBackend(): boolean {
  if (typeof window === "undefined") return false;
  return window.location.hostname.endsWith(".github.io") && !getApiBaseUrl();
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  if (isStaticPagesWithoutBackend()) {
    throw new Error(
      "Static GitHub Pages mode: no backend server attached. Run FastAPI locally on Windows and enter your HTTPS backend URL in General Settings (or ?api=https://...) to view live MT5 data."
    );
  }
  const base = getApiBaseUrl();
  const fullUrl = base ? `${base}${url}` : url;
  const res = await fetch(fullUrl, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) detail = String(errBody.detail);
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(detail);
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

export function useQuantWebSocket(onEvent: (event: string, data: unknown) => void) {
  const [connected, setConnected] = useState(false);
  const cbRef = useRef(onEvent);
  cbRef.current = onEvent;

  useEffect(() => {
    let active = true;
    let ws: WebSocket | null = null;
    let pingTimer: number | undefined;
    let reconnectTimer: number | undefined;

    const connect = () => {
      if (!active || isStaticPagesWithoutBackend()) return;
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
        } catch {
          // ignore malformed messages
        }
      };

      ws.onclose = () => {
        if (!active) return;
        setConnected(false);
        if (pingTimer) window.clearInterval(pingTimer);
        reconnectTimer = window.setTimeout(connect, 4000);
      };

      ws.onerror = () => {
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

