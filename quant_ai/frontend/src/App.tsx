import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Bot,
  Brain,
  CalendarClock,
  CandlestickChart,
  Cpu,
  FileText,
  History,
  Info,
  Layers,
  LayoutDashboard,
  Menu,
  Radio,
  Send,
  Settings,
  Settings2,
  Shield,
  ShieldAlert,
  Wallet,
  X,
} from "lucide-react";
import { AboutUsPage } from "./pages/AboutPage";
import { quantApi, useQuantWebSocket } from "./api/client";
import { Badge, ErrorBanner } from "./components/ui";
import {
  BacktestingPage,
  OpenPositionsPage,
  RiskManagementPage,
  StrategiesPage,
  TradeHistoryPage,
} from "./pages/PortfolioViews";
import {
  AIPerformancePage,
  EconomicCalendarPage,
  GeneralSettingsPage,
  MT5AccountPage,
  SystemLogsPage,
  TelegramSettingsPage,
} from "./pages/SystemViews";
import {
  AIAnalysisPage,
  CandlestickScannerPage,
  LiveChartsPage,
  OverviewPage,
  SMCAnalysisPage,
  SignalsPage,
} from "./pages/TradingViews";
import type { NavPage, OverviewResponse } from "./types/quant";

const NAV_ITEMS: Array<{ id: NavPage; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "charts", label: "Live Market Charts", icon: CandlestickChart },
  { id: "intelligence", label: "AI Analysis", icon: Brain },
  { id: "signals", label: "BUY / SELL Signals", icon: Radio },
  { id: "candlesticks", label: "Candlestick Scanner", icon: Activity },
  { id: "smc", label: "SMC Analysis", icon: Layers },
  { id: "strategies", label: "Strategy Settings", icon: Settings2 },
  { id: "risk", label: "Risk Management", icon: Shield },
  { id: "positions", label: "Open Positions", icon: Wallet },
  { id: "trades", label: "Trade History", icon: History },
  { id: "backtesting", label: "Backtesting Reports", icon: BarChart3 },
  { id: "ai", label: "AI Performance", icon: Cpu },
  { id: "mt5", label: "MT5 Connection", icon: Bot },
  { id: "calendar", label: "Economic Calendar", icon: CalendarClock },
  { id: "logs", label: "System Logs", icon: FileText },
  { id: "telegram", label: "Telegram Settings", icon: Send },
  { id: "settings", label: "General Settings", icon: Settings },
  { id: "about", label: "About Us", icon: Info },
];

const VALID_PAGES = new Set<NavPage>(NAV_ITEMS.map((item) => item.id));

function getInitialPage(): NavPage {
  const params = new URLSearchParams(window.location.search);
  const q = params.get("page") as NavPage | null;
  if (q && VALID_PAGES.has(q)) return q;
  return "overview";
}

export default function App() {
  const [page, setPage] = useState<NavPage>(getInitialPage);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);
  const [wsError, setWsError] = useState<string | null>(null);

  const refreshOverview = useCallback(async () => {
    try {
      setApiError(null);
      setOverview(await quantApi.getOverview());
    } catch (e) {
      setApiError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    void refreshOverview();
  }, [refreshOverview]);

  const wsConnected = useQuantWebSocket(
    (event, data) => {
      if ((event === "overview_snapshot" || event === "overview_updated" || event === "pong") && data) {
        setOverview(data as OverviewResponse);
      } else if (event === "emergency_stop" || event === "emergency_stop_reset" || event === "mt5_status") {
        void refreshOverview();
      }
    },
    (err) => setWsError(err)
  );

  const quickEmergencyStop = async () => {
    try {
      setApiError(null);
      if (overview?.emergency_stop_active) {
        await quantApi.resetEmergencyStop();
      } else {
        await quantApi.triggerEmergencyStop("Top-bar operator emergency stop", false);
      }
      await refreshOverview();
    } catch (e) {
      setApiError(e instanceof Error ? e.message : String(e));
    }
  };

  const symbols = overview?.symbols ?? [];

  const renderPage = () => {
    switch (page) {
      case "overview":
        return <OverviewPage overview={overview} apiError={apiError} onRefresh={() => void refreshOverview()} />;
      case "charts":
        return <LiveChartsPage symbols={symbols} />;
      case "intelligence":
        return <AIAnalysisPage symbols={symbols} />;
      case "signals":
        return <SignalsPage symbols={symbols} />;
      case "candlesticks":
        return <CandlestickScannerPage />;
      case "smc":
        return <SMCAnalysisPage symbols={symbols} />;
      case "strategies":
        return <StrategiesPage />;
      case "risk":
        return <RiskManagementPage onOverviewRefresh={() => void refreshOverview()} />;
      case "positions":
        return <OpenPositionsPage onOverviewRefresh={() => void refreshOverview()} />;
      case "trades":
        return <TradeHistoryPage />;
      case "backtesting":
        return <BacktestingPage symbols={symbols} />;
      case "ai":
        return <AIPerformancePage />;
      case "mt5":
        return <MT5AccountPage onOverviewRefresh={() => void refreshOverview()} />;
      case "calendar":
        return <EconomicCalendarPage />;
      case "logs":
        return <SystemLogsPage />;
      case "telegram":
        return <TelegramSettingsPage />;
      case "settings":
        return <GeneralSettingsPage onOverviewRefresh={() => void refreshOverview()} />;
      case "about":
        return <AboutUsPage />;
    }
  };

  const navList = (
    <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-3">
      {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
        const active = page === id;
        return (
          <button
            key={id}
            onClick={() => {
              setPage(id);
              const url = new URL(window.location.href);
              url.searchParams.set("page", id);
              window.history.replaceState({}, "", url.toString());
              setMobileOpen(false);
            }}
            className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-xs font-medium transition ${
              active
                ? "bg-blue-600/20 text-sky-300 border border-blue-500/30"
                : "text-slate-400 hover:bg-navy-800/70 hover:text-slate-200 border border-transparent"
            }`}
          >
            <Icon className="h-4 w-4 shrink-0" />
            <span className="truncate">{label}</span>
          </button>
        );
      })}
    </nav>
  );

  return (
    <div className="flex min-h-screen bg-navy-950 text-slate-100">
      {/* Desktop Sidebar */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-slate-800/80 bg-navy-900 lg:flex">
        <div className="flex items-center gap-2.5 border-b border-slate-800/80 px-4 py-4">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-blue-600 font-mono text-sm font-bold text-white">
            Q
          </div>
          <div>
            <div className="text-sm font-bold tracking-wider text-slate-100">QUANT AI</div>
            <div className="text-[10px] uppercase tracking-widest text-slate-400">Institutional Forex</div>
          </div>
        </div>
        {navList}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-black/70" onClick={() => setMobileOpen(false)} />
          <aside className="relative z-10 flex w-64 flex-col border-r border-slate-800 bg-navy-900">
            <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3">
              <span className="font-mono text-sm font-bold">QUANT AI</span>
              <button onClick={() => setMobileOpen(false)} className="rounded p-1 text-slate-400 hover:text-white">
                <X className="h-5 w-5" />
              </button>
            </div>
            {navList}
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 bg-navy-900/95 px-4 py-2.5 backdrop-blur">
          <div className="flex items-center gap-2.5">
            <button
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-slate-700 p-1.5 text-slate-300 lg:hidden"
              aria-label="Open menu"
            >
              <Menu className="h-4 w-4" />
            </button>
            <Badge variant={overview?.mt5_connected ? "green" : "red"}>
              MT5: {overview?.mt5_connected ? "CONNECTED" : "OFFLINE"}
            </Badge>
            <Badge variant="blue">{overview?.trading_mode ?? "DEMO_AUTO"}</Badge>
            <Badge variant={wsConnected ? "green" : "amber"}>
              WS: {wsConnected ? "LIVE" : "RECONNECTING"}
            </Badge>
          </div>

          <button
            onClick={() => void quickEmergencyStop()}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-bold ${
              overview?.emergency_stop_active
                ? "bg-emerald-600 text-white hover:bg-emerald-500"
                : "bg-red-600/90 text-white hover:bg-red-500"
            }`}
          >
            <ShieldAlert className="h-3.5 w-3.5" />
            {overview?.emergency_stop_active ? "RESET STOP" : "EMERGENCY STOP"}
          </button>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-4 sm:p-6">
          {apiError && page !== "about" && (overview !== null || page === "overview") && (
            <div className="mb-4 space-y-2">
              <ErrorBanner message={apiError} onRetry={() => void refreshOverview()} />
            </div>
          )}
          {apiError && page !== "about" && page !== "settings" && (
            <div className="mb-4 flex flex-wrap items-center gap-2 text-xs text-slate-400">
              <button
                onClick={() => {
                  setPage("settings");
                  const url = new URL(window.location.href);
                  url.searchParams.set("page", "settings");
                  window.history.replaceState({}, "", url.toString());
                }}
                className="rounded-lg border border-blue-500/40 bg-blue-600/20 px-3 py-1.5 font-medium text-sky-300 hover:bg-blue-600/30"
              >
                Connect FastAPI Backend URL (General Settings)
              </button>
            </div>
          )}
          {!apiError && wsError && page !== "about" && (
            <div className="mb-4">
              <ErrorBanner message={wsError} />
            </div>
          )}
          {renderPage()}
        </main>
      </div>
    </div>
  );
}

