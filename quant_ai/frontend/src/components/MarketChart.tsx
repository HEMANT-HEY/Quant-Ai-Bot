import { useEffect, useRef } from "react";
import {
  ColorType,
  CrosshairMode,
  LineStyle,
  createChart,
  type ISeriesApi,
  type UTCTimestamp,
} from "lightweight-charts";
import type { ChartBundle } from "../types/quant";

export function MarketChart({
  data,
  showEma = true,
  showSr = true,
  showSmc = true,
}: {
  data: ChartBundle;
  showEma?: boolean;
  showSr?: boolean;
  showSmc?: boolean;
}) {
  const mainRef = useRef<HTMLDivElement | null>(null);
  const rsiRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!mainRef.current || !rsiRef.current) return;

    const mainChart = createChart(mainRef.current, {
      layout: {
        background: { type: ColorType.Solid, color: "#0A101F" },
        textColor: "#94A3B8",
      },
      grid: {
        vertLines: { color: "rgba(30, 41, 59, 0.45)" },
        horzLines: { color: "rgba(30, 41, 59, 0.45)" },
      },
      crosshair: { mode: CrosshairMode.Normal },
      rightPriceScale: { borderColor: "#1E293B" },
      timeScale: { borderColor: "#1E293B", timeVisible: true, secondsVisible: false },
      height: 400,
    });

    const candleSeries = mainChart.addCandlestickSeries({
      upColor: "#10B981",
      downColor: "#EF4444",
      borderUpColor: "#10B981",
      borderDownColor: "#EF4444",
      wickUpColor: "#10B981",
      wickDownColor: "#EF4444",
    });

    candleSeries.setData(
      data.candles.map((c) => ({
        time: c.time as UTCTimestamp,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      }))
    );

    if (data.trade_markers.length > 0) {
      candleSeries.setMarkers(
        data.trade_markers.map((m) => ({
          time: m.time as UTCTimestamp,
          position: m.position,
          color: m.color,
          shape: m.shape,
          text: m.text,
        }))
      );
    }

    if (showEma) {
      const addEma = (pts: typeof data.overlays.ema_20, color: string, title: string) => {
        if (!pts.length) return;
        const s: ISeriesApi<"Line"> = mainChart.addLineSeries({
          color,
          lineWidth: 1,
          title,
          priceLineVisible: false,
        });
        s.setData(pts.map((p) => ({ time: p.time as UTCTimestamp, value: p.value })));
      };
      addEma(data.overlays.ema_20, "#38BDF8", "EMA20");
      addEma(data.overlays.ema_50, "#F59E0B", "EMA50");
      addEma(data.overlays.ema_200, "#A855F7", "EMA200");
    }

    if (showSr) {
      if (data.support_resistance.nearest_support !== null) {
        candleSeries.createPriceLine({
          price: data.support_resistance.nearest_support,
          color: "#10B981",
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          title: "SUP",
        });
      }
      if (data.support_resistance.nearest_resistance !== null) {
        candleSeries.createPriceLine({
          price: data.support_resistance.nearest_resistance,
          color: "#EF4444",
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          title: "RES",
        });
      }
    }

    if (showSmc) {
      if (data.smc.pdh !== null) {
        candleSeries.createPriceLine({
          price: data.smc.pdh,
          color: "#3B82F6",
          lineWidth: 1,
          lineStyle: LineStyle.Dotted,
          title: "PDH",
        });
      }
      if (data.smc.pdl !== null) {
        candleSeries.createPriceLine({
          price: data.smc.pdl,
          color: "#3B82F6",
          lineWidth: 1,
          lineStyle: LineStyle.Dotted,
          title: "PDL",
        });
      }
      data.smc.order_blocks
        .filter((ob) => !ob.invalidated)
        .slice(-2)
        .forEach((ob) => {
          const col = ob.direction === "BULLISH" ? "rgba(16,185,129,0.55)" : "rgba(239,68,68,0.55)";
          candleSeries.createPriceLine({
            price: ob.high,
            color: col,
            lineWidth: 1,
            lineStyle: LineStyle.SparseDotted,
            title: `${ob.direction === "BULLISH" ? "B" : "S"}-OB`,
          });
        });
      data.smc.fair_value_gaps
        .filter((f) => !f.invalidated)
        .slice(-2)
        .forEach((f) => {
          candleSeries.createPriceLine({
            price: (f.high + f.low) / 2,
            color: "rgba(56,189,248,0.65)",
            lineWidth: 1,
            lineStyle: LineStyle.SparseDotted,
            title: "FVG",
          });
        });
    }

    data.active_sl_tp_lines.forEach((ln) => {
      candleSeries.createPriceLine({
        price: ln.price,
        color: ln.color,
        lineWidth: 2,
        lineStyle: LineStyle.Solid,
        title: ln.label,
      });
    });

    // RSI sub-panel
    const rsiChart = createChart(rsiRef.current, {
      layout: {
        background: { type: ColorType.Solid, color: "#0A101F" },
        textColor: "#94A3B8",
      },
      grid: {
        vertLines: { color: "rgba(30, 41, 59, 0.35)" },
        horzLines: { color: "rgba(30, 41, 59, 0.35)" },
      },
      rightPriceScale: { borderColor: "#1E293B" },
      timeScale: { borderColor: "#1E293B", timeVisible: true },
      height: 130,
    });

    const rsiSeries = rsiChart.addLineSeries({
      color: "#38BDF8",
      lineWidth: 2,
      title: "RSI(14)",
    });
    rsiSeries.setData(
      data.overlays.rsi_14.map((p) => ({ time: p.time as UTCTimestamp, value: p.value }))
    );
    rsiSeries.createPriceLine({ price: 70, color: "#EF4444", lineWidth: 1, lineStyle: LineStyle.Dashed, title: "70" });
    rsiSeries.createPriceLine({ price: 30, color: "#10B981", lineWidth: 1, lineStyle: LineStyle.Dashed, title: "30" });

    mainChart.timeScale().fitContent();
    rsiChart.timeScale().fitContent();

    const ro = new ResizeObserver(() => {
      if (mainRef.current) mainChart.applyOptions({ width: mainRef.current.clientWidth });
      if (rsiRef.current) rsiChart.applyOptions({ width: rsiRef.current.clientWidth });
    });
    ro.observe(mainRef.current);
    ro.observe(rsiRef.current);

    return () => {
      ro.disconnect();
      mainChart.remove();
      rsiChart.remove();
    };
  }, [data, showEma, showSr, showSmc]);

  return (
    <div className="space-y-2">
      <div ref={mainRef} className="w-full overflow-hidden rounded-lg border border-slate-800" />
      <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">RSI (14) Oscillator</div>
      <div ref={rsiRef} className="w-full overflow-hidden rounded-lg border border-slate-800" />
    </div>
  );
}

