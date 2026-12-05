"""FastAPI REST & WebSocket application for the QUANT AI trading dashboard."""

from __future__ import annotations

from contextlib import asynccontextmanager
import asyncio
from pathlib import Path
from typing import Any, Optional

from fastapi import Body, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from quant_ai.backend.service import BacktestRunRequest, MT5ConnectRequest, QuantAIService
from quant_ai.backend.websocket import WebSocketHub
from quant_ai.config import BASE_DIR, Timeframe


class EmergencyStopRequest(BaseModel):
    reason: str = "Operator emergency stop"
    close_positions: bool = False


class StrategyToggleRequest(BaseModel):
    enabled: bool


def create_app(service: Optional[QuantAIService] = None) -> FastAPI:
    svc = service or QuantAIService()
    hub = WebSocketHub()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        stop_event = asyncio.Event()
        tasks: list[asyncio.Task] = []

        async def _mt5_and_ws_watchdog() -> None:
            if svc.settings.auto_connect_mt5 or svc.settings.auto_demo_loop:
                await asyncio.to_thread(svc.ensure_mt5_connected_nonfatal)
            while not stop_event.is_set():
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=15.0)
                    break
                except asyncio.TimeoutError:
                    pass
                if svc.settings.auto_connect_mt5 or svc.settings.auto_demo_loop:
                    await asyncio.to_thread(svc.ensure_mt5_connected_nonfatal)
                if hub.client_count > 0:
                    await hub.broadcast("overview_updated", await asyncio.to_thread(svc.get_overview))

        async def _demo_trading_loop() -> None:
            interval = max(15, int(svc.settings.demo_loop_interval_seconds))
            while not stop_event.is_set():
                await asyncio.to_thread(svc.run_autonomous_demo_cycle)
                if hub.client_count > 0:
                    await hub.broadcast("overview_updated", await asyncio.to_thread(svc.get_overview))
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=float(interval))
                    break
                except asyncio.TimeoutError:
                    pass

        if svc.settings.auto_connect_mt5 or svc.settings.auto_demo_loop:
            tasks.append(asyncio.create_task(_mt5_and_ws_watchdog()))
        if svc.settings.auto_demo_loop:
            tasks.append(asyncio.create_task(_demo_trading_loop()))

        try:
            yield
        finally:
            stop_event.set()
            for t in tasks:
                t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

    app = FastAPI(
        title="QUANT AI Forex Trading Platform API",
        version="0.1.0",
        description="Institutional quantitative Forex analysis, risk, backtesting, and MT5 demo execution API.",
        lifespan=lifespan,
    )
    app.state.service = svc
    app.state.ws_hub = hub

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
            "http://localhost:3000",
            "https://hemant-hey.github.io",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "trading_mode": svc.settings.trading_mode.value,
            "ws_clients": hub.client_count,
            "auto_connect_mt5": svc.settings.auto_connect_mt5,
            "auto_demo_loop": svc.settings.auto_demo_loop,
            "last_loop_run_utc": svc.last_loop_run_utc,
            "last_loop_error": svc.last_loop_error,
        }

    @app.get("/api/overview")
    def overview() -> dict[str, Any]:
        return svc.get_overview()

    @app.get("/api/market/chart")
    def market_chart(
        symbol: str = Query(default="EURUSD"),
        timeframe: Timeframe = Query(default=Timeframe.H1),
        count: int = Query(default=180, ge=30, le=500),
    ) -> dict[str, Any]:
        try:
            return svc.get_chart_bundle(symbol=symbol, timeframe=timeframe, count=count)
        except ConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/intelligence")
    def market_intelligence(symbol: str = Query(default="EURUSD")) -> dict[str, Any]:
        try:
            return svc.get_market_intelligence(symbol)
        except ConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/signals")
    async def signals(symbol: Optional[str] = Query(default=None)) -> dict[str, Any]:
        try:
            res = svc.evaluate_signals(symbol=symbol)
            await hub.broadcast("signals_updated", res)
            return res
        except ConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/candlesticks/scan")
    def candlestick_scan(
        symbols: Optional[str] = Query(default=None),
        timeframes: Optional[str] = Query(default="M15,H1,H4"),
    ) -> dict[str, Any]:
        try:
            sym_list = [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else None
            tf_list = (
                [Timeframe(t.strip().upper()) for t in timeframes.split(",") if t.strip()]
                if timeframes
                else None
            )
            return svc.scan_candlesticks(symbols=sym_list, timeframes=tf_list)
        except ConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/smc")
    def smc_analysis(
        symbol: str = Query(default="EURUSD"),
        timeframe: Timeframe = Query(default=Timeframe.H1),
    ) -> dict[str, Any]:
        try:
            return svc.get_smc_analysis(symbol=symbol, timeframe=timeframe)
        except ConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/strategies")
    def list_strategies() -> list[dict[str, Any]]:
        return [s.model_dump(mode="json") for s in svc.list_strategies()]

    @app.put("/api/strategies/{strategy_name}")
    def update_strategy(strategy_name: str, body: StrategyToggleRequest) -> list[dict[str, Any]]:
        try:
            return [s.model_dump(mode="json") for s in svc.update_strategy(strategy_name, body.enabled)]
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/risk")
    def get_risk() -> dict[str, Any]:
        return svc.get_risk_state()

    @app.put("/api/risk")
    async def update_risk(updates: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            res = svc.update_risk_settings(updates)
            await hub.broadcast("risk_updated", res)
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/emergency-stop")
    async def emergency_stop(body: EmergencyStopRequest) -> dict[str, Any]:
        res = svc.trigger_emergency_stop(reason=body.reason, close_positions=body.close_positions)
        await hub.broadcast("emergency_stop", res)
        return res

    @app.post("/api/emergency-stop/reset")
    async def reset_emergency_stop() -> dict[str, Any]:
        res = svc.reset_emergency_stop()
        await hub.broadcast("emergency_stop_reset", res)
        return res

    @app.get("/api/positions")
    def open_positions() -> list[dict[str, Any]]:
        try:
            return svc.get_open_positions(strict=True)
        except ConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/positions/{ticket}/close")
    async def close_position(ticket: int) -> dict[str, Any]:
        try:
            res = svc.close_position_by_ticket(ticket)
            await hub.broadcast("overview_updated", svc.get_overview())
            return res
        except ConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/trades")
    def trade_history() -> list[dict[str, Any]]:
        return svc.get_trade_history()

    @app.post("/api/backtest/run")
    def run_backtest(body: BacktestRunRequest) -> dict[str, Any]:
        try:
            return svc.run_backtest(body).model_dump(mode="json")
        except ConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/backtest/reports")
    def backtest_reports() -> list[dict[str, Any]]:
        return [r.model_dump(mode="json") for r in svc.list_backtest_reports()]

    @app.get("/api/ai/performance")
    def ai_performance() -> dict[str, Any]:
        return svc.get_ai_performance()

    @app.get("/api/mt5/status")
    def mt5_status() -> dict[str, Any]:
        return svc.get_mt5_status()

    @app.post("/api/mt5/connect")
    async def mt5_connect(body: MT5ConnectRequest) -> dict[str, Any]:
        try:
            res = svc.connect_mt5(body)
            await hub.broadcast("mt5_status", res)
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/mt5/disconnect")
    async def mt5_disconnect() -> dict[str, Any]:
        res = svc.disconnect_mt5()
        await hub.broadcast("mt5_status", res)
        return res

    @app.get("/api/logs")
    def system_logs(limit: int = Query(default=100, ge=10, le=500)) -> dict[str, Any]:
        return svc.get_system_logs(limit=limit)

    @app.get("/api/telegram")
    def telegram_settings() -> dict[str, Any]:
        return svc.get_telegram_settings()

    @app.put("/api/telegram")
    def update_telegram(updates: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            return svc.update_telegram_settings(updates)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/telegram/test")
    def test_telegram() -> dict[str, Any]:
        return svc.send_test_telegram()

    @app.get("/api/calendar")
    def get_calendar() -> dict[str, Any]:
        return svc.get_calendar_state()

    @app.post("/api/calendar/events")
    def add_calendar_event(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            return svc.add_calendar_event(body)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/calendar/events/{event_id}")
    def delete_calendar_event(event_id: str) -> dict[str, Any]:
        return svc.delete_calendar_event(event_id)

    @app.put("/api/calendar/policy")
    def update_calendar_policy(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            return svc.update_calendar_policy(body)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/settings")
    def get_general_settings() -> dict[str, Any]:
        return svc.get_general_settings()

    @app.put("/api/settings")
    async def update_general_settings(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            res = svc.update_general_settings(body)
            await hub.broadcast("overview_updated", svc.get_overview())
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket) -> None:
        await hub.connect(websocket)
        try:
            await websocket.send_json(
                {
                    "event": "overview_snapshot",
                    "data": svc.get_overview(),
                }
            )
            while True:
                msg = await websocket.receive_text()
                if msg == "ping":
                    await websocket.send_json({"event": "pong", "data": svc.get_overview()})
        except WebSocketDisconnect:
            await hub.disconnect(websocket)
        except Exception:
            await hub.disconnect(websocket)

    frontend_dist = BASE_DIR / "frontend" / "dist"
    if frontend_dist.exists() and (frontend_dist / "index.html").exists():
        assets_dir = frontend_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend_assets")

        @app.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(str(frontend_dist / "index.html"))

    return app


app = create_app()

