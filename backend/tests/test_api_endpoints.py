"""Phase 7 tests: FastAPI endpoints, caching behavior, empty states, and integration flow."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
from fastapi.testclient import TestClient

from backend.api.routes import system as system_routes
from backend.data.collectors.base import ResilientHTTPClient
from backend.data.collectors.nasa_firms import NASAFIRMSCollector
from backend.data.collectors.open_meteo import OpenMeteoCollector
from backend.data.collectors.openaq import OpenAQCollector
from backend.data.storage.parquet_store import ParquetStore
from backend.data.storage.sqlite_store import SQLiteStore
from backend.forecasting.forecast_engine import ForecastEngine
from backend.main import app
from backend.pinn.inference import PINNInferenceEngine


def _build_isolated_engine(tmp_path: Path):
    store = SQLiteStore(tmp_path / "api_test.db")
    p_store = ParquetStore(raw_dir=tmp_path / "raw", processed_dir=tmp_path / "proc")
    now_h = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    times = [(now_h + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(84)]

    def _loc(lat: float, lon: float) -> dict:
        return {
            "latitude": lat,
            "longitude": lon,
            "elevation": 215.0,
            "hourly": {
                "time": times,
                "temperature_2m": [17.0 + 4.0 * np.sin(i * 0.26) for i in range(84)],
                "relative_humidity_2m": [70.0 for _ in range(84)],
                "precipitation": [0.0 for _ in range(84)],
                "shortwave_radiation": [max(0.0, 500.0 * np.sin(i * 0.26)) for i in range(84)],
                "boundary_layer_height": [130.0 + 950.0 * max(0.0, np.sin(i * 0.26)) for i in range(84)],
                "wind_speed_10m": [2.4 for _ in range(84)],
                "wind_direction_10m": [310.0 for _ in range(84)],
                "temperature_950hPa": [19.2 for _ in range(84)],
                "geopotential_height_950hPa": [612.0 for _ in range(84)],
                "temperature_850hPa": [13.5 for _ in range(84)],
                "geopotential_height_850hPa": [1550.0 for _ in range(84)],
            },
        }

    api_calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        api_calls["count"] += 1
        q_lat = request.url.params.get("latitude", "28.6139")
        q_lon = request.url.params.get("longitude", "77.2090")
        if "," in q_lat:
            lats = [float(x) for x in q_lat.split(",")]
            lons = [float(x) for x in q_lon.split(",")]
            return httpx.Response(200, json=[_loc(la, lo) for la, lo in zip(lats, lons)])
        return httpx.Response(200, json=_loc(float(q_lat), float(q_lon)))

    http = ResilientHTTPClient(max_retries=1, backoff_base_seconds=0.01, transport=httpx.MockTransport(handler))
    engine = ForecastEngine(
        store=store,
        parquet_store=p_store,
        open_meteo=OpenMeteoCollector(store=store, http_client=http, api_key=""),
        openaq=OpenAQCollector(store=store, http_client=http, api_key=""),
        nasa_firms=NASAFIRMSCollector(store=store, http_client=http, map_key=""),
        pinn_engine=PINNInferenceEngine(checkpoint_path=tmp_path / "missing.pt", store=store),
    )
    return engine, api_calls


def test_all_required_api_endpoints(tmp_path: Path, monkeypatch):
    """Test all 11 required API endpoints plus stations/simulate and verify zero redundant API calls."""
    engine, api_calls = _build_isolated_engine(tmp_path)
    monkeypatch.setattr(system_routes, "get_forecast_engine", lambda: engine)
    client = TestClient(app)

    # 1. Root & Health
    assert client.get("/").status_code == 200
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    # 2. Honest empty state before first forecast
    latest_empty = client.get("/api/forecast/latest")
    assert latest_empty.status_code == 200
    assert latest_empty.json()["has_forecast"] is False

    # 3. Data status & explicit refresh
    assert client.get("/api/data/status").status_code == 200
    refresh = client.post("/api/data/refresh", json={"latitude": 28.6139, "longitude": 77.2090, "force_refresh": True})
    assert refresh.status_code == 200
    assert refresh.json()["status"] == "ok"
    calls_after_refresh = api_calls["count"]
    assert calls_after_refresh == 2

    # 4. Generate forecast using cached data (0 new API calls!)
    gen = client.post("/api/forecast/generate", json={"force_refresh_data": False})
    assert gen.status_code == 200
    gen_data = gen.json()
    assert len(gen_data["hourly_forecast"]) == 72
    assert api_calls["count"] == calls_after_refresh

    # 5. Latest & History & Diagnostics (all read from SQLite, 0 API calls)
    latest = client.get("/api/forecast/latest")
    assert latest.status_code == 200
    assert latest.json()["has_forecast"] is True

    hist = client.get("/api/forecast/history")
    assert hist.status_code == 200
    assert hist.json()["count"] >= 1

    inv = client.get("/api/diagnostics/inversion")
    assert inv.status_code == 200
    assert inv.json()["has_forecast"] is True
    assert len(inv.json()["timeline"]) == 72

    emis = client.get("/api/diagnostics/emissions")
    assert emis.status_code == 200
    assert emis.json()["has_forecast"] is True
    assert emis.json()["emissions"]["equation"] == "E(t) = E_urban(t) + E_external(t)"

    disp = client.get("/api/diagnostics/dispersion")
    assert disp.status_code == 200
    assert disp.json()["has_forecast"] is True
    assert "latest_geojson" in disp.json()["dispersion"]

    model_st = client.get("/api/model/status")
    assert model_st.status_code == 200
    assert model_st.json()["status"] == "training_pending"

    sim = client.post("/api/simulate", json={"delta_stubble_pct": -50.0, "delta_traffic_pct": -25.0, "artificial_rain": True})
    assert sim.status_code == 200
    assert sim.json()["impact"]["mean_pm25_delta_ugm3"] < 0.0

    assert api_calls["count"] == calls_after_refresh
