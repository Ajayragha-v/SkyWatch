"""Phase 6 tests: regional Delhi-NCR grid transport, uncertainty ensemble, and 72-hour forecast engine."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np

from backend.data.collectors.base import ResilientHTTPClient
from backend.data.collectors.nasa_firms import NASAFIRMSCollector
from backend.data.collectors.open_meteo import OpenMeteoCollector
from backend.data.collectors.openaq import OpenAQCollector
from backend.data.storage.parquet_store import ParquetStore
from backend.data.storage.sqlite_store import SQLiteStore
from backend.forecasting.forecast_engine import ForecastEngine
from backend.forecasting.regional_grid import RegionalGridModel
from backend.pinn.inference import PINNInferenceEngine


def test_regional_grid_transport_and_geojson():
    """Verify regional grid cell initialization, 72h advection-diffusion transport, and GeoJSON output."""
    grid = RegionalGridModel(rows=4, cols=4)
    x0 = np.array([140.0, 240.0, 60.0, 28.0])
    init_field, mode = grid.initialize_cell_concentrations(
        base_state=x0,
        station_observations=[
            {"station_id": "s1", "latitude": 28.65, "longitude": 77.31, "parameter": "pm25", "value": 210.0},
            {"station_id": "s2", "latitude": 28.49, "longitude": 77.09, "parameter": "pm25", "value": 120.0},
        ],
    )
    assert mode == "station_idw_spatial"
    assert init_field.shape == (4, 4, 4)

    t0 = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    met_series = [
        {
            "timestamp_utc": (t0 + timedelta(hours=h)).isoformat(),
            "temperature_2m_c": 18.0,
            "relative_humidity_pct": 70.0,
            "wind_speed_10m_ms": 2.8,
            "wind_direction_10m_deg": 310.0,
            "pbl_height_m": 280.0,
            "sw_radiation_wm2": 320.0 if 2 <= (h % 24) <= 10 else 0.0,
            "precipitation_mm": 0.0,
            "inversion_strength_c": 1.2 if (h % 24) > 12 else -0.4,
            "is_inversion_active": (h % 24) > 12,
        }
        for h in range(72)
    ]
    urban = np.tile([12000.0, 22000.0, 3800.0, 0.0], (72, 1))
    ext = np.tile([1500.0, 1800.0, 120.0, 0.0], (72, 1))

    res = grid.run_72h_grid_transport(init_field, met_series, urban, ext)
    assert res["snapshots"].shape == (72, 4, 4, 4)
    assert len(res["plume_centroids"]) == 72
    assert res["stability_stats"][0]["substeps"] >= 1
    assert res["stability_stats"][0]["substep_cfl"] <= 0.45

    geojson = grid.snapshot_to_geojson(res["snapshots"][0], 2.0, -1.5, 2.5, 310.0)
    assert geojson["type"] == "FeatureCollection"
    assert len(geojson["features"]) == 16


def test_72h_forecast_engine_cached_and_no_extra_api_calls(tmp_path: Path):
    """72h forecast runs end-to-end with uncertainty intervals without redundant API calls."""
    store = SQLiteStore(tmp_path / "test.db")
    p_store = ParquetStore(raw_dir=tmp_path / "raw", processed_dir=tmp_path / "proc")

    now_h = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    times = [(now_h + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(84)]

    def _make_loc(lat: float, lon: float) -> dict:
        return {
            "latitude": lat,
            "longitude": lon,
            "elevation": 215.0,
            "hourly": {
                "time": times,
                "temperature_2m": [16.0 + 4.0 * np.sin(i * 0.26) for i in range(84)],
                "relative_humidity_2m": [72.0 for _ in range(84)],
                "precipitation": [0.0 for _ in range(84)],
                "shortwave_radiation": [max(0.0, 480.0 * np.sin(i * 0.26)) for i in range(84)],
                "boundary_layer_height": [120.0 + 900.0 * max(0.0, np.sin(i * 0.26)) for i in range(84)],
                "wind_speed_10m": [2.2 for _ in range(84)],
                "wind_direction_10m": [315.0 for _ in range(84)],
                "temperature_950hPa": [18.5 for _ in range(84)],
                "geopotential_height_950hPa": [610.0 for _ in range(84)],
                "temperature_850hPa": [13.0 for _ in range(84)],
                "geopotential_height_850hPa": [1545.0 for _ in range(84)],
            },
        }

    api_hits = {"open_meteo": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        api_hits["open_meteo"] += 1
        q_lat = request.url.params.get("latitude", "28.6139")
        q_lon = request.url.params.get("longitude", "77.2090")
        if "," in q_lat:
            lats = [float(x) for x in q_lat.split(",")]
            lons = [float(x) for x in q_lon.split(",")]
            return httpx.Response(200, json=[_make_loc(la, lo) for la, lo in zip(lats, lons)])
        return httpx.Response(200, json=_make_loc(float(q_lat), float(q_lon)))

    http = ResilientHTTPClient(max_retries=1, backoff_base_seconds=0.01, transport=httpx.MockTransport(handler))
    engine = ForecastEngine(
        store=store,
        parquet_store=p_store,
        open_meteo=OpenMeteoCollector(store=store, http_client=http, api_key=""),
        openaq=OpenAQCollector(store=store, http_client=http, api_key=""),
        nasa_firms=NASAFIRMSCollector(store=store, http_client=http, map_key=""),
        pinn_engine=PINNInferenceEngine(checkpoint_path=tmp_path / "none.pt", store=store),
    )

    first = asyncio.run(engine.generate_72h_forecast(force_refresh_data=False))
    assert first["status"] == "ok"
    assert len(first["hourly_forecast"]) == 72
    assert api_hits["open_meteo"] == 2  # 1 point call + 1 batch grid call

    # Verify uncertainty bounds & vertical inversion diagnostics
    pt0 = first["hourly_forecast"][0]
    assert pt0["uncertainty"]["pm25"]["p10"] <= pt0["uncertainty"]["pm25"]["p90"]
    assert pt0["inversion"]["available"] is True
    assert pt0["inversion"]["diagnostic_mode"] == "vertical_profile"

    # Second forecast call must hit cache (0 additional Open-Meteo requests)
    second = asyncio.run(engine.generate_72h_forecast(force_refresh_data=False))
    assert second["status"] == "ok"
    assert api_hits["open_meteo"] == 2

    # Scenario simulation must also reuse cache (0 extra API calls)
    sim = asyncio.run(engine.simulate_scenario(delta_stubble_pct=-50.0, delta_traffic_pct=-40.0, artificial_rain=True))
    assert sim["status"] == "ok"
    assert sim["impact"]["mean_pm25_delta_ugm3"] < 0.0
    assert api_hits["open_meteo"] == 2
