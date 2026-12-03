"""Phase 2 tests: API configuration, three-source collectors, retries, rate-limits, and SQLite cache fallback."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from backend.config.settings import settings
from backend.data.collectors.base import ResilientHTTPClient
from backend.data.collectors.nasa_firms import NASAFIRMSCollector
from backend.data.collectors.open_meteo import OpenMeteoCollector
from backend.data.collectors.openaq import OpenAQCollector
from backend.data.storage.sqlite_store import SQLiteStore


def _run(coro):
    return asyncio.run(coro)


def test_env_defaults_and_secret_redaction():
    """Root .env.example template must remain blank and URL keys in Open-Meteo are handled cleanly."""
    cred_status = settings.credential_status()
    assert cred_status["open_meteo"]["key_required"] is False
    assert cred_status["openaq"]["key_required"] is True
    assert cred_status["nasa_firms"]["key_required"] is True

    root_env_example = Path(__file__).resolve().parent.parent.parent / ".env.example"
    env_text = root_env_example.read_text(encoding="utf-8")
    assert "OPEN_METEO_API_KEY=\n" in env_text
    assert "OPENAQ_API_KEY=\n" in env_text
    assert "NASA_FIRMS_MAP_KEY=\n" in env_text

    # URL pasted into OPEN_METEO_API_KEY should extract apikey (if present) and route to forecast endpoint
    assert OpenMeteoCollector._extract_api_key("https://archive-api.open-meteo.com/v1/archive?latitude=28.6") == ""
    assert OpenMeteoCollector._extract_api_key("https://customer-api.open-meteo.com/v1/forecast?apikey=abc123") == "abc123"
    col_url = OpenMeteoCollector(api_key="https://archive-api.open-meteo.com/v1/archive?latitude=28.6")
    assert col_url._forecast_endpoint() == settings.OPEN_METEO_FORECAST_URL


def test_open_meteo_parse_cache_and_stale_fallback(tmp_path: Path):
    """Open-Meteo collector caches fresh responses and falls back to stale cache when upstream fails."""
    store = SQLiteStore(tmp_path / "test.db")
    call_count = 0
    fail_mode = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if fail_mode:
            return httpx.Response(503, text="Service Unavailable")
        payload = {
            "latitude": 28.6139,
            "longitude": 77.209,
            "elevation": 215.0,
            "hourly": {
                "time": ["2026-12-03T00:00", "2026-12-03T01:00"],
                "temperature_2m": [13.3, 13.4],
                "relative_humidity_2m": [82.0, 84.0],
                "precipitation": [0.0, 0.0],
                "shortwave_radiation": [0.0, 0.0],
                "boundary_layer_height": [45.0, 40.0],
                "wind_speed_10m": [1.4, 1.2],
                "wind_direction_10m": [310.0, 315.0],
                "temperature_950hPa": [16.9, 16.8],
                "geopotential_height_950hPa": [612.0, 617.0],
            },
        }
        return httpx.Response(200, json=payload)

    http = ResilientHTTPClient(max_retries=1, backoff_base_seconds=0.01, transport=httpx.MockTransport(handler))
    collector = OpenMeteoCollector(store=store, http_client=http, api_key="")

    first = _run(collector.fetch_forecast(28.6139, 77.2090, forecast_days=3))
    assert first["_meta"]["status"] == "ok"
    assert first["_meta"]["from_cache"] is False
    assert first["hourly"]["temperature_950hPa"] == [16.9, 16.8]
    assert call_count == 1

    # Second call should use cache without calling HTTP transport
    second = _run(collector.fetch_forecast(28.6139, 77.2090, forecast_days=3))
    assert second["_meta"]["from_cache"] is True
    assert call_count == 1

    # Expire cache manually and trigger upstream failure -> stale cache fallback
    with store._connect() as conn:
        past = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        conn.execute("UPDATE api_cache SET expires_at_utc = ?", (past,))
    fail_mode = True

    third = _run(collector.fetch_forecast(28.6139, 77.2090, forecast_days=3))
    assert third["_meta"]["status"] == "degraded_cached"
    assert third["_meta"]["stale_fallback"] is True
    assert third["hourly"]["temperature_2m"] == [13.3, 13.4]


def test_openaq_blank_key_and_rate_limit_retry(tmp_path: Path):
    """OpenAQ handles missing API key gracefully and retries HTTP 429 responses."""
    store = SQLiteStore(tmp_path / "test.db")

    # Blank key -> configuration_required, no crash
    blank_collector = OpenAQCollector(store=store, api_key="")
    res_blank = _run(blank_collector.fetch_observations(28.6139, 77.2090))
    assert res_blank["_meta"]["status"] == "configuration_required"
    assert res_blank["observations"] == []

    # With key + simulated 429 rate-limit before 200 success
    attempts = {"locs": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("X-API-Key") == "demo-test-key"
        if "/v3/locations" in str(request.url):
            attempts["locs"] += 1
            if attempts["locs"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0.01"}, text="Rate limited")
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 6978,
                            "name": "Knowledge Park - III",
                            "coordinates": {"latitude": 28.4727, "longitude": 77.4820},
                            "provider": {"name": "CPCB"},
                            "isActivelyMonitoring": True,
                            "sensors": [
                                {"id": 101, "parameter": {"name": "pm25", "units": "µg/m³"}},
                                {"id": 102, "parameter": {"name": "no2", "units": "ppb"}},
                            ],
                        }
                    ]
                },
            )
        if "/v3/sensors/101/hours" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "value": 142.5,
                            "parameter": {"name": "pm25", "units": "µg/m³"},
                            "period": {"datetimeTo": {"utc": "2026-12-03T10:00:00Z"}},
                        }
                    ]
                },
            )
        if "/v3/sensors/102/hours" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "value": 30.0,
                            "parameter": {"name": "no2", "units": "ppb"},
                            "period": {"datetimeTo": {"utc": "2026-12-03T10:00:00Z"}},
                        }
                    ]
                },
            )
        return httpx.Response(404)

    http = ResilientHTTPClient(max_retries=2, backoff_base_seconds=0.01, transport=httpx.MockTransport(handler))
    collector = OpenAQCollector(store=store, http_client=http, api_key="demo-test-key")
    res = _run(collector.fetch_observations(28.4727, 77.4820))
    assert res["_meta"]["status"] == "ok"
    assert attempts["locs"] == 2
    assert len(res["observations"]) == 2
    assert {o["parameter"] for o in res["observations"]} == {"pm25", "no2"}


def test_nasa_firms_blank_key_and_csv_parsing(tmp_path: Path):
    """NASA FIRMS handles missing MAP_KEY cleanly and filters low-confidence CSV detections."""
    store = SQLiteStore(tmp_path / "test.db")
    blank_firms = NASAFIRMSCollector(store=store, map_key="")
    res_blank = _run(blank_firms.fetch_active_fires())
    assert res_blank["_meta"]["status"] == "configuration_required"
    assert res_blank["detections"] == []

    sample_csv = (
        "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight\n"
        "30.85,75.42,340.5,0.4,0.4,2026-11-04,0815,N,VIIRS,h,2.0NRT,295.1,48.2,D\n"
        "30.10,76.12,315.0,0.4,0.4,2026-11-04,0815,N,VIIRS,l,2.0NRT,290.0,12.0,D\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=sample_csv)

    http = ResilientHTTPClient(max_retries=1, backoff_base_seconds=0.01, transport=httpx.MockTransport(handler))
    firms = NASAFIRMSCollector(store=store, http_client=http, map_key="test-map-key")
    res = _run(firms.fetch_active_fires())
    assert res["_meta"]["status"] == "ok"
    assert len(res["detections"]) == 1  # Low-confidence 'l' filtered out
    assert res["detections"][0]["frp_mw"] == 48.2
    assert res["detections"][0]["acq_timestamp_utc"].endswith("+00:00")
