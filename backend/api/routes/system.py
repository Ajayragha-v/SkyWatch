"""All BIGCHUNK 2.0 REST API endpoints under `/api`."""

from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import Any, Dict, List, Optional

import torch
from fastapi import APIRouter, HTTPException, Query

from backend.api.schemas.requests import (
    DataRefreshRequest,
    ForecastGenerateRequest,
    ModelTrainRequest,
    ScenarioSimulateRequest,
)
from backend.config.settings import MONITORED_NCR_STATIONS, settings
from backend.data.storage.parquet_store import ParquetStore
from backend.forecasting.forecast_engine import ForecastEngine
from backend.pinn.train import train_and_evaluate_pinn

router = APIRouter()


@lru_cache(maxsize=1)
def get_forecast_engine() -> ForecastEngine:
    return ForecastEngine()


@router.get("/health", summary="System Health & Runtime Status")
async def get_health() -> Dict[str, Any]:
    engine = get_forecast_engine()
    return {
        "status": "healthy",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "torch_version": torch.__version__,
        "torch_device": "cpu",
        "pinn_trained": engine.pinn.is_trained,
        "grid_config": {
            "rows": engine.grid_model.rows,
            "cols": engine.grid_model.cols,
            "bounds": {
                "min_lat": settings.NCR_MIN_LAT,
                "max_lat": settings.NCR_MAX_LAT,
                "min_lon": settings.NCR_MIN_LON,
                "max_lon": settings.NCR_MAX_LON,
            },
        },
        "credentials": settings.credential_status(),
    }


@router.get("/stations", summary="Delhi-NCR Monitoring Station Targets")
async def get_stations() -> List[Dict[str, Any]]:
    return MONITORED_NCR_STATIONS


@router.get("/data/status", summary="External Source Configuration, Cache Freshness & Dataset Quality")
async def get_data_status() -> Dict[str, Any]:
    engine = get_forecast_engine()
    source_records = engine.store.get_all_source_statuses()
    creds = settings.credential_status()
    p_store = ParquetStore()

    unified_cols = p_store.load_columns("unified_ncr_hourly.parquet", processed=True)
    hist_cols = p_store.load_columns("historical_gnoida_6978.parquet", processed=True)
    raw_hist_exists = p_store.resolve_path("gnoida_6978_coupled_master.parquet", processed=False).exists()

    return {
        "credentials": creds,
        "sources": source_records,
        "datasets": {
            "unified_live_parquet_available": unified_cols is not None,
            "unified_rows": len(unified_cols.get("timestamp_utc", [])) if unified_cols else 0,
            "historical_processed_available": hist_cols is not None,
            "historical_raw_available": raw_hist_exists,
            "historical_rows": len(hist_cols.get("timestamp_utc", [])) if hist_cols else 0,
        },
    }


@router.post("/data/refresh", summary="Explicitly Refresh External Weather, Air Quality & Fire Feeds")
async def refresh_data(payload: Optional[DataRefreshRequest] = None) -> Dict[str, Any]:
    engine = get_forecast_engine()
    req = payload or DataRefreshRequest()
    lat = req.latitude if req.latitude is not None else settings.DEFAULT_LATITUDE
    lon = req.longitude if req.longitude is not None else settings.DEFAULT_LONGITUDE

    bundle = await engine.refresh_all_sources(
        latitude=lat,
        longitude=lon,
        force_refresh=req.force_refresh,
    )
    return {
        "status": "ok",
        "location": {"latitude": lat, "longitude": lon},
        "sources": {
            "open_meteo": bundle["weather_point"].get("_meta"),
            "open_meteo_grid": bundle["weather_grid"].get("_meta"),
            "openaq": bundle["openaq"].get("_meta"),
            "nasa_firms": bundle["nasa_firms"].get("_meta"),
        },
        "data_quality": bundle["data_quality"],
    }


@router.post("/forecast/generate", summary="Generate 72-Hour Coupled Physics + PINN Forecast")
async def generate_forecast(payload: Optional[ForecastGenerateRequest] = None) -> Dict[str, Any]:
    engine = get_forecast_engine()
    req = payload or ForecastGenerateRequest()
    res = await engine.generate_72h_forecast(
        latitude=req.latitude,
        longitude=req.longitude,
        city=req.city,
        force_refresh_data=req.force_refresh_data,
        persist_run=True,
    )
    if res.get("status") != "ok":
        raise HTTPException(status_code=503, detail=res.get("message", "Forecast generation unavailable."))
    return res


@router.get("/forecast/latest", summary="Get Latest Saved 72-Hour Forecast (No Extra API Calls)")
async def get_latest_forecast() -> Dict[str, Any]:
    engine = get_forecast_engine()
    latest = engine.store.get_latest_forecast()
    if latest is None:
        return {
            "has_forecast": False,
            "status": "no_forecast_generated",
            "message": "No 72-hour forecast has been generated yet. Trigger POST /api/forecast/generate to run the model.",
        }
    return {"has_forecast": True, **latest}


@router.get("/forecast/history", summary="List Past Forecast Run Summaries")
async def get_forecast_history(limit: int = Query(20, ge=1, le=100)) -> Dict[str, Any]:
    engine = get_forecast_engine()
    runs = engine.store.get_forecast_history(limit=limit)
    return {"count": len(runs), "runs": runs}


@router.get("/diagnostics/inversion", summary="Temperature Inversion & Aerosol-PBL Coupling Diagnostics")
async def get_inversion_diagnostics() -> Dict[str, Any]:
    engine = get_forecast_engine()
    latest = engine.store.get_latest_forecast()
    if latest is None:
        return {
            "has_forecast": False,
            "status": "no_forecast_generated",
            "message": "Generate a forecast first to inspect vertical inversion & PBL diagnostics.",
            "timeline": [],
        }

    timeline = [
        {
            "hour_index": pt["hour_index"],
            "timestamp_utc": pt["timestamp_utc"],
            "timestamp_ist": pt["timestamp_ist"],
            "inversion": pt["inversion"],
            "aerosol_feedback": pt["aerosol_feedback"],
            "pbl_height_raw_m": pt["weather"]["pbl_height_raw_m"],
            "pbl_height_effective_m": pt["weather"]["pbl_height_effective_m"],
            "temperature_2m_c": pt["weather"]["temperature_2m_c"],
            "temperature_effective_c": pt["weather"]["temperature_effective_c"],
        }
        for pt in latest.get("hourly_forecast", [])
    ]
    return {
        "has_forecast": True,
        "run_id": latest.get("run_id"),
        "generated_at_ist": latest.get("generated_at_ist"),
        "location": latest.get("location"),
        "timeline": timeline,
    }


@router.get("/diagnostics/emissions", summary="Urban vs External Fire Emissions Attribution")
async def get_emissions_diagnostics() -> Dict[str, Any]:
    engine = get_forecast_engine()
    latest = engine.store.get_latest_forecast()
    if latest is None:
        return {
            "has_forecast": False,
            "status": "no_forecast_generated",
            "message": "Generate a forecast first to inspect urban and external emissions attribution.",
        }
    return {
        "has_forecast": True,
        "run_id": latest.get("run_id"),
        "generated_at_ist": latest.get("generated_at_ist"),
        "location": latest.get("location"),
        "emissions": latest.get("emissions_diagnostics"),
    }


@router.get("/diagnostics/dispersion", summary="Delhi-NCR Regional Spatial Dispersion & Plume Trajectories")
async def get_dispersion_diagnostics() -> Dict[str, Any]:
    engine = get_forecast_engine()
    latest = engine.store.get_latest_forecast()
    if latest is None:
        return {
            "has_forecast": False,
            "status": "no_forecast_generated",
            "message": "Generate a forecast first to inspect regional plume dispersion.",
        }
    return {
        "has_forecast": True,
        "run_id": latest.get("run_id"),
        "generated_at_ist": latest.get("generated_at_ist"),
        "location": latest.get("location"),
        "dispersion": latest.get("dispersion_diagnostics"),
        "limitations": latest.get("model_info", {}).get("grid_limitations"),
    }


@router.get("/model/status", summary="Offline PINN Training Status & Validation Metrics")
async def get_model_status() -> Dict[str, Any]:
    engine = get_forecast_engine()
    engine.pinn.reload()
    return engine.pinn.get_status()


@router.post("/model/train", summary="Run Offline PINN Training & Physics-vs-Hybrid Validation")
async def train_model(payload: Optional[ModelTrainRequest] = None) -> Dict[str, Any]:
    engine = get_forecast_engine()
    req = payload or ModelTrainRequest()
    report = await asyncio.to_thread(
        train_and_evaluate_pinn,
        val_hours=req.val_hours,
        ode_epochs=req.ode_epochs,
        pinn_epochs=req.pinn_epochs,
        store=engine.store,
    )
    engine.pinn.reload()
    return report


@router.post("/simulate", summary="What-If Policy & Meteorology Scenario Simulator (Cached Data)")
async def simulate_policy(payload: ScenarioSimulateRequest) -> Dict[str, Any]:
    engine = get_forecast_engine()
    res = await engine.simulate_scenario(
        delta_stubble_pct=payload.delta_stubble_pct,
        delta_wind_pct=payload.delta_wind_pct,
        delta_traffic_pct=payload.delta_traffic_pct,
        artificial_rain=payload.artificial_rain,
        latitude=payload.latitude,
        longitude=payload.longitude,
    )
    if res.get("status") != "ok":
        raise HTTPException(status_code=503, detail=res.get("message", "Scenario simulation unavailable."))
    return res
