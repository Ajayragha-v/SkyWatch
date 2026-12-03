"""API request schemas for BIGCHUNK 2.0."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class DataRefreshRequest(BaseModel):
    latitude: Optional[float] = Field(None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(None, ge=-180.0, le=180.0)
    force_refresh: bool = True


class ForecastGenerateRequest(BaseModel):
    latitude: Optional[float] = Field(None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(None, ge=-180.0, le=180.0)
    city: Optional[str] = None
    force_refresh_data: bool = Field(
        False,
        description="False (default) uses cached weather/observations/fires; True explicitly refreshes APIs.",
    )


class ModelTrainRequest(BaseModel):
    val_hours: int = Field(72, ge=24, le=336)
    ode_epochs: int = Field(60, ge=10, le=500)
    pinn_epochs: int = Field(90, ge=10, le=800)


class ScenarioSimulateRequest(BaseModel):
    delta_stubble_pct: float = Field(0.0, ge=-100.0, le=300.0)
    delta_wind_pct: float = Field(0.0, ge=-80.0, le=200.0)
    delta_traffic_pct: float = Field(0.0, ge=-80.0, le=150.0)
    artificial_rain: bool = False
    latitude: Optional[float] = Field(None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(None, ge=-180.0, le=180.0)
