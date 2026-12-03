"""Stage 3A: Configurable local urban emission baseline for Delhi-NCR."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np

IST_ZONE = ZoneInfo("Asia/Kolkata")


@dataclass
class UrbanSectorConfig:
    """Configurable local urban surface flux priors [µg / m² / hr] with provenance metadata.

    NOTE: These represent configurable modeling priors rather than a measured facility-level
    point-source emission inventory. Sector shares reflect typical Delhi-NCR urban source
    apportionment structure (transport, industry/power, road dust/residential combustion).
    """

    traffic_pm25_flux: float = 4800.0
    industrial_pm25_flux: float = 3400.0
    other_urban_pm25_flux: float = 3900.0

    # Independent PM10 coarse-mode + road-dust resuspension flux (not copied from PM2.5)
    traffic_pm10_flux: float = 8200.0
    industrial_pm10_flux: float = 5900.0
    road_dust_other_pm10_flux: float = 11500.0

    # NO2 surface emission priors (dominated by vehicular & industrial combustion)
    traffic_no2_flux: float = 2800.0
    industrial_no2_flux: float = 950.0
    other_urban_no2_flux: float = 350.0

    provenance: str = (
        "Configurable Delhi-NCR urban emission prior (not a measured stack inventory); "
        "calibrated against Knowledge Park III (Greater Noida) boundary-layer magnitudes "
        "with sector shares aligned to published CPCB/TERI/SAFAR source-apportionment literature."
    )
    uncertainty_pct: float = 30.0


class UrbanEmissionsModel:
    """Computes hourly local urban emissions E_urban(t) by source sector and pollutant."""

    def __init__(self, config: Optional[UrbanSectorConfig] = None) -> None:
        self.config = config or UrbanSectorConfig()

    @staticmethod
    def _ist_hour(ts_utc: datetime) -> float:
        dt = ts_utc if ts_utc.tzinfo else ts_utc.replace(tzinfo=timezone.utc)
        dt_ist = dt.astimezone(IST_ZONE)
        return dt_ist.hour + dt_ist.minute / 60.0

    @classmethod
    def diurnal_factors(cls, ist_hour: float) -> Dict[str, float]:
        """Return sector-specific dimensionless diurnal activity multipliers in IST."""
        morning_rush = math.exp(-((ist_hour - 9.0) ** 2) / 4.5)
        evening_rush = math.exp(-((ist_hour - 20.0) ** 2) / 5.5)
        traffic_mult = 0.55 + 0.85 * morning_rush + 0.95 * evening_rush

        daytime_activity = (
            max(0.0, math.sin(math.pi * (ist_hour - 6.0) / 14.0)) if 6.0 <= ist_hour <= 20.0 else 0.0
        )
        industrial_mult = 0.78 + 0.35 * daytime_activity

        evening_heating = math.exp(-((ist_hour - 21.5) ** 2) / 7.0)
        morning_dust = math.exp(-((ist_hour - 10.5) ** 2) / 6.0)
        other_mult = 0.70 + 0.55 * evening_heating + 0.35 * morning_dust
        return {
            "traffic": traffic_mult,
            "industrial": industrial_mult,
            "other": other_mult,
        }

    def evaluate_hour(
        self,
        ts_utc: datetime,
        delta_traffic_pct: float = 0.0,
        spatial_density_factor: float = 1.0,
    ) -> Dict[str, Any]:
        """Compute sector breakdown and total urban surface fluxes [µg / m² / hr] for one UTC hour."""
        ist_h = self._ist_hour(ts_utc)
        mult = self.diurnal_factors(ist_h)
        traffic_scale = max(0.0, 1.0 + delta_traffic_pct / 100.0)
        density = max(0.2, spatial_density_factor)

        pm25_traffic = self.config.traffic_pm25_flux * mult["traffic"] * traffic_scale * density
        pm25_ind = self.config.industrial_pm25_flux * mult["industrial"] * density
        pm25_other = self.config.other_urban_pm25_flux * mult["other"] * density

        pm10_traffic = self.config.traffic_pm10_flux * mult["traffic"] * traffic_scale * density
        pm10_ind = self.config.industrial_pm10_flux * mult["industrial"] * density
        pm10_other = self.config.road_dust_other_pm10_flux * mult["other"] * density

        no2_traffic = self.config.traffic_no2_flux * mult["traffic"] * traffic_scale * density
        no2_ind = self.config.industrial_no2_flux * mult["industrial"] * density
        no2_other = self.config.other_urban_no2_flux * mult["other"] * density

        return {
            "ist_hour": round(ist_h, 2),
            "pm25_flux_ug_m2_hr": pm25_traffic + pm25_ind + pm25_other,
            "pm10_flux_ug_m2_hr": pm10_traffic + pm10_ind + pm10_other,
            "no2_flux_ug_m2_hr": no2_traffic + no2_ind + no2_other,
            "o3_flux_ug_m2_hr": 0.0,
            "sectors_pm25": {
                "traffic": round(pm25_traffic, 2),
                "industrial": round(pm25_ind, 2),
                "other_urban": round(pm25_other, 2),
            },
            "sectors_pm10": {
                "traffic": round(pm10_traffic, 2),
                "industrial": round(pm10_ind, 2),
                "road_dust_other": round(pm10_other, 2),
            },
        }

    def evaluate_series(
        self,
        timestamps_utc: Sequence[datetime],
        delta_traffic_pct: float = 0.0,
        spatial_density_factor: float = 1.0,
    ) -> Dict[str, np.ndarray]:
        n = len(timestamps_utc)
        out = {
            "urban_pm25_flux": np.zeros(n, dtype=np.float64),
            "urban_pm10_flux": np.zeros(n, dtype=np.float64),
            "urban_no2_flux": np.zeros(n, dtype=np.float64),
            "urban_o3_flux": np.zeros(n, dtype=np.float64),
            "urban_pm25_traffic": np.zeros(n, dtype=np.float64),
            "urban_pm25_industrial": np.zeros(n, dtype=np.float64),
            "urban_pm25_other": np.zeros(n, dtype=np.float64),
        }
        for i, ts in enumerate(timestamps_utc):
            r = self.evaluate_hour(ts, delta_traffic_pct=delta_traffic_pct, spatial_density_factor=spatial_density_factor)
            out["urban_pm25_flux"][i] = r["pm25_flux_ug_m2_hr"]
            out["urban_pm10_flux"][i] = r["pm10_flux_ug_m2_hr"]
            out["urban_no2_flux"][i] = r["no2_flux_ug_m2_hr"]
            out["urban_o3_flux"][i] = r["o3_flux_ug_m2_hr"]
            out["urban_pm25_traffic"][i] = r["sectors_pm25"]["traffic"]
            out["urban_pm25_industrial"][i] = r["sectors_pm25"]["industrial"]
            out["urban_pm25_other"][i] = r["sectors_pm25"]["other_urban"]
        return out
