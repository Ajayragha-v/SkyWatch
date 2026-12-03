"""Stage 3B: External agricultural stubble-burning forcing from NASA FIRMS detections."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance (km) between two WGS-84 coordinates."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return r * 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def forward_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute compass bearing (0=N, 90=E, 180=S, 270=W) from origin to destination."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _floor_hour_utc(dt: datetime) -> datetime:
    d = dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return d.replace(minute=0, second=0, microsecond=0)


class ExternalEmissionsModel:
    """Transforms NASA FIRMS active fire hotspots into wind-advected external emission forcing.

    Satellite fire radiative power (FRP) is NOT treated as a direct PM2.5 measurement.
    Instead, it computes directional upwind advection forcing weighted by distance decay,
    wind alignment, and transport time lag.
    """

    PROVENANCE = (
        "Estimated external biomass-burning forcing proxy computed from NASA FIRMS VIIRS "
        "active fire detections (FRP, distance, wind direction alignment, transport lag). "
        "Not a direct pollutant concentration measurement."
    )
    CALM_WIND_THRESHOLD_MS = 0.1

    def __init__(
        self,
        frp_to_pm25_flux_scale: float = 1.6e4,
        pm10_to_pm25_smoke_ratio: float = 1.18,
        no2_to_pm25_smoke_ratio: float = 0.08,
    ) -> None:
        """Store configurable priors; FRP scale units are µg m⁻² hr⁻¹ per (MW km⁻¹⋅⁵)."""
        self.frp_to_pm25_flux_scale = frp_to_pm25_flux_scale
        self.pm10_to_pm25_smoke_ratio = pm10_to_pm25_smoke_ratio
        self.no2_to_pm25_smoke_ratio = no2_to_pm25_smoke_ratio

    @staticmethod
    def compute_upwind_fire_forcing(
        timestamps_utc: Sequence[datetime],
        detections: List[Dict[str, Any]],
        target_lat: float,
        target_lon: float,
        wind_speed_ms: Optional[np.ndarray] = None,
        wind_direction_deg: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Advect FIRMS fire detections across the hourly UTC timeline using wind transport lag."""
        n_steps = len(timestamps_utc)
        forcing = np.zeros(n_steps, dtype=np.float64)
        if n_steps == 0 or not detections:
            return forcing, {
                "status": "ok",
                "total_detections": len(detections),
                "upwind_aligned_count": 0,
                "total_frp_mw": round(sum(float(d.get("frp_mw", 0.0)) for d in detections), 2),
                "mean_transport_hours": None,
                "annotated_hotspots": [],
            }

        norm_hours = [_floor_hour_utc(ts) for ts in timestamps_utc]
        hour_to_idx = {ts: idx for idx, ts in enumerate(norm_hours)}

        if wind_speed_ms is None or wind_direction_deg is None:
            return forcing, {
                "status": "unavailable",
                "warning": "FIRMS transport forcing requires measured or forecast wind speed and direction; no wind prior was substituted.",
                "total_detections": len(detections),
                "upwind_aligned_count": 0,
                "total_frp_mw": round(sum(float(d.get("frp_mw", 0.0)) for d in detections), 2),
                "mean_transport_hours": None,
                "annotated_hotspots": [],
            }
        ws_arr = np.asarray(wind_speed_ms, dtype=float)
        wd_arr = np.asarray(wind_direction_deg, dtype=float)
        if ws_arr.shape != (n_steps,) or wd_arr.shape != (n_steps,):
            return forcing, {
                "status": "unavailable",
                "warning": "FIRMS transport forcing requires wind arrays aligned to the hourly timeline.",
                "total_detections": len(detections),
                "upwind_aligned_count": 0,
                "total_frp_mw": round(sum(float(d.get("frp_mw", 0.0)) for d in detections), 2),
                "mean_transport_hours": None,
                "annotated_hotspots": [],
            }
        wind_valid = np.isfinite(ws_arr) & (ws_arr >= 0.0) & np.isfinite(wd_arr)
        wind_to_arr = (wd_arr + 180.0) % 360.0

        annotated: List[Dict[str, Any]] = []
        upwind_count = 0
        total_frp = 0.0
        transit_hours_list: List[float] = []
        invalid_time_count = 0
        calm_or_missing_wind_count = 0

        t0 = norm_hours[0]
        t_end = norm_hours[-1]

        for det in detections:
            lat = float(det["latitude"])
            lon = float(det["longitude"])
            frp = max(0.0, float(det.get("frp_mw", 0.0)))
            total_frp += frp

            dist_km = max(5.0, haversine_distance_km(lat, lon, target_lat, target_lon))
            bearing = forward_bearing_deg(lat, lon, target_lat, target_lon)

            raw_acq = det.get("acq_timestamp_utc")
            try:
                acq_ts = datetime.fromisoformat(str(raw_acq).replace("Z", "+00:00"))
                acq_hour = _floor_hour_utc(acq_ts)
            except (TypeError, ValueError):
                invalid_time_count += 1
                continue

            if acq_hour in hour_to_idx:
                start_idx = hour_to_idx[acq_hour]
            elif acq_hour < t0:
                start_idx = 0
            else:
                start_idx = n_steps - 1

            wind_window = slice(start_idx, min(start_idx + 24, n_steps))
            window_mask = wind_valid[wind_window]
            if not np.any(window_mask):
                calm_or_missing_wind_count += 1
                continue
            mean_ws_ms = float(np.mean(ws_arr[wind_window][window_mask]))
            if mean_ws_ms < self.CALM_WIND_THRESHOLD_MS:
                calm_or_missing_wind_count += 1
                continue
            ws_kmh = mean_ws_ms * 3.6
            lag_hours = int(round(dist_km / ws_kmh))
            arrival_ts = acq_hour + timedelta(hours=lag_hours)

            if t0 <= arrival_ts <= t_end and arrival_ts in hour_to_idx:
                arr_idx = hour_to_idx[arrival_ts]
                if not wind_valid[arr_idx]:
                    calm_or_missing_wind_count += 1
                    is_upwind = False
                    alignment = 0.0
                else:
                    alignment = max(0.0, math.cos(math.radians(wind_to_arr[arr_idx] - bearing)))
                    is_upwind = alignment > 0.35
                if is_upwind:
                    upwind_count += 1
                    transit_hours_list.append(round(dist_km / ws_kmh, 1))
                base_contrib = (frp / (dist_km**1.5)) * alignment
                for offset, weight in [(-1, 0.25), (0, 0.50), (1, 0.25)]:
                    idx = arr_idx + offset
                    if 0 <= idx < n_steps:
                        forcing[idx] += weight * base_contrib
            else:
                if not wind_valid[0]:
                    calm_or_missing_wind_count += 1
                    alignment0 = 0.0
                else:
                    alignment0 = max(0.0, math.cos(math.radians(wind_to_arr[0] - bearing)))
                is_upwind = alignment0 > 0.35
                if is_upwind and acq_hour <= t0 and (t0 - acq_hour) <= timedelta(hours=36):
                    upwind_count += 1
                    transit_hours_list.append(round(dist_km / ws_kmh, 1))
                    hours_since_acq = (t0 - acq_hour).total_seconds() / 3600.0
                    if abs(hours_since_acq - dist_km / ws_kmh) <= 18.0:
                        for idx in range(min(18, n_steps)):
                            if not wind_valid[idx]:
                                continue
                            align_h = max(0.0, math.cos(math.radians(wind_to_arr[idx] - bearing)))
                            decay = math.exp(-idx / 12.0)
                            forcing[idx] += 0.35 * decay * (frp / (dist_km**1.5)) * align_h

            annotated.append(
                {
                    **det,
                    "distance_to_target_km": round(dist_km, 2),
                    "plume_bearing_deg": round(bearing, 1),
                    "estimated_transport_hours": round(dist_km / ws_kmh, 1),
                    "is_upwind": is_upwind,
                }
            )

        summary = {
            "status": "ok" if calm_or_missing_wind_count == 0 and invalid_time_count == 0 else "partial",
            "total_detections": len(detections),
            "upwind_aligned_count": upwind_count,
            "total_frp_mw": round(total_frp, 2),
            "mean_transport_hours": round(float(np.mean(transit_hours_list)), 1) if transit_hours_list else None,
            "annotated_hotspots": sorted(annotated, key=lambda d: d.get("frp_mw", 0.0), reverse=True)[:50],
            "invalid_acquisition_time_count": invalid_time_count,
            "calm_or_missing_wind_count": calm_or_missing_wind_count,
            "wind_convention": "meteorological direction from; plume advection is aligned with direction to (from + 180°)",
        }
        return forcing, summary

    def evaluate_series(
        self,
        upwind_frp_forcing: np.ndarray,
        delta_stubble_pct: float = 0.0,
    ) -> Dict[str, np.ndarray]:
        """Convert hourly upwind FRP forcing into external emission fluxes [µg / m² / hr]."""
        scale = max(0.0, 1.0 + delta_stubble_pct / 100.0)
        frp_scaled = np.maximum(np.asarray(upwind_frp_forcing, dtype=np.float64), 0.0) * scale
        pm25_flux = frp_scaled * self.frp_to_pm25_flux_scale
        return {
            "upwind_frp_forcing": frp_scaled,
            "external_pm25_flux": pm25_flux,
            "external_pm10_flux": pm25_flux * self.pm10_to_pm25_smoke_ratio,
            "external_no2_flux": pm25_flux * self.no2_to_pm25_smoke_ratio,
            "external_o3_flux": np.zeros_like(pm25_flux),
        }
