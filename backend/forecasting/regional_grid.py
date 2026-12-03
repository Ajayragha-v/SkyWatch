"""Configurable Delhi-NCR Regional Spatial Grid & 2D Coupled Advection-Diffusion Rollout."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.config.settings import settings
from backend.emissions.external import haversine_distance_km
from backend.physics.aerosol_feedback import AerosolWeatherFeedback
from backend.physics.chemistry import AtmosphericChemistryModule
from backend.physics.inversion import calculate_wind_components
from backend.physics.transport import PollutionTransportModule


# Major Delhi-NCR emission activity anchors for spatial density weighting
NCR_URBAN_HOTSPOTS: List[Dict[str, Any]] = [
    {"name": "Central Delhi / Connaught Place", "lat": 28.6315, "lon": 77.2167, "weight": 1.25},
    {"name": "Anand Vihar / East Delhi", "lat": 28.6469, "lon": 77.3160, "weight": 1.45},
    {"name": "Jahangirpuri / Wazirpur North", "lat": 28.7259, "lon": 77.1650, "weight": 1.35},
    {"name": "Punjabi Bagh / West Delhi", "lat": 28.6683, "lon": 77.1167, "weight": 1.25},
    {"name": "Okhla Industrial Phase-2", "lat": 28.5308, "lon": 77.2713, "weight": 1.30},
    {"name": "Noida / Greater Noida", "lat": 28.5500, "lon": 77.4100, "weight": 1.15},
    {"name": "Ghaziabad Industrial Corridor", "lat": 28.6603, "lon": 77.3573, "weight": 1.25},
    {"name": "Gurugram Urban Hub", "lat": 28.4950, "lon": 77.0895, "weight": 1.05},
    {"name": "Faridabad Industrial Belt", "lat": 28.4111, "lon": 77.3178, "weight": 1.10},
]


@dataclass
class GridGeometry:
    rows: int
    cols: int
    lats: np.ndarray
    lons: np.ndarray
    dx_m: float
    dy_m: float


class RegionalGridModel:
    """Reduced-order 2D regional Delhi-NCR grid tracking cell-to-cell pollutant movement over 72 hours.

    Limitations:
    - Uses a single column-averaged boundary-layer slab per grid cell (not a 3D multi-sigma
      terrain-following meteorological mesh like WRF-Chem).
    - Spatial emissions distribute regional urban priors via proximity to NCR urban/industrial
      corridors; external stubble forcing enters predominantly along upwind perimeter cells.
    """

    LIMITATIONS = (
        "Reduced-order 2D column-averaged spatial grid across Delhi-NCR; resolves horizontal "
        "wind advection, eddy diffusion, aerosol-PBL suppression, and chemistry between cells, "
        "without 3D vertical advection or micro-scale street-canyon turbulence."
    )

    def __init__(
        self,
        rows: Optional[int] = None,
        cols: Optional[int] = None,
        min_lat: Optional[float] = None,
        max_lat: Optional[float] = None,
        min_lon: Optional[float] = None,
        max_lon: Optional[float] = None,
    ) -> None:
        self.rows = max(3, int(rows or settings.GRID_ROWS))
        self.cols = max(3, int(cols or settings.GRID_COLS))
        self.min_lat = float(min_lat if min_lat is not None else settings.NCR_MIN_LAT)
        self.max_lat = float(max_lat if max_lat is not None else settings.NCR_MAX_LAT)
        self.min_lon = float(min_lon if min_lon is not None else settings.NCR_MIN_LON)
        self.max_lon = float(max_lon if max_lon is not None else settings.NCR_MAX_LON)
        self.geometry = self._build_geometry()
        self.urban_density_grid = self._build_urban_density_grid()

        self.transport = PollutionTransportModule()
        self.aerosol_feedback = AerosolWeatherFeedback()
        self.chemistry = AtmosphericChemistryModule()

    def _build_geometry(self) -> GridGeometry:
        lats = np.linspace(self.min_lat, self.max_lat, self.rows)
        lons = np.linspace(self.min_lon, self.max_lon, self.cols)
        mid_lat = 0.5 * (self.min_lat + self.max_lat)
        dlat = (self.max_lat - self.min_lat) / max(1, self.rows - 1)
        dlon = (self.max_lon - self.min_lon) / max(1, self.cols - 1)
        dy_m = dlat * 111320.0
        dx_m = dlon * 111320.0 * math.cos(math.radians(mid_lat))
        return GridGeometry(rows=self.rows, cols=self.cols, lats=lats, lons=lons, dx_m=dx_m, dy_m=dy_m)

    def _build_urban_density_grid(self) -> np.ndarray:
        """Compute spatial emission weighting across Delhi-NCR grid cells."""
        density = np.full((self.rows, self.cols), 0.72, dtype=float)
        for r, lat in enumerate(self.geometry.lats):
            for c, lon in enumerate(self.geometry.lons):
                contrib = 0.0
                for hs in NCR_URBAN_HOTSPOTS:
                    d_km = haversine_distance_km(float(lat), float(lon), hs["lat"], hs["lon"])
                    contrib += (hs["weight"] - 0.7) * math.exp(-(d_km**2) / (2.0 * 11.0**2))
                density[r, c] = round(float(np.clip(0.70 + contrib, 0.65, 1.55)), 4)
        return density

    def coordinate_list(self) -> List[Tuple[float, float]]:
        return [
            (float(lat), float(lon))
            for lat in self.geometry.lats
            for lon in self.geometry.lons
        ]

    def initialize_cell_concentrations(
        self,
        base_state: np.ndarray,
        station_observations: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[np.ndarray, str]:
        """Assign initial [PM2.5, PM10, NO2, O3] per grid cell.

        Uses inverse-distance weighting (IDW) strictly when real station observations with
        coordinates are available; otherwise initializes with urban-density-weighted regional field.
        """
        grid = np.zeros((self.rows, self.cols, 4), dtype=float)

        # Group latest valid observations by station coordinate if present
        station_pts: List[Dict[str, Any]] = []
        if station_observations:
            by_station: Dict[str, Dict[str, Any]] = {}
            for obs in station_observations:
                sid = str(obs.get("station_id") or "")
                lat = obs.get("latitude")
                lon = obs.get("longitude")
                param = str(obs.get("parameter", "")).lower()
                val = obs.get("value")
                if not sid or lat is None or lon is None or val is None or param not in {"pm25", "pm10", "no2", "o3"}:
                    continue
                entry = by_station.setdefault(sid, {"lat": float(lat), "lon": float(lon), "vals": {}})
                entry["vals"][param] = float(val)
            station_pts = [s for s in by_station.values() if s["vals"]]

        if station_pts:
            mode = "station_idw_spatial"
            for r, lat in enumerate(self.geometry.lats):
                for c, lon in enumerate(self.geometry.lons):
                    cell_vec = np.array(base_state, dtype=float, copy=True)
                    for s_idx, sp in enumerate(("pm25", "pm10", "no2", "o3")):
                        num, den = 0.0, 0.0
                        for st in station_pts:
                            if sp in st["vals"]:
                                d_km = max(1.0, haversine_distance_km(float(lat), float(lon), st["lat"], st["lon"]))
                                w = 1.0 / (d_km**2)
                                num += w * st["vals"][sp]
                                den += w
                        if den > 0.0:
                            cell_vec[s_idx] = num / den
                    cell_vec[1] = max(cell_vec[1], cell_vec[0])
                    grid[r, c] = np.maximum(cell_vec, 0.5)
        else:
            mode = "urban_density_prior"
            for r in range(self.rows):
                for c in range(self.cols):
                    w = self.urban_density_grid[r, c]
                    # O3 varies inversely with local NO titration density
                    cell_vec = np.array(
                        [
                            base_state[0] * (0.75 + 0.25 * w),
                            base_state[1] * (0.75 + 0.25 * w),
                            base_state[2] * (0.65 + 0.35 * w),
                            base_state[3] * max(0.7, 1.15 - 0.15 * w),
                        ],
                        dtype=float,
                    )
                    cell_vec[1] = max(cell_vec[1], cell_vec[0])
                    grid[r, c] = np.maximum(cell_vec, 0.5)

        return grid, mode

    def run_72h_grid_transport(
        self,
        initial_grid: np.ndarray,
        met_series: List[Dict[str, Any]],
        urban_flux_series: np.ndarray,
        external_flux_series: np.ndarray,
        grid_weather_locations: Optional[List[Dict[str, Any]]] = None,
        enable_aerosol_feedback: bool = True,
    ) -> Dict[str, Any]:
        """Simulate hourly 2D cell-to-cell pollutant advection-diffusion across the regional grid."""
        n_hours = len(met_series)
        snapshots: List[np.ndarray] = []
        plume_centroids: List[Dict[str, Any]] = []
        stability_stats: List[Dict[str, Any]] = []

        curr = initial_grid.astype(float, copy=True)
        bg = np.array([38.0, 72.0, 12.0, 35.0], dtype=float)

        # Build per-cell meteorology if multi-coord weather locations were fetched
        has_cell_weather = (
            grid_weather_locations is not None and len(grid_weather_locations) == self.rows * self.cols
        )

        for t in range(n_hours):
            snapshots.append(curr.copy())

            # Track plume centroid (concentration-weighted center of PM2.5 excess above background)
            pm25_slice = curr[:, :, 0]
            excess = np.maximum(pm25_slice - 35.0, 1.0)
            lat_mesh, lon_mesh = np.meshgrid(self.geometry.lats, self.geometry.lons, indexing="ij")
            total_mass = float(np.sum(excess))
            centroid_lat = float(np.sum(lat_mesh * excess) / total_mass)
            centroid_lon = float(np.sum(lon_mesh * excess) / total_mass)
            max_idx = np.unravel_index(int(np.argmax(pm25_slice)), pm25_slice.shape)

            u_grid = np.zeros((self.rows, self.cols), dtype=float)
            v_grid = np.zeros((self.rows, self.cols), dtype=float)
            src_tendency = np.zeros((self.rows, self.cols, 4), dtype=float)
            k_eff_vals: List[float] = []

            base_met = met_series[t]
            for r in range(self.rows):
                for c in range(self.cols):
                    if has_cell_weather:
                        h_block = grid_weather_locations[r * self.cols + c].get("hourly", {})
                        ws = float((h_block.get("wind_speed_10m") or [base_met["wind_speed_10m_ms"]])[t])
                        wd = float((h_block.get("wind_direction_10m") or [base_met["wind_direction_10m_deg"]])[t])
                        pbl_raw = float((h_block.get("boundary_layer_height") or [base_met["pbl_height_m"]])[t])
                        temp_raw = float((h_block.get("temperature_2m") or [base_met["temperature_2m_c"]])[t])
                        rh = float((h_block.get("relative_humidity_2m") or [base_met["relative_humidity_pct"]])[t])
                        sw_rad = float((h_block.get("shortwave_radiation") or [base_met["sw_radiation_wm2"]])[t])
                        rain = float((h_block.get("precipitation") or [base_met["precipitation_mm"]])[t])
                    else:
                        ws = float(base_met["wind_speed_10m_ms"])
                        wd = float(base_met["wind_direction_10m_deg"])
                        pbl_raw = float(base_met["pbl_height_m"])
                        temp_raw = float(base_met["temperature_2m_c"])
                        rh = float(base_met["relative_humidity_pct"])
                        sw_rad = float(base_met["sw_radiation_wm2"])
                        rain = float(base_met["precipitation_mm"])

                    u_c, v_c = calculate_wind_components(ws, wd)
                    u_grid[r, c] = u_c
                    v_grid[r, c] = v_c

                    pm25_c, pm10_c, no2_c, o3_c = curr[r, c]
                    if enable_aerosol_feedback:
                        fb = self.aerosol_feedback.compute_feedback(
                            pm25_ugm3=pm25_c,
                            pm10_ugm3=pm10_c,
                            sw_radiation_wm2=sw_rad,
                            pbl_height_raw_m=pbl_raw,
                            temperature_2m_c=temp_raw,
                            inversion_strength_c=base_met.get("inversion_strength_c"),
                        )
                        h_eff = fb["pbl_effective_m"]
                        t_eff = fb["temperature_effective_c"]
                    else:
                        h_eff = max(45.0, pbl_raw)
                        t_eff = temp_raw

                    chem = self.chemistry.compute_reaction_and_removal(
                        pm25=pm25_c,
                        pm10=pm10_c,
                        no2=no2_c,
                        o3=o3_c,
                        pbl_effective_m=h_eff,
                        temperature_c=t_eff,
                        relative_humidity_pct=rh,
                        sw_radiation_wm2=sw_rad,
                        precipitation_mm=rain,
                    )

                    # Local urban flux weighted by spatial urban hotspot density
                    local_flux = urban_flux_series[t] * self.urban_density_grid[r, c]
                    # External plume enters strongly on upwind (north/west) grid corridor
                    north_frac = r / max(1, self.rows - 1)
                    west_frac = 1.0 - (c / max(1, self.cols - 1))
                    inflow_weight = 0.65 + 0.70 * (0.5 * north_frac + 0.5 * west_frac)
                    ext_flux = external_flux_series[t] * inflow_weight
                    total_flux = local_flux + ext_flux

                    src_tendency[r, c, 0] = (total_flux[0] / h_eff) + chem["dpm25_chem_loss"]
                    src_tendency[r, c, 1] = (total_flux[1] / h_eff) + chem["dpm10_chem_loss"]
                    src_tendency[r, c, 2] = (total_flux[2] / h_eff) + chem["dno2_chem_loss"]
                    src_tendency[r, c, 3] = (total_flux[3] / h_eff) + chem["do3_chem_loss"]

                    k_eff_vals.append(
                        self.transport.effective_eddy_diffusivity(
                            pbl_effective_m=h_eff,
                            wind_speed_ms=ws,
                            inversion_active=bool(base_met.get("is_inversion_active")),
                        )
                    )

            mean_u = float(np.mean(u_grid))
            mean_v = float(np.mean(v_grid))
            plume_centroids.append(
                {
                    "hour_index": t,
                    "timestamp_utc": base_met.get("timestamp_utc"),
                    "centroid_lat": round(centroid_lat, 4),
                    "centroid_lon": round(centroid_lon, 4),
                    "peak_lat": round(float(self.geometry.lats[max_idx[0]]), 4),
                    "peak_lon": round(float(self.geometry.lons[max_idx[1]]), 4),
                    "peak_pm25": round(float(pm25_slice[max_idx]), 1),
                    "mean_pm25": round(float(np.mean(pm25_slice)), 1),
                    "mean_pm10": round(float(np.mean(curr[:, :, 1])), 1),
                    "mean_u_ms": round(mean_u, 2),
                    "mean_v_ms": round(mean_v, 2),
                }
            )

            if t < n_hours - 1:
                k_mean = float(np.mean(k_eff_vals))
                curr, step_stats = self.transport.step_2d_transport_grid(
                    conc_grid=curr,
                    u_grid_ms=u_grid,
                    v_grid_ms=v_grid,
                    dx_m=self.geometry.dx_m,
                    dy_m=self.geometry.dy_m,
                    k_diff_m2s=k_mean,
                    source_tendency_grid=src_tendency,
                    boundary_bg=bg,
                    dt_seconds=3600.0,
                )
                stability_stats.append(step_stats)

        return {
            "snapshots": np.stack(snapshots, axis=0),  # [T, rows, cols, 4]
            "plume_centroids": plume_centroids,
            "stability_stats": stability_stats,
            "dx_km": round(self.geometry.dx_m / 1000.0, 2),
            "dy_km": round(self.geometry.dy_m / 1000.0, 2),
            "rows": self.rows,
            "cols": self.cols,
            "lats": [round(float(x), 4) for x in self.geometry.lats],
            "lons": [round(float(x), 4) for x in self.geometry.lons],
        }

    def snapshot_to_geojson(
        self,
        conc_slice: np.ndarray,
        u_ms: float,
        v_ms: float,
        wind_speed_ms: float,
        wind_direction_deg: float,
    ) -> Dict[str, Any]:
        """Convert a `[rows, cols, 4]` concentration grid into a GeoJSON FeatureCollection."""
        features: List[Dict[str, Any]] = []
        for r, lat in enumerate(self.geometry.lats):
            for c, lon in enumerate(self.geometry.lons):
                pm25, pm10, no2, o3 = [round(float(val), 1) for val in conc_slice[r, c]]
                if pm25 > 250.0:
                    hazard, color = "Severe", "#be123c"
                elif pm25 > 120.0:
                    hazard, color = "Very Poor", "#ef4444"
                elif pm25 > 60.0:
                    hazard, color = "Poor", "#f97316"
                elif pm25 > 30.0:
                    hazard, color = "Moderate", "#eab308"
                else:
                    hazard, color = "Good", "#10b981"
                features.append(
                    {
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [round(float(lon), 4), round(float(lat), 4)]},
                        "properties": {
                            "row": r,
                            "col": c,
                            "pm25": pm25,
                            "pm10": pm10,
                            "no2": no2,
                            "o3": o3,
                            "hazard": hazard,
                            "marker_color": color,
                            "wind_u_ms": round(float(u_ms), 2),
                            "wind_v_ms": round(float(v_ms), 2),
                            "wind_speed_ms": round(float(wind_speed_ms), 2),
                            "wind_direction_deg": round(float(wind_direction_deg), 1),
                        },
                    }
                )
        return {"type": "FeatureCollection", "features": features}
