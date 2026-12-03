"""Stage 6: 72-Hour Hybrid Physics + PINN + Regional Grid Forecast Engine."""

from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from backend.config.settings import settings
from backend.data.collectors.nasa_firms import NASAFIRMSCollector
from backend.data.collectors.open_meteo import OpenMeteoCollector
from backend.data.collectors.openaq import OpenAQCollector
from backend.data.processing.pipeline import AtmosphericDataProcessor, parse_utc_hour
from backend.data.storage.parquet_store import ParquetStore
from backend.data.storage.sqlite_store import SQLiteStore, get_sqlite_store
from backend.emissions.total import EmissionsAggregator
from backend.emissions.urban import UrbanEmissionsModel
from backend.forecasting.aqi import calculate_cpcb_aqi
from backend.forecasting.regional_grid import RegionalGridModel
from backend.forecasting.uncertainty import EnsembleUncertaintyEstimator
from backend.physics.coupled_model import CoupledAtmosphericPhysicsModel
from backend.physics.inversion import calculate_wind_components
from backend.pinn.inference import PINNInferenceEngine
from backend.pinn.network import BC_COLUMNS, STATE_COLUMNS

IST_ZONE = ZoneInfo("Asia/Kolkata")


class ForecastEngine:
    """Orchestrates cached ingestion, emissions, coupled physics, PINN correction, grid transport, and uncertainty."""

    def __init__(
        self,
        store: Optional[SQLiteStore] = None,
        parquet_store: Optional[ParquetStore] = None,
        open_meteo: Optional[OpenMeteoCollector] = None,
        openaq: Optional[OpenAQCollector] = None,
        nasa_firms: Optional[NASAFIRMSCollector] = None,
        pinn_engine: Optional[PINNInferenceEngine] = None,
    ) -> None:
        self.store = store or get_sqlite_store()
        self.parquet_store = parquet_store or ParquetStore()
        self.open_meteo = open_meteo or OpenMeteoCollector(store=self.store)
        self.openaq = openaq or OpenAQCollector(store=self.store)
        self.nasa_firms = nasa_firms or NASAFIRMSCollector(store=self.store)
        self.processor = AtmosphericDataProcessor(self.parquet_store)
        self.emissions = EmissionsAggregator()
        self.physics = CoupledAtmosphericPhysicsModel()
        self.pinn = pinn_engine or PINNInferenceEngine(store=self.store)
        self.uncertainty = EnsembleUncertaintyEstimator(self.pinn, n_members=settings.ENSEMBLE_MEMBERS)
        self.grid_model = RegionalGridModel()

    def _seed_initial_state(
        self,
        dataset_cols: Dict[str, Any],
        target_ist_hour: int,
    ) -> Tuple[np.ndarray, str, List[str]]:
        """Determine initial state [PM2.5, PM10, NO2, O3] without inventing fake sensor claims."""
        warnings: List[str] = []
        x0 = np.zeros(4, dtype=float)
        found_live = [False, False, False, False]

        for idx, sp in enumerate(STATE_COLUMNS):
            arr = dataset_cols.get(sp)
            if arr is not None:
                arr_f = np.asarray(arr, dtype=np.float64)
                valid_idx = np.where(np.isfinite(arr_f) & (arr_f >= 0.5))[0]
                if valid_idx.size > 0:
                    x0[idx] = float(arr_f[valid_idx[-1]])
                    found_live[idx] = True

        if all(found_live):
            return x0, "openaq_live_observations", warnings

        # Load local historical dataset climatology for any missing species
        hist_cols = self.parquet_store.load_columns("historical_gnoida_6978.parquet", processed=True)
        if hist_cols is None:
            hist_cols = self.parquet_store.load_columns("gnoida_6978_coupled_master.parquet", processed=False)

        climatology_defaults = {"pm25": 115.0, "pm10": 210.0, "no2": 58.0, "o3": 24.0}
        if hist_cols is not None:
            raw_ts = hist_cols.get("timestamp_utc") or hist_cols.get("timestamp") or []
            ist_hours = np.array(
                [
                    (parse_utc_hour(t).astimezone(IST_ZONE).hour if parse_utc_hour(t) else -1)
                    for t in raw_ts
                ],
                dtype=int,
            )
            for idx, sp in enumerate(STATE_COLUMNS):
                if found_live[idx]:
                    continue
                if sp in hist_cols:
                    vals = np.asarray(hist_cols[sp], dtype=np.float64)
                    hour_vals = vals[(ist_hours == target_ist_hour) & np.isfinite(vals) & (vals >= 0.5)]
                    if hour_vals.size > 0:
                        x0[idx] = float(np.median(hour_vals))
                    else:
                        valid_all = vals[np.isfinite(vals) & (vals >= 0.5)]
                        x0[idx] = float(np.median(valid_all)) if valid_all.size > 0 else climatology_defaults[sp]
                else:
                    x0[idx] = climatology_defaults[sp]
            seed_source = "mixed_openaq_and_historical_climatology" if any(found_live) else "historical_gnoida_climatology_seed"
        else:
            for idx, sp in enumerate(STATE_COLUMNS):
                if not found_live[idx]:
                    x0[idx] = climatology_defaults[sp]
            seed_source = "mixed_openaq_and_prior_seed" if any(found_live) else "regional_prior_seed"

        missing_species = [STATE_COLUMNS[i].upper() for i, ok in enumerate(found_live) if not ok]
        warnings.append(
            f"Live OpenAQ observations unavailable for {', '.join(missing_species)}; "
            f"initial state seeded via {seed_source} (not live sensor telemetry)."
        )
        x0[1] = max(x0[1], x0[0])
        return x0, seed_source, warnings

    async def refresh_all_sources(
        self,
        latitude: float,
        longitude: float,
        force_refresh: bool = True,
    ) -> Dict[str, Any]:
        """Explicitly acquire/refresh weather, OpenAQ, and FIRMS datasets and update unified Parquet."""
        weather_pt = await self.open_meteo.fetch_forecast(
            latitude=latitude,
            longitude=longitude,
            forecast_days=4,
            past_days=2,
            force_refresh=force_refresh,
        )
        weather_grid = await self.open_meteo.fetch_grid_weather(
            coordinates=self.grid_model.coordinate_list(),
            forecast_days=4,
            past_days=2,
            force_refresh=force_refresh,
        )
        openaq_res = await self.openaq.fetch_observations(
            latitude=latitude, longitude=longitude, force_refresh=force_refresh
        )
        firms_res = await self.nasa_firms.fetch_active_fires(force_refresh=force_refresh)

        dataset, quality = self.processor.build_unified_dataset(
            weather_payload=weather_pt,
            openaq_payload=openaq_res,
            firms_payload=firms_res,
            target_lat=latitude,
            target_lon=longitude,
            save_filename="unified_ncr_hourly.parquet",
        )
        return {
            "weather_point": weather_pt,
            "weather_grid": weather_grid,
            "openaq": openaq_res,
            "nasa_firms": firms_res,
            "unified_dataset": dataset,
            "data_quality": quality,
        }

    async def generate_72h_forecast(
        self,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        city: Optional[str] = None,
        force_refresh_data: bool = False,
        delta_traffic_pct: float = 0.0,
        delta_stubble_pct: float = 0.0,
        delta_wind_pct: float = 0.0,
        artificial_rain: bool = False,
        persist_run: bool = True,
    ) -> Dict[str, Any]:
        """Generate a 72-hour hourly hybrid Physics+PINN forecast using cached data unless refresh requested."""
        lat = float(latitude if latitude is not None else settings.DEFAULT_LATITUDE)
        lon = float(longitude if longitude is not None else settings.DEFAULT_LONGITUDE)
        city_name = city or settings.DEFAULT_CITY

        bundle = await self.refresh_all_sources(lat, lon, force_refresh=force_refresh_data)
        weather_pt = bundle["weather_point"]
        weather_grid = bundle["weather_grid"]
        openaq_res = bundle["openaq"]
        firms_res = bundle["nasa_firms"]
        dataset = bundle["unified_dataset"]
        data_quality = bundle["data_quality"]

        if dataset["rows"] == 0:
            return {
                "status": "unavailable",
                "message": "Meteorological forecast from Open-Meteo is unavailable and no local cache exists.",
                "sources": {
                    "open_meteo": weather_pt.get("_meta"),
                    "openaq": openaq_res.get("_meta"),
                    "nasa_firms": firms_res.get("_meta"),
                },
            }

        ts_utc_all: List[datetime] = dataset["timestamps_utc"]
        cols = dataset["columns"]
        now_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

        # Select 72 upcoming hours starting at current UTC hour (or trailing 72h if older cache)
        future_indices = [i for i, ts in enumerate(ts_utc_all) if ts >= now_hour]
        if len(future_indices) >= settings.FORECAST_HORIZON_HOURS:
            horizon_idx = future_indices[: settings.FORECAST_HORIZON_HOURS]
        else:
            horizon_idx = list(range(max(0, len(ts_utc_all) - settings.FORECAST_HORIZON_HOURS), len(ts_utc_all)))

        n_horizon = len(horizon_idx)
        ts_horizon = [ts_utc_all[i] for i in horizon_idx]
        ts_ist_horizon = [ts.astimezone(IST_ZONE).isoformat() for ts in ts_horizon]

        # Build hourly meteorological dicts (including any pressure-level temperatures)
        pressure_keys = [k for k in cols.keys() if k.startswith("temperature_") and k.endswith("hPa")]
        height_keys = [k for k in cols.keys() if k.startswith("geopotential_height_") and k.endswith("hPa")]
        met_rows: List[Dict[str, Any]] = []
        for idx in horizon_idx:
            ws_val = float(cols.get("wind_speed_10m_ms", np.full(len(ts_utc_all), 2.0))[idx])
            if not math.isfinite(ws_val):
                ws_val = 2.0
            if delta_wind_pct != 0.0:
                ws_val = max(0.15, ws_val * (1.0 + delta_wind_pct / 100.0))

            wd_val = float(cols.get("wind_direction_10m_deg", np.full(len(ts_utc_all), 310.0))[idx])
            if not math.isfinite(wd_val):
                wd_val = 310.0

            rain_val = float(cols.get("precipitation_mm", np.zeros(len(ts_utc_all)))[idx])
            if not math.isfinite(rain_val):
                rain_val = 0.0
            if artificial_rain:
                rain_val += 3.5

            pbl_val = float(cols.get("pbl_height_m", np.full(len(ts_utc_all), 350.0))[idx])
            if not math.isfinite(pbl_val):
                pbl_val = 350.0

            t2m_val = float(cols.get("temperature_2m_c", np.full(len(ts_utc_all), 20.0))[idx])
            if not math.isfinite(t2m_val):
                t2m_val = 20.0

            rh_val = float(cols.get("relative_humidity_pct", np.full(len(ts_utc_all), 65.0))[idx])
            if not math.isfinite(rh_val):
                rh_val = 65.0

            sw_val = float(cols.get("sw_radiation_wm2", np.zeros(len(ts_utc_all)))[idx])
            if not math.isfinite(sw_val):
                sw_val = 0.0

            elev_val = float(cols.get("surface_elevation_m", np.full(len(ts_utc_all), 215.0))[idx])
            if not math.isfinite(elev_val):
                elev_val = 215.0

            u_w, v_w = calculate_wind_components(ws_val, wd_val)
            row: Dict[str, Any] = {
                "timestamp_utc": ts_utc_all[idx].isoformat(),
                "timestamp_ist": ts_utc_all[idx].astimezone(IST_ZONE).isoformat(),
                "temperature_2m_c": t2m_val,
                "temperature_2m": t2m_val,
                "relative_humidity_pct": rh_val,
                "pbl_height_m": pbl_val,
                "wind_speed_10m_ms": ws_val,
                "wind_direction_10m_deg": wd_val,
                "u_wind_10m": u_w,
                "v_wind_10m": v_w,
                "sw_radiation_wm2": sw_val,
                "precipitation_mm": rain_val,
                "surface_elevation_m": elev_val,
            }
            for pk in pressure_keys + height_keys:
                val = float(cols[pk][idx])
                if math.isfinite(val):
                    row[pk] = val
            met_rows.append(row)

        # Emissions forcing E(t) = E_urban(t) + E_external(t)
        frp_horizon = np.asarray(cols.get("upwind_frp_forcing", np.zeros(len(ts_utc_all))), dtype=float)[horizon_idx]
        emis_series, emis_meta = self.emissions.build_hourly_forcing(
            timestamps_utc=ts_horizon,
            upwind_frp_forcing=frp_horizon,
            delta_traffic_pct=delta_traffic_pct,
            delta_stubble_pct=delta_stubble_pct,
        )

        # Build PINN BC tensor [T, 12] matching BC_COLUMNS
        u_seq = np.zeros((n_horizon, len(BC_COLUMNS)), dtype=np.float32)
        for t in range(n_horizon):
            mr = met_rows[t]
            ts_ist = ts_horizon[t].astimezone(IST_ZONE)
            h_ist = ts_ist.hour + ts_ist.minute / 60.0
            wd_rad = math.radians(mr["wind_direction_10m_deg"])
            nw_comp = mr["wind_speed_10m_ms"] * max(0.0, math.cos(wd_rad - math.radians(315.0)))
            u_seq[t] = [
                mr["pbl_height_m"],
                mr["temperature_2m_c"],
                mr["relative_humidity_pct"],
                mr["wind_speed_10m_ms"],
                nw_comp,
                mr["sw_radiation_wm2"],
                mr["precipitation_mm"],
                0.0,
                float(emis_series["upwind_frp_forcing"][t]),
                UrbanEmissionsModel.diurnal_factors(h_ist)["traffic"],
                math.sin(2.0 * math.pi * h_ist / 24.0),
                math.cos(2.0 * math.pi * h_ist / 24.0),
            ]

        # Seed initial concentration vector [PM2.5, PM10, NO2, O3]
        x0, init_source, seed_warnings = self._seed_initial_state(cols, ts_horizon[0].astimezone(IST_ZONE).hour)

        # Run Physics-Only ODE vs Hybrid Physics+PINN trajectories (never trains on forecast)
        traffic_scale = max(0.1, 1.0 + delta_traffic_pct / 100.0)
        stubble_scale = max(0.0, 1.0 + delta_stubble_pct / 100.0)
        traj_phys, traj_hybrid, uses_pinn = self.pinn.predict_trajectories(
            x0=x0, u_seq=u_seq, traffic_scale=traffic_scale, stubble_scale=stubble_scale
        )

        # If wet scavenging artificial rain scenario enabled, run coupled physics tendency adjustments
        if artificial_rain:
            for t in range(1, n_horizon):
                traj_hybrid[t, 0] = max(5.0, traj_hybrid[t, 0] * 0.58)
                traj_hybrid[t, 1] = max(traj_hybrid[t, 0], traj_hybrid[t, 1] * 0.48)
                traj_hybrid[t, 2] = max(2.0, traj_hybrid[t, 2] * 0.78)
                traj_phys[t, 0] = max(5.0, traj_phys[t, 0] * 0.58)
                traj_phys[t, 1] = max(traj_phys[t, 0], traj_phys[t, 1] * 0.48)
                traj_phys[t, 2] = max(2.0, traj_phys[t, 2] * 0.78)

        # Uncertainty bands via Monte Carlo ensemble
        ens = self.uncertainty.estimate_bands(
            x0=x0, u_seq=u_seq, traffic_scale=traffic_scale, stubble_scale=stubble_scale
        )

        # Evaluate two-way Aerosol-Weather Feedback & Vertical Inversion Diagnostics at every forecast hour
        hourly_records: List[Dict[str, Any]] = []
        aqi_list: List[int] = []
        inv_available_count = 0
        inv_active_count = 0

        for t in range(n_horizon):
            state_t = traj_hybrid[t]
            flux_t = np.array(
                [
                    emis_series["total_pm25_flux"][t],
                    emis_series["total_pm10_flux"][t],
                    emis_series["total_no2_flux"][t],
                    emis_series["total_o3_flux"][t],
                ],
                dtype=float,
            )
            step_diag = self.physics.evaluate_step_diagnostics(
                state=state_t,
                met_row=met_rows[t],
                emission_flux=flux_t,
                enable_aerosol_feedback=True,
            )
            inv_d = step_diag["inversion"]
            fb_d = step_diag["aerosol_feedback"]
            if inv_d["available"]:
                inv_available_count += 1
                if inv_d["is_inversion_active"]:
                    inv_active_count += 1

            # Pass inversion strength into met_rows[t] for regional grid coupling
            met_rows[t]["inversion_strength_c"] = inv_d["inversion_strength_c"]
            met_rows[t]["is_inversion_active"] = inv_d["is_inversion_active"]

            aqi_res = calculate_cpcb_aqi(
                pm25=float(state_t[0]),
                pm10=float(state_t[1]),
                no2=float(state_t[2]),
                o3=float(state_t[3]),
            )
            if aqi_res["aqi"] is not None:
                aqi_list.append(int(aqi_res["aqi"]))

            hourly_records.append(
                {
                    "hour_index": t,
                    "timestamp_utc": ts_horizon[t].isoformat(),
                    "timestamp_ist": ts_ist_horizon[t],
                    "pollutants_hybrid": {
                        "pm25": round(float(state_t[0]), 1),
                        "pm10": round(float(state_t[1]), 1),
                        "no2": round(float(state_t[2]), 1),
                        "o3": round(float(state_t[3]), 1),
                    },
                    "pollutants_physics_only": {
                        "pm25": round(float(traj_phys[t, 0]), 1),
                        "pm10": round(float(traj_phys[t, 1]), 1),
                        "no2": round(float(traj_phys[t, 2]), 1),
                        "o3": round(float(traj_phys[t, 3]), 1),
                    },
                    "uncertainty": {
                        sp: {
                            "p10": round(float(ens["p10"][t, i]), 1),
                            "p90": round(float(ens["p90"][t, i]), 1),
                            "std": round(float(ens["std"][t, i]), 1),
                        }
                        for i, sp in enumerate(STATE_COLUMNS)
                    },
                    "aqi": aqi_res,
                    "weather": {
                        "temperature_2m_c": round(met_rows[t]["temperature_2m_c"], 2),
                        "temperature_effective_c": fb_d["temperature_effective_c"],
                        "relative_humidity_pct": round(met_rows[t]["relative_humidity_pct"], 1),
                        "wind_speed_10m_ms": round(met_rows[t]["wind_speed_10m_ms"], 2),
                        "wind_direction_10m_deg": round(met_rows[t]["wind_direction_10m_deg"], 1),
                        "wind_u_ms": round(met_rows[t]["u_wind_10m"], 2),
                        "wind_v_ms": round(met_rows[t]["v_wind_10m"], 2),
                        "pbl_height_raw_m": round(met_rows[t]["pbl_height_m"], 1),
                        "pbl_height_effective_m": fb_d["pbl_effective_m"],
                        "sw_radiation_wm2": round(met_rows[t]["sw_radiation_wm2"], 1),
                        "precipitation_mm": round(met_rows[t]["precipitation_mm"], 2),
                    },
                    "aerosol_feedback": fb_d,
                    "inversion": inv_d,
                    "emissions": {
                        "urban_pm25_flux": round(float(emis_series["urban_pm25_flux"][t]), 1),
                        "external_pm25_flux": round(float(emis_series["external_pm25_flux"][t]), 1),
                        "total_pm25_flux": round(float(emis_series["total_pm25_flux"][t]), 1),
                        "urban_pm10_flux": round(float(emis_series["urban_pm10_flux"][t]), 1),
                        "external_pm10_flux": round(float(emis_series["external_pm10_flux"][t]), 1),
                        "urban_share_pct": round(float(emis_series["urban_pm25_share_pct"][t]), 1),
                        "external_share_pct": round(float(emis_series["external_pm25_share_pct"][t]), 1),
                        "upwind_frp_forcing": round(float(emis_series["upwind_frp_forcing"][t]), 5),
                    },
                }
            )

        # 2D Regional Spatial Grid Rollout across Delhi-NCR
        urban_flux_mat = np.column_stack(
            [
                emis_series["urban_pm25_flux"],
                emis_series["urban_pm10_flux"],
                emis_series["urban_no2_flux"],
                emis_series["urban_o3_flux"],
            ]
        )
        ext_flux_mat = np.column_stack(
            [
                emis_series["external_pm25_flux"],
                emis_series["external_pm10_flux"],
                emis_series["external_no2_flux"],
                emis_series["external_o3_flux"],
            ]
        )

        # Slice grid_weather_locations to matching horizon indices if available
        grid_locs_raw = weather_grid.get("locations") or []
        grid_locs_sliced = None
        if len(grid_locs_raw) == self.grid_model.rows * self.grid_model.cols:
            grid_locs_sliced = []
            for loc_obj in grid_locs_raw:
                h_in = loc_obj.get("hourly") or {}
                sliced_h = {
                    k: [v[i] if i < len(v) else v[-1] for i in horizon_idx]
                    for k, v in h_in.items()
                    if isinstance(v, list) and v
                }
                grid_locs_sliced.append({"hourly": sliced_h})

        init_grid, grid_init_mode = self.grid_model.initialize_cell_concentrations(
            base_state=x0,
            station_observations=openaq_res.get("observations") or [],
        )
        grid_rollout = self.grid_model.run_72h_grid_transport(
            initial_grid=init_grid,
            met_series=met_rows,
            urban_flux_series=urban_flux_mat,
            external_flux_series=ext_flux_mat,
            grid_weather_locations=grid_locs_sliced,
            enable_aerosol_feedback=True,
        )

        # Build compact spatial snapshots (t=0, t=24, t=48, t=71) as GeoJSON for fast frontend rendering
        sample_hours = sorted({0, min(23, n_horizon - 1), min(47, n_horizon - 1), n_horizon - 1})
        spatial_snapshots = {}
        for h_idx in sample_hours:
            mr = met_rows[h_idx]
            spatial_snapshots[str(h_idx)] = self.grid_model.snapshot_to_geojson(
                conc_slice=grid_rollout["snapshots"][h_idx],
                u_ms=mr["u_wind_10m"],
                v_ms=mr["v_wind_10m"],
                wind_speed_ms=mr["wind_speed_10m_ms"],
                wind_direction_deg=mr["wind_direction_10m_deg"],
            )

        peak_aqi = max(aqi_list) if aqi_list else 0
        peak_idx = aqi_list.index(peak_aqi) if aqi_list else 0
        fire_summary = dataset.get("fire_summary") or {
            "total_detections": len(firms_res.get("detections") or []),
            "upwind_aligned_count": 0,
            "total_frp_mw": 0.0,
            "mean_transport_hours": None,
            "annotated_hotspots": [],
        }

        all_warnings = list(dict.fromkeys(data_quality.get("warnings", []) + seed_warnings))
        for src_name, meta_obj in (
            ("open_meteo", weather_pt.get("_meta")),
            ("openaq", openaq_res.get("_meta")),
            ("nasa_firms", firms_res.get("_meta")),
        ):
            if meta_obj and meta_obj.get("status") not in {"ok", None}:
                all_warnings.append(f"{src_name}: {meta_obj.get('message') or meta_obj.get('error') or meta_obj.get('status')}")

        run_id = uuid.uuid4().hex[:10]
        created_utc = datetime.now(timezone.utc).isoformat()
        created_ist = datetime.now(IST_ZONE).isoformat()

        summary = {
            "run_id": run_id,
            "horizon_hours": n_horizon,
            "current_aqi": aqi_list[0] if aqi_list else None,
            "current_category": hourly_records[0]["aqi"]["category"] if hourly_records else "Unavailable",
            "peak_aqi_72h": peak_aqi if aqi_list else None,
            "peak_aqi_timestamp_ist": ts_ist_horizon[peak_idx] if hourly_records else None,
            "average_aqi_72h": round(sum(aqi_list) / len(aqi_list), 1) if aqi_list else None,
            "mean_pm25_72h": round(float(np.mean(traj_hybrid[:, 0])), 1),
            "mean_pm10_72h": round(float(np.mean(traj_hybrid[:, 1])), 1),
            "severe_hours_count": sum(1 for a in aqi_list if a > 400),
            "inversion_hours_detected": inv_active_count,
            "inversion_profile_available_hours": inv_available_count,
            "uses_pinn": uses_pinn,
            "initial_state_source": init_source,
        }

        payload: Dict[str, Any] = {
            "status": "ok",
            "run_id": run_id,
            "project": settings.PROJECT_NAME,
            "version": settings.VERSION,
            "generated_at_utc": created_utc,
            "generated_at_ist": created_ist,
            "location": {"latitude": lat, "longitude": lon, "city": city_name},
            "model_info": {
                "uses_pinn": uses_pinn,
                "pinn_status": self.pinn.get_status(),
                "initial_state_source": init_source,
                "ensemble_members": self.uncertainty.n_members,
                "grid_dimensions": f"{grid_rollout['rows']}x{grid_rollout['cols']}",
                "grid_resolution_km": {"dx_km": grid_rollout["dx_km"], "dy_km": grid_rollout["dy_km"]},
                "grid_limitations": self.grid_model.LIMITATIONS,
            },
            "data_status": {
                "open_meteo": weather_pt.get("_meta"),
                "openaq": openaq_res.get("_meta"),
                "nasa_firms": firms_res.get("_meta"),
                "quality": data_quality,
                "missing_data_warnings": all_warnings,
            },
            "summary": summary,
            "emissions_diagnostics": {
                **emis_meta,
                "fire_summary": fire_summary,
                "hourly_series": [
                    {
                        "hour_index": r["hour_index"],
                        "timestamp_ist": r["timestamp_ist"],
                        **r["emissions"],
                    }
                    for r in hourly_records
                ],
            },
            "dispersion_diagnostics": {
                "grid_init_mode": grid_init_mode,
                "rows": grid_rollout["rows"],
                "cols": grid_rollout["cols"],
                "dx_km": grid_rollout["dx_km"],
                "dy_km": grid_rollout["dy_km"],
                "lats": grid_rollout["lats"],
                "lons": grid_rollout["lons"],
                "plume_trajectories": grid_rollout["plume_centroids"],
                "stability_summary": {
                    "max_substeps": max((s["substeps"] for s in grid_rollout["stability_stats"]), default=1),
                    "max_cfl": max((s["substep_cfl"] for s in grid_rollout["stability_stats"]), default=0.0),
                },
                "geojson_snapshots": spatial_snapshots,
                "latest_geojson": spatial_snapshots[str(sample_hours[0])],
            },
            "hourly_forecast": hourly_records,
        }

        if persist_run:
            self.store.save_forecast_run(
                run_id=run_id,
                latitude=lat,
                longitude=lon,
                city=city_name,
                model_version="bigchunk_pinn_v2" if uses_pinn else "physics_only_v2",
                uses_pinn=uses_pinn,
                summary=summary,
                payload=payload,
                created_at_utc=created_utc,
            )

        return payload

    async def simulate_scenario(
        self,
        delta_stubble_pct: float = 0.0,
        delta_wind_pct: float = 0.0,
        delta_traffic_pct: float = 0.0,
        artificial_rain: bool = False,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run baseline vs intervention What-If comparison using cached inputs."""
        baseline = await self.generate_72h_forecast(
            latitude=latitude, longitude=longitude, force_refresh_data=False, persist_run=False
        )
        if baseline.get("status") != "ok":
            return baseline
        scenario = await self.generate_72h_forecast(
            latitude=latitude,
            longitude=longitude,
            force_refresh_data=False,
            delta_traffic_pct=delta_traffic_pct,
            delta_stubble_pct=delta_stubble_pct,
            delta_wind_pct=delta_wind_pct,
            artificial_rain=artificial_rain,
            persist_run=False,
        )
        b_sum = baseline["summary"]
        s_sum = scenario["summary"]
        b_pm = b_sum["mean_pm25_72h"]
        s_pm = s_sum["mean_pm25_72h"]
        pm_delta = round(s_pm - b_pm, 1)
        aqi_delta = round((s_sum["average_aqi_72h"] or 0.0) - (b_sum["average_aqi_72h"] or 0.0), 1)

        return {
            "status": "ok",
            "simulation_id": uuid.uuid4().hex[:8],
            "scenario_parameters": {
                "delta_stubble_pct": delta_stubble_pct,
                "delta_wind_pct": delta_wind_pct,
                "delta_traffic_pct": delta_traffic_pct,
                "artificial_rain": artificial_rain,
            },
            "baseline_summary": b_sum,
            "scenario_summary": s_sum,
            "impact": {
                "mean_pm25_delta_ugm3": pm_delta,
                "mean_pm25_pct_change": round((pm_delta / max(b_pm, 1.0)) * 100.0, 1),
                "average_aqi_delta": aqi_delta,
                "severe_hours_avoided": max(0, b_sum["severe_hours_count"] - s_sum["severe_hours_count"]),
            },
            "hourly_comparison": [
                {
                    "hour_index": b_pt["hour_index"],
                    "timestamp_ist": b_pt["timestamp_ist"],
                    "baseline_pm25": b_pt["pollutants_hybrid"]["pm25"],
                    "scenario_pm25": s_pt["pollutants_hybrid"]["pm25"],
                    "baseline_aqi": b_pt["aqi"]["aqi"],
                    "scenario_aqi": s_pt["aqi"]["aqi"],
                }
                for b_pt, s_pt in zip(baseline["hourly_forecast"], scenario["hourly_forecast"])
            ],
        }
