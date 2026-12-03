"""Stage 2: Unified local data-processing pipeline using NumPy, PyArrow, and standard UTC/IST timezones."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from backend.data.storage.parquet_store import ParquetStore
from backend.emissions.external import ExternalEmissionsModel

IST_ZONE = ZoneInfo("Asia/Kolkata")

# STP (25°C, 1 atm) conversion factors from ppb -> µg/m³
PPB_TO_UGM3: Dict[str, float] = {
    "no2": 1.88,
    "o3": 1.96,
    "so2": 2.62,
    "no": 1.23,
    "co": 1.15,
}

# Physical validity bounds (µg/m³ for PM2.5/PM10/NO2/O3/SO2, mg/m³ for CO)
VALID_SENSOR_BOUNDS: Dict[str, Tuple[float, float]] = {
    "pm25": (0.0, 1500.0),
    "pm10": (0.0, 2000.0),
    "no2": (0.0, 1000.0),
    "o3": (0.0, 800.0),
    "so2": (0.0, 1000.0),
    "co": (0.0, 50.0),
}

POLLUTANT_COLUMNS = ["pm25", "pm10", "no2", "o3", "so2", "co"]


def parse_utc_hour(raw_ts: Any) -> Optional[datetime]:
    """Parse ISO string or datetime into a UTC-aware datetime floored to the hour."""
    if raw_ts is None:
        return None
    try:
        if isinstance(raw_ts, datetime):
            dt = raw_ts
        else:
            s = str(raw_ts).strip()
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return dt.replace(minute=0, second=0, microsecond=0)
    except (TypeError, ValueError):
        return None


def format_ist_iso(dt_utc: datetime) -> str:
    d = dt_utc if dt_utc.tzinfo else dt_utc.replace(tzinfo=timezone.utc)
    return d.astimezone(IST_ZONE).isoformat()


def convert_pollutant_to_standard_unit(parameter: str, value: float, unit: str) -> Tuple[float, str]:
    """Convert raw pollutant reading into standardized BIGCHUNK units.

    - PM2.5, PM10, NO2, O3, SO2 -> `µg/m³`
    - CO -> `mg/m³`
    """
    p = parameter.lower().strip()
    u = (unit or "").lower().strip().replace("ug/m3", "µg/m³").replace("ug/m^3", "µg/m³")

    if value is None or not math.isfinite(value):
        return float("nan"), "non_finite"

    if p == "co":
        if u in {"mg/m³", "mg/m3", "mg/m^3", ""}:
            return float(value), "ok"
        if u in {"µg/m³"}:
            return float(value) / 1000.0, "converted_ugm3_to_mgm3"
        if u == "ppm":
            return float(value) * PPB_TO_UGM3["co"], "converted_ppm_to_mgm3"
        if u == "ppb":
            return (float(value) * PPB_TO_UGM3["co"]) / 1000.0, "converted_ppb_to_mgm3"
        return float(value), f"unrecognized_unit:{u}"

    if u in {"µg/m³", "µg/m3", ""}:
        return float(value), "ok"
    if u in {"mg/m³", "mg/m3", "mg/m^3"}:
        return float(value) * 1000.0, "converted_mgm3_to_ugm3"
    if u == "ppb" and p in PPB_TO_UGM3:
        return float(value) * PPB_TO_UGM3[p], "converted_ppb_to_ugm3"
    if u == "ppm" and p in PPB_TO_UGM3:
        return float(value) * 1000.0 * PPB_TO_UGM3[p], "converted_ppm_to_mgm3" if False else "converted_ppm_to_ugm3"

    return float(value), f"unrecognized_unit:{u}"


def _to_float_array(values: Sequence[Any]) -> np.ndarray:
    arr = np.empty(len(values), dtype=np.float64)
    for i, v in enumerate(values):
        if v is None:
            arr[i] = np.nan
        else:
            try:
                f = float(v)
                arr[i] = f if math.isfinite(f) else np.nan
            except (TypeError, ValueError):
                arr[i] = np.nan
    return arr


class AtmosphericDataProcessor:
    """Cleans, standardizes, validates, aligns, and stores hourly atmospheric datasets in Parquet."""

    def __init__(self, parquet_store: Optional[ParquetStore] = None) -> None:
        self.parquet_store = parquet_store or ParquetStore()

    @staticmethod
    def _validate_array(arr: np.ndarray, param: str) -> Tuple[np.ndarray, List[str], np.ndarray]:
        """Flag invalid/out-of-range values as NaN; never replace missing readings with 0."""
        lo, hi = VALID_SENSOR_BOUNDS[param]
        cleaned = np.array(arr, dtype=np.float64, copy=True)
        invalid_mask = np.isfinite(cleaned) & ((cleaned < lo) | (cleaned > hi))
        cleaned[invalid_mask] = np.nan
        is_missing = ~np.isfinite(cleaned)
        qc_flags: List[str] = []
        for idx in range(len(cleaned)):
            if invalid_mask[idx]:
                qc_flags.append("invalid_out_of_range")
            elif is_missing[idx]:
                qc_flags.append("missing")
            else:
                qc_flags.append("valid")
        return cleaned, qc_flags, is_missing

    def process_weather_payload(self, weather_payload: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize Open-Meteo JSON hourly payload into a deduplicated UTC-sorted column dict."""
        hourly = weather_payload.get("hourly") or {}
        raw_times = hourly.get("time") or []
        if not raw_times:
            return {"rows": 0, "timestamps_utc": [], "columns": {}}

        parsed: List[Tuple[datetime, int]] = []
        seen_ts: Dict[datetime, int] = {}
        for idx, t_str in enumerate(raw_times):
            dt = parse_utc_hour(t_str)
            if dt is not None:
                seen_ts[dt] = idx

        sorted_items = sorted(seen_ts.items(), key=lambda kv: kv[0])
        timestamps_utc = [kv[0] for kv in sorted_items]
        order = [kv[1] for kv in sorted_items]
        n = len(timestamps_utc)

        cols: Dict[str, Any] = {}
        for key, vals in hourly.items():
            if key == "time" or not isinstance(vals, list):
                continue
            reordered = [vals[i] if i < len(vals) else None for i in order]
            cols[key] = _to_float_array(reordered)

        # Standardize meteorology aliases
        if "temperature_2m" in cols:
            cols["temperature_2m_c"] = cols["temperature_2m"].copy()
        if "relative_humidity_2m" in cols:
            cols["relative_humidity_pct"] = np.clip(cols["relative_humidity_2m"], 0.0, 100.0)
        if "boundary_layer_height" in cols:
            cols["pbl_height_m"] = np.maximum(cols["boundary_layer_height"], 10.0)
        if "shortwave_radiation" in cols:
            cols["sw_radiation_wm2"] = np.maximum(cols["shortwave_radiation"], 0.0)
        if "precipitation" in cols:
            cols["precipitation_mm"] = np.maximum(cols["precipitation"], 0.0)

        if "wind_speed_10m" in cols and "wind_direction_10m" in cols:
            ws = np.maximum(cols["wind_speed_10m"], 0.0)
            wd_deg = np.mod(cols["wind_direction_10m"], 360.0)
            wd_rad = np.deg2rad(wd_deg)
            cols["wind_speed_10m_ms"] = ws
            cols["wind_direction_10m_deg"] = wd_deg
            cols["u_wind_10m"] = -ws * np.sin(wd_rad)
            cols["v_wind_10m"] = -ws * np.cos(wd_rad)
            cols["nw_wind_component"] = ws * np.maximum(0.0, np.cos(wd_rad - np.deg2rad(315.0)))

        elev = weather_payload.get("elevation")
        if elev is not None:
            cols["surface_elevation_m"] = np.full(n, float(elev), dtype=np.float64)

        cols["weather_source"] = [weather_payload.get("_meta", {}).get("source", "open_meteo")] * n
        return {"rows": n, "timestamps_utc": timestamps_utc, "columns": cols}

    def process_openaq_observations(
        self,
        openaq_payload: Dict[str, Any],
    ) -> Dict[datetime, Dict[str, Any]]:
        """Clean, convert units, deduplicate per station-hour, and compute hourly station averages."""
        raw_obs = openaq_payload.get("observations") or []
        if not raw_obs:
            return {}

        # Group by (hour_utc, station_id, parameter) to deduplicate duplicate station reports first
        station_hour_buckets: Dict[Tuple[datetime, Any, str], List[float]] = {}
        for item in raw_obs:
            param = str(item.get("parameter", "")).lower().strip()
            if param not in VALID_SENSOR_BOUNDS:
                continue
            ts_hour = parse_utc_hour(item.get("timestamp_utc"))
            if ts_hour is None:
                continue
            raw_val = item.get("value")
            if raw_val is None:
                continue
            val_std, _ = convert_pollutant_to_standard_unit(param, float(raw_val), str(item.get("units", "")))
            lo, hi = VALID_SENSOR_BOUNDS[param]
            if not math.isfinite(val_std) or val_std < lo or val_std > hi:
                continue
            key = (ts_hour, item.get("station_id"), param)
            station_hour_buckets.setdefault(key, []).append(val_std)

        # Average across stations per (hour_utc, parameter)
        hourly_param_vals: Dict[Tuple[datetime, str], List[float]] = {}
        hourly_stations: Dict[datetime, set] = {}
        for (ts_hour, st_id, param), vals in station_hour_buckets.items():
            st_mean = sum(vals) / len(vals)
            hourly_param_vals.setdefault((ts_hour, param), []).append(st_mean)
            hourly_stations.setdefault(ts_hour, set()).add(st_id)

        result: Dict[datetime, Dict[str, Any]] = {}
        for (ts_hour, param), vals in hourly_param_vals.items():
            row = result.setdefault(ts_hour, {"aq_station_count": len(hourly_stations.get(ts_hour, set()))})
            row[param] = sum(vals) / len(vals)
        return result

    def build_unified_dataset(
        self,
        weather_payload: Dict[str, Any],
        openaq_payload: Optional[Dict[str, Any]] = None,
        firms_payload: Optional[Dict[str, Any]] = None,
        target_lat: float = 28.6139,
        target_lon: float = 77.2090,
        save_filename: Optional[str] = "unified_ncr_hourly.parquet",
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Synchronize weather, pollution, and fire forcing into an hourly UTC dataset with IST display."""
        met = self.process_weather_payload(weather_payload)
        n = met["rows"]
        if n == 0:
            return {"rows": 0, "timestamps_utc": [], "timestamps_ist": [], "columns": {}}, {
                "rows": 0,
                "warnings": ["Weather dataset is empty; cannot construct unified atmospheric timeline."],
                "pollutant_availability": {},
            }

        timestamps_utc: List[datetime] = met["timestamps_utc"]
        cols: Dict[str, Any] = dict(met["columns"])
        cols["timestamp_utc"] = timestamps_utc

        aq_by_hour = self.process_openaq_observations(openaq_payload or {})
        station_counts = np.zeros(n, dtype=np.int64)
        for idx, ts in enumerate(timestamps_utc):
            if ts in aq_by_hour:
                station_counts[idx] = int(aq_by_hour[ts].get("aq_station_count", 0))
        cols["aq_station_count"] = station_counts

        for param in POLLUTANT_COLUMNS:
            raw_arr = np.full(n, np.nan, dtype=np.float64)
            for idx, ts in enumerate(timestamps_utc):
                if ts in aq_by_hour and param in aq_by_hour[ts]:
                    raw_arr[idx] = float(aq_by_hour[ts][param])
            cleaned, qc_flags, is_missing = self._validate_array(raw_arr, param)
            cols[param] = cleaned
            cols[f"{param}_qc"] = qc_flags
            cols[f"{param}_is_missing"] = is_missing

        # External NASA FIRMS forcing
        detections = (firms_payload or {}).get("detections") or []
        fire_forcing, fire_summary = ExternalEmissionsModel.compute_upwind_fire_forcing(
            timestamps_utc=timestamps_utc,
            detections=detections,
            target_lat=target_lat,
            target_lon=target_lon,
            wind_speed_ms=cols.get("wind_speed_10m_ms"),
            wind_direction_deg=cols.get("wind_direction_10m_deg"),
        )
        cols["upwind_frp_forcing"] = fire_forcing
        cols["active_fire_count"] = np.full(n, int(fire_summary["total_detections"]), dtype=np.int64)

        # IST display strings & cyclical features
        timestamps_ist: List[str] = []
        sin_h = np.zeros(n, dtype=np.float64)
        cos_h = np.zeros(n, dtype=np.float64)
        sin_doy = np.zeros(n, dtype=np.float64)
        cos_doy = np.zeros(n, dtype=np.float64)
        for idx, ts in enumerate(timestamps_utc):
            ist_dt = ts.astimezone(IST_ZONE)
            timestamps_ist.append(ist_dt.isoformat())
            h = ist_dt.hour + ist_dt.minute / 60.0
            doy = ist_dt.timetuple().tm_yday
            sin_h[idx] = math.sin(2.0 * math.pi * h / 24.0)
            cos_h[idx] = math.cos(2.0 * math.pi * h / 24.0)
            sin_doy[idx] = math.sin(2.0 * math.pi * doy / 365.25)
            cos_doy[idx] = math.cos(2.0 * math.pi * doy / 365.25)

        cols["timestamp_ist"] = timestamps_ist
        cols["sin_hour"] = sin_h
        cols["cos_hour"] = cos_h
        cols["sin_doy"] = sin_doy
        cols["cos_doy"] = cos_doy

        dataset = {
            "rows": n,
            "timestamps_utc": timestamps_utc,
            "timestamps_ist": timestamps_ist,
            "columns": cols,
            "fire_summary": fire_summary,
        }
        quality = self.summarize_quality(dataset)
        if save_filename:
            self.parquet_store.save_columns(cols, save_filename, processed=True)

        return dataset, quality

    def process_historical_gnoida_dataset(
        self,
        raw_filename: str = "gnoida_6978_coupled_master.parquet",
        processed_filename: str = "historical_gnoida_6978.parquet",
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Load historical Greater Noida Parquet via PyArrow and standardize UTC/IST schema & QC flags."""
        cols = self.parquet_store.load_columns(raw_filename, processed=False)
        if cols is None:
            raise FileNotFoundError(f"Historical dataset not found in {self.parquet_store.raw_dir / raw_filename}")

        raw_ts_list = cols.get("timestamp") or cols.get("timestamp_utc") or []
        parsed_rows: Dict[datetime, int] = {}
        for idx, raw_t in enumerate(raw_ts_list):
            dt = parse_utc_hour(raw_t)
            if dt is not None:
                parsed_rows[dt] = idx

        sorted_items = sorted(parsed_rows.items(), key=lambda kv: kv[0])
        timestamps_utc = [kv[0] for kv in sorted_items]
        order = np.array([kv[1] for kv in sorted_items], dtype=np.int64)
        n = len(timestamps_utc)

        std_cols: Dict[str, Any] = {"timestamp_utc": timestamps_utc}
        for name, vals in cols.items():
            if name in {"timestamp", "timestamp_utc"}:
                continue
            if isinstance(vals, np.ndarray):
                std_cols[name] = vals[order]
            else:
                std_cols[name] = [vals[i] for i in order]

        aliases = {
            "era5_temperature_2m": "temperature_2m_c",
            "era5_relative_humidity_2m": "relative_humidity_pct",
            "era5_boundary_layer_height": "pbl_height_m",
            "era5_shortwave_radiation": "sw_radiation_wm2",
            "era5_precipitation": "precipitation_mm",
            "era5_wind_speed_10m": "wind_speed_10m_ms",
            "era5_wind_direction_10m": "wind_direction_10m_deg",
            "era5_u_wind_10m": "u_wind_10m",
            "era5_v_wind_10m": "v_wind_10m",
            "era5_surface_pressure": "surface_pressure_hpa",
        }
        for src, dst in aliases.items():
            if src in std_cols:
                std_cols[dst] = np.asarray(std_cols[src], dtype=np.float64)

        if "wind_speed_10m_ms" in std_cols and "wind_direction_10m_deg" in std_cols:
            ws = np.maximum(std_cols["wind_speed_10m_ms"], 0.0)
            wd_rad = np.deg2rad(std_cols["wind_direction_10m_deg"])
            std_cols["nw_wind_component"] = ws * np.maximum(0.0, np.cos(wd_rad - np.deg2rad(315.0)))

        # Validate pollutants WITHOUT replacing missing observations with zero
        for param in POLLUTANT_COLUMNS:
            raw_arr = (
                np.asarray(std_cols[param], dtype=np.float64)
                if param in std_cols
                else np.full(n, np.nan, dtype=np.float64)
            )
            cleaned, qc_flags, is_missing = self._validate_array(raw_arr, param)
            std_cols[param] = cleaned
            std_cols[f"{param}_qc"] = qc_flags
            std_cols[f"{param}_is_missing"] = is_missing

        timestamps_ist = [ts.astimezone(IST_ZONE).isoformat() for ts in timestamps_utc]
        std_cols["timestamp_ist"] = timestamps_ist
        std_cols["data_source"] = ["gnoida_6978_historical_openaq_era5_firms"] * n

        dataset = {
            "rows": n,
            "timestamps_utc": timestamps_utc,
            "timestamps_ist": timestamps_ist,
            "columns": std_cols,
        }
        quality = self.summarize_quality(dataset)
        self.parquet_store.save_columns(std_cols, processed_filename, processed=True)
        return dataset, quality

    @staticmethod
    def summarize_quality(
        dataset: Dict[str, Any],
        reference_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Evaluate sensor completeness strictly over elapsed hours (never counting future forecast hours as missing)."""
        n_rows = int(dataset.get("rows", 0))
        cols = dataset.get("columns") or {}
        ts_utc: List[datetime] = dataset.get("timestamps_utc") or []
        ts_ist: List[str] = dataset.get("timestamps_ist") or []

        cutoff = reference_utc or datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        elapsed_mask = np.array([ts <= cutoff for ts in ts_utc], dtype=bool) if n_rows > 0 else np.zeros(0, dtype=bool)
        observed_window_hours = int(elapsed_mask.sum())
        future_forecast_hours = int(n_rows - observed_window_hours)

        eval_mask = elapsed_mask if observed_window_hours > 0 else np.ones(n_rows, dtype=bool)
        eval_denom = int(eval_mask.sum())

        pollutant_stats: Dict[str, Dict[str, Any]] = {}
        warnings: List[str] = []
        latest_obs_idx: Optional[int] = None

        for param in ["pm25", "pm10", "no2", "o3"]:
            if param in cols:
                arr = np.asarray(cols[param], dtype=np.float64)
                valid_eval = np.isfinite(arr) & eval_mask
                valid_cnt = int(valid_eval.sum())
                missing_cnt = eval_denom - valid_cnt
                pct = round((valid_cnt / eval_denom) * 100.0, 1) if eval_denom > 0 else 0.0
                pollutant_stats[param] = {
                    "valid_count": valid_cnt,
                    "missing_count": missing_cnt,
                    "evaluated_hours": eval_denom,
                    "availability_pct": pct,
                }
                if valid_cnt > 0:
                    last_idx = int(np.where(valid_eval)[0][-1])
                    if latest_obs_idx is None or last_idx > latest_obs_idx:
                        latest_obs_idx = last_idx

                if observed_window_hours > 0:
                    if valid_cnt == 0:
                        warnings.append(
                            f"No valid observations for {param.upper()} across {observed_window_hours} elapsed hours (kept as NaN, not zero)."
                        )
                    elif pct < 70.0:
                        warnings.append(
                            f"{param.upper()} has {missing_cnt}/{observed_window_hours} missing elapsed observations ({pct:.1f}% coverage)."
                        )

        return {
            "rows": n_rows,
            "elapsed_hours": observed_window_hours,
            "future_forecast_hours": future_forecast_hours,
            "latest_observation_utc": ts_utc[latest_obs_idx].isoformat() if latest_obs_idx is not None else None,
            "latest_observation_ist": ts_ist[latest_obs_idx] if latest_obs_idx is not None else None,
            "start_utc": ts_utc[0].isoformat() if n_rows > 0 else None,
            "end_utc": ts_utc[-1].isoformat() if n_rows > 0 else None,
            "start_ist": ts_ist[0] if n_rows > 0 else None,
            "end_ist": ts_ist[-1] if n_rows > 0 else None,
            "pollutant_availability": pollutant_stats,
            "warnings": warnings,
        }
