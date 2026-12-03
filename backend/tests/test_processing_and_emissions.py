"""Phase 3 tests: data processing pipeline, unit conversion, missingness handling, and emissions."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from backend.data.processing.pipeline import AtmosphericDataProcessor, convert_pollutant_to_standard_unit
from backend.data.storage.parquet_store import ParquetStore
from backend.emissions.external import ExternalEmissionsModel
from backend.emissions.total import EmissionsAggregator
from backend.emissions.urban import UrbanEmissionsModel


def test_unit_conversion_and_no_zero_fill(tmp_path: Path):
    """Pollutant units convert accurately and missing/invalid readings stay NaN (never zero)."""
    no2_ug, note = convert_pollutant_to_standard_unit("no2", 50.0, "ppb")
    assert math.isclose(no2_ug, 94.0, rel_tol=1e-4)
    assert "ppb" in note

    pm_ug, _ = convert_pollutant_to_standard_unit("pm25", 0.12, "mg/m³")
    assert math.isclose(pm_ug, 120.0, rel_tol=1e-4)

    co_mg, _ = convert_pollutant_to_standard_unit("co", 1500.0, "µg/m³")
    assert math.isclose(co_mg, 1.5, rel_tol=1e-4)

    store = ParquetStore(raw_dir=tmp_path / "raw", processed_dir=tmp_path / "proc")
    processor = AtmosphericDataProcessor(store)
    weather = {
        "elevation": 215.0,
        "hourly": {
            "time": ["2026-12-03T00:00Z", "2026-12-03T01:00Z", "2026-12-03T02:00Z"],
            "temperature_2m": [14.0, 14.5, 15.0],
            "relative_humidity_2m": [80.0, 78.0, 75.0],
            "precipitation": [0.0, 0.0, 0.0],
            "shortwave_radiation": [0.0, 20.0, 110.0],
            "boundary_layer_height": [60.0, 80.0, 160.0],
            "wind_speed_10m": [2.0, 2.5, 3.0],
            "wind_direction_10m": [315.0, 315.0, 315.0],
        },
    }
    openaq = {
        "observations": [
            {"timestamp_utc": "2026-12-03T00:15:00Z", "station_id": 1, "parameter": "pm25", "value": 180.0, "units": "µg/m³"},
            {"timestamp_utc": "2026-12-03T00:45:00Z", "station_id": 1, "parameter": "pm25", "value": 200.0, "units": "µg/m³"},
            {"timestamp_utc": "2026-12-03T01:00:00Z", "station_id": 1, "parameter": "pm25", "value": -25.0, "units": "µg/m³"},
            {"timestamp_utc": "2026-12-03T00:00:00Z", "station_id": 1, "parameter": "no2", "value": 40.0, "units": "ppb"},
        ]
    }
    dataset, quality = processor.build_unified_dataset(weather, openaq, {"detections": []}, save_filename="test_unified.parquet")

    assert dataset["rows"] == 3
    assert dataset["timestamps_utc"][0].tzinfo == timezone.utc
    assert "+05:30" in dataset["timestamps_ist"][0]
    cols = dataset["columns"]
    assert math.isclose(cols["pm25"][0], 190.0, rel_tol=1e-4)
    assert np.isnan(cols["pm25"][1])
    assert np.isnan(cols["pm25"][2])
    assert bool(cols["pm25_is_missing"][1]) is True
    assert math.isclose(cols["no2"][0], 40.0 * 1.88, rel_tol=1e-4)
    assert quality["pollutant_availability"]["pm25"]["valid_count"] == 1
    assert quality["pollutant_availability"]["pm25"]["missing_count"] == 2

    # Reload from Parquet and verify NaNs preserved
    reloaded = store.load_columns("test_unified.parquet", processed=True)
    assert reloaded is not None
    assert np.isnan(reloaded["pm25"][1])


def test_quality_summary_ignores_future_forecast_hours(tmp_path: Path):
    """Future forecast timestamps must NOT be counted as missing sensor observations."""
    store = ParquetStore(raw_dir=tmp_path / "raw", processed_dir=tmp_path / "proc")
    processor = AtmosphericDataProcessor(store)
    now_h = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    # 4 elapsed hours (all observed) + 72 future forecast hours (unobserved)
    times = [(now_h - timedelta(hours=3 - i)).strftime("%Y-%m-%dT%H:%MZ") for i in range(76)]
    weather = {
        "hourly": {
            "time": times,
            "temperature_2m": [20.0] * 76,
            "relative_humidity_2m": [60.0] * 76,
            "precipitation": [0.0] * 76,
            "shortwave_radiation": [200.0] * 76,
            "boundary_layer_height": [400.0] * 76,
            "wind_speed_10m": [2.0] * 76,
            "wind_direction_10m": [310.0] * 76,
        }
    }
    openaq = {
        "observations": [
            {
                "timestamp_utc": (now_h - timedelta(hours=h)).isoformat(),
                "station_id": 1,
                "parameter": param,
                "value": val,
                "units": "µg/m³",
            }
            for h in range(4)
            for param, val in [("pm25", 120.0), ("pm10", 240.0), ("no2", 50.0), ("o3", 25.0)]
        ]
    }
    _, quality = processor.build_unified_dataset(weather, openaq, {"detections": []}, save_filename="future_test.parquet")
    assert quality["elapsed_hours"] == 4
    assert quality["future_forecast_hours"] == 72
    assert quality["pollutant_availability"]["pm25"]["valid_count"] == 4
    assert quality["pollutant_availability"]["pm25"]["missing_count"] == 0
    assert quality["pollutant_availability"]["pm25"]["availability_pct"] == 100.0
    assert quality["warnings"] == []


def test_urban_and_external_emissions_integration():
    """E_total = E_urban + E_external responds to upwind fire alignment and traffic scaling."""
    t0 = datetime(2026, 11, 4, 0, 0, tzinfo=timezone.utc)
    timestamps = [t0 + timedelta(hours=h) for h in range(24)]
    detections = [
        {
            "latitude": 30.85,
            "longitude": 75.35,
            "frp_mw": 120.0,
            "acq_timestamp_utc": "2026-11-04T02:00:00+00:00",
        }
    ]
    ws = np.full(24, 5.0)
    wd = np.full(24, 315.0)

    forcing, summary = ExternalEmissionsModel.compute_upwind_fire_forcing(
        timestamps_utc=timestamps,
        detections=detections,
        target_lat=28.6139,
        target_lon=77.2090,
        wind_speed_ms=ws,
        wind_direction_deg=wd,
    )
    assert summary["upwind_aligned_count"] == 1
    assert float(forcing.max()) > 0.0
    assert float(forcing[0]) == 0.0  # Transport lag before arrival

    aggregator = EmissionsAggregator(UrbanEmissionsModel(), ExternalEmissionsModel())
    base_e, meta = aggregator.build_hourly_forcing(timestamps, upwind_frp_forcing=forcing)
    curtailed_e, _ = aggregator.build_hourly_forcing(timestamps, upwind_frp_forcing=forcing, delta_traffic_pct=-50.0)

    assert np.allclose(base_e["total_pm25_flux"], base_e["urban_pm25_flux"] + base_e["external_pm25_flux"])
    assert np.mean(curtailed_e["urban_pm25_flux"]) < np.mean(base_e["urban_pm25_flux"])
    assert meta["equation"] == "E(t) = E_urban(t) + E_external(t)"
