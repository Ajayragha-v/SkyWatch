"""Phase 4 tests: vertical inversion diagnostics, aerosol-weather feedback, chemistry, and 2D transport."""

from __future__ import annotations

import numpy as np

from backend.physics.aerosol_feedback import AerosolWeatherFeedback
from backend.physics.chemistry import AtmosphericChemistryModule
from backend.physics.coupled_model import CoupledAtmosphericPhysicsModel
from backend.physics.inversion import InversionDiagnosticsCalculator
from backend.physics.transport import PollutionTransportModule


def test_vertical_inversion_and_unavailable_guardrail():
    """Verify S_inv = T(z2) - T(z1) computation and strict guardrail against soil-temp proxy."""
    calc = InversionDiagnosticsCalculator()

    # Profile with real inversion: 2m=13.3C -> 975hPa(391m ASL, 176m AGL)=15.7C -> 950hPa(612m ASL, 397m AGL)=16.9C
    record_with_profile = {
        "temperature_2m": 13.3,
        "temperature_1000hPa": 14.5,
        "geopotential_height_1000hPa": 175.0,  # Below 215m surface -> ignored
        "temperature_975hPa": 15.7,
        "geopotential_height_975hPa": 391.0,
        "temperature_950hPa": 16.9,
        "geopotential_height_950hPa": 612.0,
        "temperature_925hPa": 15.1,
        "geopotential_height_925hPa": 839.0,
    }
    res = calc.compute(record_with_profile, pbl_height_m=110.0, wind_speed_ms=1.1, surface_elevation_m=215.0)
    assert res["available"] is True
    assert res["diagnostic_mode"] == "vertical_profile"
    assert res["is_inversion_active"] is True
    assert res["inversion_strength_c"] == 3.6  # 16.9 - 13.3
    assert res["inversion_layer_depth_m"] > 350.0
    assert res["trapping_indicator"] == "CRITICAL_TRAPPING"

    # Record without pressure levels (even with soil_temperature present) must mark inversion unavailable
    record_no_profile = {
        "temperature_2m": 16.0,
        "soil_temperature_0_to_7cm": 13.5,
    }
    res_missing = calc.compute(record_no_profile, pbl_height_m=250.0, wind_speed_ms=2.0)
    assert res_missing["available"] is False
    assert res_missing["diagnostic_mode"] == "unavailable"
    assert res_missing["inversion_strength_c"] is None
    assert res_missing["inversion_layer_depth_m"] is None


def test_two_way_aerosol_weather_feedback_loop():
    """High PM loading suppresses PBL and cools daytime surface, increasing subsequent PM accumulation."""
    fb = AerosolWeatherFeedback()
    clean_fb = fb.compute_feedback(
        pm25_ugm3=25.0,
        pm10_ugm3=45.0,
        sw_radiation_wm2=550.0,
        pbl_height_raw_m=900.0,
        temperature_2m_c=24.0,
    )
    hazy_fb = fb.compute_feedback(
        pm25_ugm3=280.0,
        pm10_ugm3=460.0,
        sw_radiation_wm2=550.0,
        pbl_height_raw_m=900.0,
        temperature_2m_c=24.0,
    )
    assert hazy_fb["q_rad_surface_wm2"] < clean_fb["q_rad_surface_wm2"]
    assert hazy_fb["delta_t_surface_c"] < clean_fb["delta_t_surface_c"] < 0.0
    assert hazy_fb["pbl_effective_m"] < clean_fb["pbl_effective_m"]

    # Run 12h trajectory with and without aerosol feedback
    model = CoupledAtmosphericPhysicsModel()
    met_rows = [
        {
            "temperature_2m_c": 20.0,
            "relative_humidity_pct": 75.0,
            "wind_speed_10m_ms": 1.4,
            "pbl_height_m": 450.0,
            "sw_radiation_wm2": 450.0 if 3 <= h <= 9 else 0.0,
            "precipitation_mm": 0.0,
            "surface_elevation_m": 215.0,
        }
        for h in range(12)
    ]
    emissions = np.tile([12000.0, 22000.0, 3500.0, 0.0], (12, 1))
    x0 = np.array([220.0, 380.0, 65.0, 25.0])

    coupled = model.integrate_trajectory(x0, met_rows, emissions, enable_aerosol_feedback=True)
    uncoupled = model.integrate_trajectory(x0, met_rows, emissions, enable_aerosol_feedback=False)

    # Aerosol-feedback run suppresses PBL -> traps higher PM2.5 than uncoupled run
    assert coupled["states"][-1, 0] > uncoupled["states"][-1, 0]
    assert coupled["hourly_diagnostics"][5]["aerosol_feedback"]["pbl_effective_m"] < 450.0


def test_chemistry_photolysis_washout_and_pm10_independence():
    """Verify NO2-O3 photochemistry, rain scavenging, and independent coarse PM10 settling."""
    chem = AtmosphericChemistryModule()
    day = chem.compute_reaction_and_removal(
        pm25=120.0, pm10=260.0, no2=70.0, o3=30.0,
        pbl_effective_m=800.0, temperature_c=28.0, relative_humidity_pct=50.0,
        sw_radiation_wm2=650.0, precipitation_mm=0.0,
    )
    night = chem.compute_reaction_and_removal(
        pm25=120.0, pm10=260.0, no2=70.0, o3=30.0,
        pbl_effective_m=150.0, temperature_c=14.0, relative_humidity_pct=85.0,
        sw_radiation_wm2=0.0, precipitation_mm=0.0,
    )
    rainy = chem.compute_reaction_and_removal(
        pm25=120.0, pm10=260.0, no2=70.0, o3=30.0,
        pbl_effective_m=800.0, temperature_c=24.0, relative_humidity_pct=90.0,
        sw_radiation_wm2=150.0, precipitation_mm=6.0,
    )

    assert day["do3_chem_loss"] > night["do3_chem_loss"]
    assert rainy["dpm25_chem_loss"] < day["dpm25_chem_loss"]
    assert rainy["dpm10_chem_loss"] < rainy["dpm25_chem_loss"]  # Coarse mode washes/settles faster


def test_2d_transport_stability_and_advection():
    """Upwind + diffusion 2D solver auto-substeps for CFL stability and advects plume eastward."""
    transport = PollutionTransportModule()
    ny, nx = 7, 7
    conc = np.full((ny, nx, 4), 40.0)
    conc[:, :, 1] = 75.0
    conc[3, 1, 0] = 300.0  # Plume hotspot on west side
    conc[3, 1, 1] = 450.0

    # Strong eastward wind (10 m/s) over 5 km grid -> requires CFL > 1 substepping
    u_grid = np.full((ny, nx), 10.0)
    v_grid = np.zeros((ny, nx))
    src = np.zeros_like(conc)
    bg = np.array([40.0, 75.0, 15.0, 35.0])

    next_c, stats = transport.step_2d_transport_grid(
        conc_grid=conc,
        u_grid_ms=u_grid,
        v_grid_ms=v_grid,
        dx_m=5000.0,
        dy_m=5000.0,
        k_diff_m2s=2000.0,
        source_tendency_grid=src,
        boundary_bg=bg,
        dt_seconds=3600.0,
    )
    assert stats["substeps"] > 1
    assert stats["substep_cfl"] <= 0.45
    assert np.all(next_c >= 0.5)
    # Eastward downwind cells must show higher PM2.5 than upwind western cell (3, 0)
    assert next_c[3, 3, 0] > next_c[3, 0, 0]
