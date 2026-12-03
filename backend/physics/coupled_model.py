"""Coupled Atmospheric Physics Engine integrating Modules A, B, C, and D with two-way feedback."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from backend.physics.aerosol_feedback import AerosolWeatherFeedback
from backend.physics.chemistry import AtmosphericChemistryModule
from backend.physics.inversion import InversionDiagnosticsCalculator
from backend.physics.transport import PollutionTransportModule


SPECIES_ORDER = ["pm25", "pm10", "no2", "o3"]


class CoupledAtmosphericPhysicsModel:
    """Executes the two-way coupled atmospheric physics loop over hourly trajectories.

    Feedback loop at every step t -> t + dt:
      1. Evaluate vertical inversion diagnostics S_inv = T(z2) - T(z1) (when available).
      2. Compute Aerosol-Weather Feedback Q_rad from current [PM2.5, PM10], adjusting
         effective surface temperature T_eff and boundary-layer height PBL_eff.
      3. Re-evaluate inversion trapping & eddy diffusivity K_eff with adjusted T_eff / PBL_eff.
      4. Compute reduced-order chemistry + removal (R - L) and transport tendency dC/dt.
      5. Integrate forward via RK2 (Heun) / RK4 using physical stability clamping.
    """

    def __init__(
        self,
        transport: Optional[PollutionTransportModule] = None,
        inversion: Optional[InversionDiagnosticsCalculator] = None,
        aerosol_feedback: Optional[AerosolWeatherFeedback] = None,
        chemistry: Optional[AtmosphericChemistryModule] = None,
    ) -> None:
        self.transport = transport or PollutionTransportModule()
        self.inversion = inversion or InversionDiagnosticsCalculator()
        self.aerosol_feedback = aerosol_feedback or AerosolWeatherFeedback()
        self.chemistry = chemistry or AtmosphericChemistryModule()

    def evaluate_step_diagnostics(
        self,
        state: np.ndarray,
        met_row: Dict[str, Any],
        emission_flux: np.ndarray,
        enable_aerosol_feedback: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate all four coupled modules at a given state [PM2.5, PM10, NO2, O3]."""
        pm25, pm10, no2, o3 = [float(x) for x in state]
        required_fields = (
            "pbl_height_m",
            "temperature_2m_c",
            "relative_humidity_pct",
            "wind_speed_10m_ms",
            "sw_radiation_wm2",
            "precipitation_mm",
        )
        missing = [key for key in required_fields if met_row.get(key) is None]
        if missing:
            raise ValueError(f"Missing required meteorological inputs: {', '.join(missing)}")
        pbl_raw = float(met_row["pbl_height_m"])
        temp_raw = float(met_row["temperature_2m_c"])
        rh = float(met_row["relative_humidity_pct"])
        ws = float(met_row["wind_speed_10m_ms"])
        sw_rad = float(met_row["sw_radiation_wm2"])
        rain = float(met_row["precipitation_mm"])
        surf_elev_value = met_row.get("surface_elevation_m")
        surf_elev = float(surf_elev_value) if surf_elev_value is not None else None

        # Initial unperturbed inversion check for feedback stratification sensitivity
        inv_raw = self.inversion.compute(
            hourly_record=met_row,
            pbl_height_m=pbl_raw,
            wind_speed_ms=ws,
            surface_elevation_m=surf_elev,
            aerosol_temp_delta_c=0.0,
        )

        if enable_aerosol_feedback:
            fb = self.aerosol_feedback.compute_feedback(
                pm25_ugm3=pm25,
                pm10_ugm3=pm10,
                sw_radiation_wm2=sw_rad,
                pbl_height_raw_m=pbl_raw,
                temperature_2m_c=temp_raw,
                inversion_strength_c=inv_raw["inversion_strength_c"],
            )
        else:
            fb = {
                "tau_aerosol_proxy": 0.0,
                "sw_transmittance": 1.0,
                "q_rad_surface_wm2": 0.0,
                "q_rad_aloft_wm2": 0.0,
                "delta_t_surface_c": 0.0,
                "temperature_effective_c": temp_raw,
                "pbl_suppression_factor": 1.0,
                "pbl_effective_m": pbl_raw,
            }

        # Re-evaluate inversion and boundary-layer trapping with aerosol-adjusted PBL & surface T
        inv_coupled = self.inversion.compute(
            hourly_record=met_row,
            pbl_height_m=fb["pbl_effective_m"],
            wind_speed_ms=ws,
            surface_elevation_m=surf_elev,
            aerosol_temp_delta_c=fb["delta_t_surface_c"],
        )

        chem = self.chemistry.compute_reaction_and_removal(
            pm25=pm25,
            pm10=pm10,
            no2=no2,
            o3=o3,
            pbl_effective_m=fb["pbl_effective_m"],
            temperature_c=fb["temperature_effective_c"],
            relative_humidity_pct=rh,
            sw_radiation_wm2=sw_rad,
            precipitation_mm=rain,
        )

        chem_vec = np.array(
            [
                chem["dpm25_chem_loss"],
                chem["dpm10_chem_loss"],
                chem["dno2_chem_loss"],
                chem["do3_chem_loss"],
            ],
            dtype=float,
        )
        tendency = self.transport.compute_column_tendency(
            state=state,
            wind_speed_ms=ws,
            pbl_effective_m=fb["pbl_effective_m"],
            emission_flux_ug_m2_hr=emission_flux,
            chem_loss_tendency=chem_vec,
        )

        k_eff = self.transport.effective_eddy_diffusivity(
            pbl_effective_m=fb["pbl_effective_m"],
            wind_speed_ms=ws,
            inversion_active=bool(inv_coupled.get("is_inversion_active")),
        )

        return {
            "tendency": tendency,
            "aerosol_feedback": fb,
            "inversion": inv_coupled,
            "chemistry": chem,
            "eddy_diffusivity_m2s": k_eff,
        }

    def integrate_trajectory(
        self,
        initial_state: np.ndarray,
        met_rows: List[Dict[str, Any]],
        emission_flux_matrix: np.ndarray,
        enable_aerosol_feedback: bool = True,
        dt_hours: float = 1.0,
    ) -> Dict[str, Any]:
        """Integrate coupled physics ODE forward over `len(met_rows)` hours using Heun (RK2)."""
        n_steps = len(met_rows)
        if n_steps == 0:
            return {"states": np.empty((0, 4)), "hourly_diagnostics": []}

        states = np.zeros((n_steps, 4), dtype=float)
        diagnostics: List[Dict[str, Any]] = []
        curr = np.maximum(np.asarray(initial_state, dtype=float), 0.5)
        curr[1] = max(curr[1], curr[0])

        for t in range(n_steps):
            states[t] = curr
            diag_t = self.evaluate_step_diagnostics(
                curr, met_rows[t], emission_flux_matrix[t], enable_aerosol_feedback=enable_aerosol_feedback
            )
            diagnostics.append(
                {
                    "aerosol_feedback": diag_t["aerosol_feedback"],
                    "inversion": diag_t["inversion"],
                    "eddy_diffusivity_m2s": diag_t["eddy_diffusivity_m2s"],
                    "j_photolysis_hr": diag_t["chemistry"]["j_photolysis_hr"],
                }
            )

            if t < n_steps - 1:
                k1 = diag_t["tendency"]
                pred = np.maximum(curr + dt_hours * k1, 0.5)
                pred[1] = max(pred[1], pred[0])
                diag_next = self.evaluate_step_diagnostics(
                    pred,
                    met_rows[t + 1],
                    emission_flux_matrix[t + 1],
                    enable_aerosol_feedback=enable_aerosol_feedback,
                )
                k2 = diag_next["tendency"]
                curr = np.maximum(curr + 0.5 * dt_hours * (k1 + k2), 0.5)
                curr[1] = max(curr[1], curr[0])

        return {
            "states": states,
            "hourly_diagnostics": diagnostics,
        }
