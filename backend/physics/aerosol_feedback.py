"""Module C: Parameterized Aerosol-Weather Two-Way Feedback Module."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict


@dataclass
class AerosolFeedbackParams:
    """Parameters for reduced-order Aerosol-Radiation-PBL dome feedback.

    Physical Assumptions & Limitations:
    1. Scattering + absorbing aerosol extinction is parameterized using a linear optical
       depth proxy from PM2.5 (high mass-extinction efficiency) and coarse PM10 - PM2.5.
    2. Surface shortwave cooling and boundary-layer aloft heating follow a simplified
       exponential Beer-Lambert attenuation rather than a full multi-band Mie/RRTMG solver.
    3. PBL suppression scales exponentially with effective particulate loading and
       nighttime/inversion stratification, forming a genuine two-way loop:
       Concentration -> Radiative attenuation/heating -> Temp & PBL adjustment -> Next transport step.
    """

    k_ext_pm25: float = 0.0022      # m³ / µg effective column extinction coefficient
    k_ext_coarse: float = 0.0005    # m³ / µg coarse fraction (PM10 - PM2.5) extinction
    absorbing_fraction: float = 0.18
    beta_pbl_dome: float = 0.0018   # PBL suppression sensitivity per µg/m³ effective PM
    surface_cooling_coeff: float = 0.0045  # °C per (W/m² attenuated)
    min_pbl_m: float = 45.0
    max_pbl_m: float = 2500.0


class AerosolWeatherFeedback:
    """Computes radiative heating/cooling tendencies and PBL height adjustments from aerosol loading."""

    def __init__(self, params: AerosolFeedbackParams | None = None) -> None:
        self.params = params or AerosolFeedbackParams()

    def compute_feedback(
        self,
        pm25_ugm3: float,
        pm10_ugm3: float,
        sw_radiation_wm2: float,
        pbl_height_raw_m: float,
        temperature_2m_c: float,
        inversion_strength_c: float | None = None,
    ) -> Dict[str, float]:
        """Compute aerosol radiative forcing Q_rad and adjusted meteorological state."""
        pm25 = max(0.0, float(pm25_ugm3))
        pm10 = max(pm25, float(pm10_ugm3))
        coarse = max(0.0, pm10 - pm25)
        sw_rad = max(0.0, float(sw_radiation_wm2))
        h_raw = max(self.params.min_pbl_m, float(pbl_height_raw_m))

        # Dimensionless effective aerosol optical attenuation proxy
        tau_aerosol = min(2.5, self.params.k_ext_pm25 * pm25 + self.params.k_ext_coarse * coarse)
        transmittance = math.exp(-tau_aerosol)
        attenuated_sw_wm2 = sw_rad * (1.0 - transmittance)

        # Q_rad: negative surface radiative forcing (cooling), positive aloft absorption
        q_rad_surface_wm2 = -attenuated_sw_wm2
        q_rad_aloft_wm2 = attenuated_sw_wm2 * self.params.absorbing_fraction

        # Temperature tendency & instantaneous surface adjustment (°C)
        delta_t_surface_c = -self.params.surface_cooling_coeff * attenuated_sw_wm2
        delta_t_surface_c = max(-3.5, min(0.0, delta_t_surface_c))
        temp_effective_c = float(temperature_2m_c) + delta_t_surface_c

        # Stability factor amplifies PBL dome compression under existing inversions or shallow BL
        if inversion_strength_c is not None and math.isfinite(inversion_strength_c):
            inv_factor = 1.0 / (1.0 + math.exp(-1.2 * max(-2.0, min(6.0, inversion_strength_c))))
        else:
            inv_factor = 0.7 if h_raw < 300.0 else 0.3

        pm_effective = pm25 + 0.25 * coarse
        pbl_suppression_ratio = math.exp(
            -self.params.beta_pbl_dome * pm_effective * (0.5 + 0.5 * inv_factor)
        )
        # Daytime surface cooling further weakens convective thermals
        thermal_damping = max(0.65, 1.0 + 0.08 * delta_t_surface_c)
        pbl_effective_m = h_raw * pbl_suppression_ratio * thermal_damping
        pbl_effective_m = max(self.params.min_pbl_m, min(self.params.max_pbl_m, pbl_effective_m))

        return {
            "tau_aerosol_proxy": round(tau_aerosol, 4),
            "sw_transmittance": round(transmittance, 4),
            "q_rad_surface_wm2": round(q_rad_surface_wm2, 2),
            "q_rad_aloft_wm2": round(q_rad_aloft_wm2, 2),
            "delta_t_surface_c": round(delta_t_surface_c, 3),
            "temperature_effective_c": round(temp_effective_c, 3),
            "pbl_suppression_factor": round(pbl_effective_m / h_raw, 4),
            "pbl_effective_m": round(pbl_effective_m, 2),
        }
