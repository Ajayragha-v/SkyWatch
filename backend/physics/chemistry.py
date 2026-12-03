"""Module D: Reduced-order Atmospheric Chemistry, Deposition, and Wet Scavenging."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict


@dataclass
class ChemistryParams:
    """Simplified 4-species atmospheric chemistry and removal rate constants.

    Species state vector: [PM2.5, PM10, NO2, O3] in µg/m³.
    Limitations: Does not represent full VOC-HOx-ROx photochemical oxidation chains or
    thermodynamic gas-particle partitioning (e.g., ISORROPIA). Captures primary NO2-O3
    photostationary interplay, temperature-sensitive titration, hygroscopic/secondary
    PM2.5 enhancement at high humidity, dry deposition, and wet washout.
    """

    k_photo_base: float = 0.14      # [1/hr] effective photolysis rate at SW=500 W/m², T=20°C
    k_titration_base: float = 0.0045  # [m³ / (µg * hr)] Leighton titration rate at T=20°C
    voc_o3_yield: float = 1.45        # Effective O3 formation yield per photolyzed NO2 (includes VOC cycling)
    v_dep_pm25_m_hr: float = 3.2      # Fine particle dry deposition velocity [m/hr]
    v_dep_pm10_m_hr: float = 9.5      # Coarse particle settling + dry deposition [m/hr]
    v_dep_no2_m_hr: float = 2.4       # NO2 dry uptake [m/hr]
    v_dep_o3_m_hr: float = 4.2        # O3 surface dry deposition [m/hr]
    k_washout_pm25: float = 0.38      # [1/mm] wet scavenging
    k_washout_pm10: float = 0.55      # [1/mm] stronger coarse scavenging
    k_washout_no2: float = 0.14       # [1/mm] soluble gas washout
    k_secondary_pm25: float = 0.014   # [1/hr] RH-mediated secondary/hygroscopic rate
    no2_nonphoto_loss: float = 0.035  # [1/hr] nighttime heterogeneous N2O5/HNO3 sink


class AtmosphericChemistryModule:
    """Computes chemical tendencies R - L [µg / m³ / hr] for [PM2.5, PM10, NO2, O3]."""

    def __init__(self, params: ChemistryParams | None = None) -> None:
        self.params = params or ChemistryParams()

    def compute_reaction_and_removal(
        self,
        pm25: float,
        pm10: float,
        no2: float,
        o3: float,
        pbl_effective_m: float,
        temperature_c: float,
        relative_humidity_pct: float,
        sw_radiation_wm2: float,
        precipitation_mm: float,
    ) -> Dict[str, float]:
        """Return net (R - L) tendency [µg/m³/hr] for each species plus diagnostic rates."""
        c_pm25 = max(0.5, float(pm25))
        c_pm10 = max(c_pm25, float(pm10))
        c_no2 = max(0.1, float(no2))
        c_o3 = max(0.1, float(o3))
        h_eff = max(45.0, float(pbl_effective_m))
        temp = float(temperature_c)
        rh = max(0.0, min(100.0, float(relative_humidity_pct)))
        sw = max(0.0, float(sw_radiation_wm2))
        rain = max(0.0, float(precipitation_mm))

        # Temperature-dependent photochemical & titration kinetics
        arrhenius_photo = math.exp(0.020 * (temp - 20.0))
        arrhenius_titr = math.exp(0.015 * (temp - 20.0))
        j_no2 = self.params.k_photo_base * (sw / 500.0) * arrhenius_photo
        k_titr = self.params.k_titration_base * arrhenius_titr

        # Secondary / hygroscopic aerosol conversion under humid stagnant air (RH > 70%)
        rh_excess = max(0.0, (rh - 70.0) / 30.0)
        secondary_pm25 = self.params.k_secondary_pm25 * (1.0 + 0.45 * rh_excess) * c_pm25 * max(
            0.0, 1.0 - c_pm25 / 600.0
        )
        # Secondary nitrate/sulfate contributes mass to both PM2.5 and PM10 (PM10 >= PM2.5)
        secondary_pm10 = secondary_pm25

        # Removal L = dry deposition + wet precipitation scavenging
        l_pm25 = (self.params.v_dep_pm25_m_hr / h_eff + self.params.k_washout_pm25 * rain) * c_pm25
        l_pm10 = (self.params.v_dep_pm10_m_hr / h_eff + self.params.k_washout_pm10 * rain) * c_pm10
        l_no2 = (
            self.params.v_dep_no2_m_hr / h_eff
            + self.params.k_washout_no2 * rain
            + self.params.no2_nonphoto_loss
        ) * c_no2
        l_o3 = (self.params.v_dep_o3_m_hr / h_eff) * c_o3

        # Simplified NO2 <-> O3 photostationary tendency (Leighton cycling)
        # Photolysis converts NO2 -> O3; titration consumes O3 and regenerates NO2 (46/48 mass ratio ~ 0.958)
        o3_prod = self.params.voc_o3_yield * j_no2 * c_no2
        o3_titr = k_titr * c_no2 * c_o3
        no2_regen = (46.0 / 48.0) * o3_titr

        r_minus_l_pm25 = secondary_pm25 - l_pm25
        r_minus_l_pm10 = secondary_pm10 - l_pm10
        r_minus_l_no2 = -j_no2 * c_no2 + no2_regen - l_no2
        r_minus_l_o3 = o3_prod - o3_titr - l_o3

        return {
            "dpm25_chem_loss": r_minus_l_pm25,
            "dpm10_chem_loss": r_minus_l_pm10,
            "dno2_chem_loss": r_minus_l_no2,
            "do3_chem_loss": r_minus_l_o3,
            "j_photolysis_hr": j_no2,
            "wet_scavenging_active": 1.0 if rain > 0.0 else 0.0,
        }
