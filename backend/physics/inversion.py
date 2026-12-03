"""Module B: Vertical Temperature Inversion & Boundary Layer Stability Diagnostics."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple


# Standard Open-Meteo pressure levels from surface upward
PRESSURE_LEVELS_HPA = [1000, 975, 950, 925, 900, 850]


def calculate_wind_components(wind_speed_ms: float, wind_direction_deg: float) -> Tuple[float, float]:
    """Convert meteorological wind speed/direction (FROM deg) into Cartesian (u_east, v_north) m/s."""
    rad = math.radians(wind_direction_deg)
    u = -wind_speed_ms * math.sin(rad)
    v = -wind_speed_ms * math.cos(rad)
    return round(u, 4), round(v, 4)


def calculate_ventilation_index(wind_speed_ms: float, pbl_height_m: float) -> float:
    """Compute Ventilation Index Vc = U * h_PBL [m²/s] (critical stagnation < 2000 m²/s)."""
    return round(max(0.05, float(wind_speed_ms)) * max(10.0, float(pbl_height_m)), 2)


def calculate_bulk_richardson_number(
    temp_lower_c: float,
    temp_upper_c: float,
    z_lower_m: float,
    z_upper_m: float,
    wind_speed_ms: float,
) -> Optional[float]:
    """Compute Bulk Richardson Number Ri_b across an observed vertical layer (z_upper > z_lower)."""
    dz = z_upper_m - z_lower_m
    if dz <= 5.0:
        return None
    g = 9.80665
    t0_k = float(temp_lower_c) + 273.15
    # Potential temperature difference: dTheta ~ dT + gamma_d * dz (gamma_d = 0.0098 K/m)
    delta_theta = (float(temp_upper_c) - float(temp_lower_c)) + 0.0098 * dz
    du = max(0.5, float(wind_speed_ms))
    rib = (g / t0_k) * (delta_theta * dz) / (du**2)
    return round(float(rib), 4)


class InversionDiagnosticsCalculator:
    """Computes temperature inversion strength S_inv = T(z2) - T(z1), layer depth, and trapping risk.

    IMPORTANT SCIENTIFIC GUARDRAIL:
    Surface-soil temperature minus 2m air temperature (T_soil - T_2m) is NEVER presented
    as a true atmospheric temperature inversion. True inversion diagnostics require vertical
    atmospheric profile levels (e.g., 1000..850 hPa temperatures & geopotential heights).
    When vertical levels are absent, diagnostics explicitly report `available=False`
    (`diagnostic_mode="unavailable"` or documented `"proxy_estimated"`).
    """

    @staticmethod
    def extract_vertical_profile(
        hourly_record: Dict[str, Any],
        surface_elevation_m: Optional[float] = None,
    ) -> List[Tuple[float, float, str]]:
        """Extract sorted `(altitude_agl_m, temperature_c, level_label)` points above surface."""
        if surface_elevation_m is None or not math.isfinite(float(surface_elevation_m)):
            return []
        profile: List[Tuple[float, float, str]] = []
        t2m = hourly_record.get("temperature_2m")
        if t2m is None:
            t2m = hourly_record.get("temperature_2m_c")
        if t2m is not None and math.isfinite(float(t2m)):
            profile.append((2.0, float(t2m), "2m_surface"))

        for p_hpa in PRESSURE_LEVELS_HPA:
            t_key = f"temperature_{p_hpa}hPa"
            z_key = f"geopotential_height_{p_hpa}hPa"
            t_val = hourly_record.get(t_key)
            z_val = hourly_record.get(z_key)
            if t_val is None or z_val is None:
                continue
            t_f = float(t_val)
            z_f = float(z_val)
            if not (math.isfinite(t_f) and math.isfinite(z_f)):
                continue
            z_agl = z_f - float(surface_elevation_m)
            # Only include pressure levels physically above the 2m surface thermometer
            if z_agl > 15.0:
                profile.append((z_agl, t_f, f"{p_hpa}hPa"))

        profile.sort(key=lambda item: item[0])
        # Deduplicate nearly identical altitudes
        dedup: List[Tuple[float, float, str]] = []
        for pt in profile:
            if not dedup or abs(pt[0] - dedup[-1][0]) > 10.0:
                dedup.append(pt)
        return dedup

    def compute(
        self,
        hourly_record: Dict[str, Any],
        pbl_height_m: float,
        wind_speed_ms: float,
        surface_elevation_m: Optional[float] = None,
        aerosol_temp_delta_c: float = 0.0,
    ) -> Dict[str, Any]:
        """Compute inversion strength, layer depth, PBL height, and atmospheric trapping indicator."""
        profile = self.extract_vertical_profile(hourly_record, surface_elevation_m=surface_elevation_m)
        vc = calculate_ventilation_index(wind_speed_ms, pbl_height_m)

        if len(profile) >= 2:
            # Apply aerosol radiative stratification adjustment (surface cooling / aloft stability)
            adjusted_profile: List[Tuple[float, float, str]] = []
            for idx, (z_agl, temp_c, label) in enumerate(profile):
                if idx == 0:
                    adjusted_profile.append((z_agl, temp_c + aerosol_temp_delta_c, label))
                elif z_agl <= 600.0:
                    # Slight upper-BL black carbon warming / attenuated cooling
                    adjusted_profile.append((z_agl, temp_c - 0.25 * aerosol_temp_delta_c, label))
                else:
                    adjusted_profile.append((z_agl, temp_c, label))

            # Analyze layer-by-layer vertical temperature gradient dT = T(z_{k+1}) - T(z_k)
            inversion_segments: List[Tuple[float, float, float]] = []
            lowest_layer_dt = adjusted_profile[1][1] - adjusted_profile[0][1]

            in_segment = False
            seg_base_z = 0.0
            seg_base_t = 0.0
            seg_top_z = 0.0
            seg_max_t = -1e9

            for k in range(len(adjusted_profile) - 1):
                z1, t1, _ = adjusted_profile[k]
                z2, t2, _ = adjusted_profile[k + 1]
                # Restrict boundary-layer inversion diagnostics to lowest 1500m AGL
                if z1 > 1500.0:
                    break
                if t2 > t1:
                    if not in_segment:
                        in_segment = True
                        seg_base_z = z1
                        seg_base_t = t1
                        seg_top_z = z2
                        seg_max_t = t2
                    else:
                        seg_top_z = z2
                        seg_max_t = max(seg_max_t, t2)
                else:
                    if in_segment:
                        inversion_segments.append((seg_base_z, seg_top_z, seg_max_t - seg_base_t))
                        in_segment = False

            if in_segment:
                inversion_segments.append((seg_base_z, seg_top_z, seg_max_t - seg_base_t))

            if inversion_segments:
                # Choose strongest vertical inversion layer
                best = max(inversion_segments, key=lambda seg: seg[2])
                base_z, top_z, strength_c = best
                depth_m = max(0.0, top_z - base_z)
                is_active = strength_c > 0.2
            else:
                base_z = adjusted_profile[0][0]
                top_z = adjusted_profile[1][0]
                strength_c = lowest_layer_dt  # negative => normal adiabatic cooling with height
                depth_m = 0.0
                is_active = False

            # Bulk Richardson across lowest observed atmospheric layer
            rib = calculate_bulk_richardson_number(
                adjusted_profile[0][1],
                adjusted_profile[1][1],
                adjusted_profile[0][0],
                adjusted_profile[1][0],
                wind_speed_ms,
            )

            trapping_score = 0.0
            if is_active:
                trapping_score += min(60.0, max(0.0, strength_c) * 14.0)
            if pbl_height_m < 400.0:
                trapping_score += ((400.0 - pbl_height_m) / 400.0) * 25.0
            if vc < 2000.0:
                trapping_score += ((2000.0 - vc) / 2000.0) * 20.0
            trapping_pct = round(min(100.0, max(0.0, trapping_score)), 1)

            if is_active and (strength_c >= 2.5 or (vc < 1500.0 and pbl_height_m < 250.0)):
                trapping_indicator = "CRITICAL_TRAPPING"
            elif is_active and strength_c >= 1.0:
                trapping_indicator = "MODERATE_INVERSION"
            elif is_active:
                trapping_indicator = "MILD_INVERSION"
            elif vc < 2000.0:
                trapping_indicator = "SHALLOW_PBL_STAGNATION"
            else:
                trapping_indicator = "CONVECTIVE_DISPERSION"

            return {
                "available": True,
                "diagnostic_mode": "vertical_profile",
                "is_inversion_active": bool(is_active),
                "inversion_strength_c": round(float(strength_c), 2),
                "inversion_layer_depth_m": round(float(depth_m), 1),
                "inversion_base_m_agl": round(float(base_z), 1),
                "inversion_top_m_agl": round(float(top_z), 1),
                "pbl_height_m": round(float(pbl_height_m), 1),
                "ventilation_index_m2s": vc,
                "bulk_richardson_number": rib,
                "trapping_indicator": trapping_indicator,
                "trapping_efficiency_pct": trapping_pct,
                "vertical_levels_used": [lbl for _, _, lbl in adjusted_profile],
                "note": (
                    f"Computed from vertical profile T(z2)-T(z1) across {len(adjusted_profile)} levels "
                    f"({adjusted_profile[0][2]} to {adjusted_profile[-1][2]})."
                ),
            }

        # Vertical atmospheric temperature levels unavailable: do NOT fabricate profile or pass T_soil-T_2m off as true inversion
        return {
            "available": False,
            "diagnostic_mode": "unavailable",
            "is_inversion_active": None,
            "inversion_strength_c": None,
            "inversion_layer_depth_m": None,
            "inversion_base_m_agl": None,
            "inversion_top_m_agl": None,
            "pbl_height_m": round(float(pbl_height_m), 1),
            "ventilation_index_m2s": vc,
            "bulk_richardson_number": None,
            "trapping_indicator": "PROFILE_UNAVAILABLE" if vc >= 2000.0 else "SHALLOW_PBL_UNVERIFIED_INVERSION",
            "trapping_efficiency_pct": None,
            "vertical_levels_used": [],
            "note": (
                "Vertical pressure-level atmospheric temperatures T(z) are unavailable in this dataset; "
                "inversion strength and layer depth are marked unavailable rather than approximated from surface soil temperature."
            ),
        }
