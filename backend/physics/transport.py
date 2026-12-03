"""Module A: Reduced-order Advection-Diffusion-Reaction Pollution Transport Solver."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np


class PollutionTransportModule:
    """Implements reduced-order transport: dC/dt = -u·grad(C) + div(K grad(C)) + E + R - L.

    Provides both:
    1. Column-averaged ODE tendencies for single-point / box trajectories.
    2. Stability-checked 2D finite-volume cell-to-cell advection-diffusion transport across
       a regional spatial grid using CFL + Fourier substepping.
    """

    def __init__(
        self,
        k_vent: float = 0.041,
        base_diffusivity_m2s: float = 2500.0,
        pm25_bg: float = 42.0,
        pm10_bg: float = 78.0,
        no2_bg: float = 12.0,
        o3_bg: float = 35.0,
    ) -> None:
        self.k_vent = k_vent
        self.base_diffusivity_m2s = base_diffusivity_m2s
        self.background = np.array([pm25_bg, pm10_bg, no2_bg, o3_bg], dtype=float)

    def effective_eddy_diffusivity(
        self,
        pbl_effective_m: float,
        wind_speed_ms: float,
        inversion_active: bool = False,
    ) -> float:
        """Compute effective horizontal/subgrid mixing diffusivity K [m²/s]."""
        stability_mult = 0.35 if inversion_active else 1.0
        k_eff = self.base_diffusivity_m2s * stability_mult * (
            0.4 + 0.35 * (max(50.0, pbl_effective_m) / 500.0) + 0.25 * (max(0.2, wind_speed_ms) / 3.0)
        )
        return float(np.clip(k_eff, 150.0, 25000.0))

    def compute_column_tendency(
        self,
        state: np.ndarray,
        wind_speed_ms: float,
        pbl_effective_m: float,
        emission_flux_ug_m2_hr: np.ndarray,
        chem_loss_tendency: np.ndarray,
    ) -> np.ndarray:
        """Compute column-integrated transport + emission + chemistry tendency [µg/m³/hr]."""
        h_eff = max(45.0, float(pbl_effective_m))
        ws = max(0.0, float(wind_speed_ms))
        lambda_vent = self.k_vent * (ws + 0.3)

        # Ventilation advection relaxes cell concentration toward regional background
        adv_relax = -lambda_vent * (state - self.background)
        # Vertical mixing dilution of surface + upwind emissions into effective PBL
        emis_term = emission_flux_ug_m2_hr / h_eff

        return adv_relax + emis_term + chem_loss_tendency

    @staticmethod
    def compute_substep_count(
        u_ms: np.ndarray,
        v_ms: np.ndarray,
        dx_m: float,
        dy_m: float,
        k_diff_m2s: float,
        dt_seconds: float = 3600.0,
        max_cfl: float = 0.45,
        max_fourier: float = 0.20,
    ) -> int:
        """Determine required explicit integration substeps to satisfy CFL & diffusion stability."""
        u_max = float(np.max(np.abs(u_ms))) if u_ms.size else 0.0
        v_max = float(np.max(np.abs(v_ms))) if v_ms.size else 0.0

        cfl_dt = max_cfl / max(u_max / max(dx_m, 1.0) + v_max / max(dy_m, 1.0), 1e-9)
        inv_dx2 = 1.0 / max(dx_m, 1.0) ** 2 + 1.0 / max(dy_m, 1.0) ** 2
        diff_dt = max_fourier / max(k_diff_m2s * inv_dx2, 1e-9)
        safe_dt = max(10.0, min(dt_seconds, cfl_dt, diff_dt))
        return max(1, int(math.ceil(dt_seconds / safe_dt)))

    def step_2d_transport_grid(
        self,
        conc_grid: np.ndarray,
        u_grid_ms: np.ndarray,
        v_grid_ms: np.ndarray,
        dx_m: float,
        dy_m: float,
        k_diff_m2s: float,
        source_tendency_grid: np.ndarray,
        boundary_bg: np.ndarray,
        dt_seconds: float = 3600.0,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Advance a 2D spatial concentration grid `[ny, nx, n_species]` by `dt_seconds`.

        Uses first-order upwind advection for positivity/monotonicity, central-difference
        isotropic eddy diffusion, and open-boundary inflow relaxation to `boundary_bg`.
        """
        ny, nx, n_species = conc_grid.shape
        n_sub = self.compute_substep_count(
            u_grid_ms, v_grid_ms, dx_m, dy_m, k_diff_m2s, dt_seconds=dt_seconds
        )
        sub_dt_s = dt_seconds / n_sub
        sub_dt_hr = sub_dt_s / 3600.0

        c = conc_grid.astype(float, copy=True)
        for _ in range(n_sub):
            # Pad with inflow boundary concentration on edges (Zero-gradient outflow, bg inflow)
            c_pad = np.pad(c, ((1, 1), (1, 1), (0, 0)), mode="edge")
            # Override boundary ghost layers where wind blows INTO domain with regional background
            for s in range(n_species):
                bg_s = float(boundary_bg[s])
                # South boundary (row 0) inflow if v > 0
                inflow_s = v_grid_ms[0, :] > 0
                c_pad[0, 1:-1, s] = np.where(inflow_s, bg_s, c[0, :, s])
                # North boundary (row -1) inflow if v < 0
                inflow_n = v_grid_ms[-1, :] < 0
                c_pad[-1, 1:-1, s] = np.where(inflow_n, bg_s, c[-1, :, s])
                # West boundary (col 0) inflow if u > 0
                inflow_w = u_grid_ms[:, 0] > 0
                c_pad[1:-1, 0, s] = np.where(inflow_w, bg_s, c[:, 0, s])
                # East boundary (col -1) inflow if u < 0
                inflow_e = u_grid_ms[:, -1] < 0
                c_pad[1:-1, -1, s] = np.where(inflow_e, bg_s, c[:, -1, s])

            c_center = c_pad[1:-1, 1:-1, :]
            c_west = c_pad[1:-1, :-2, :]
            c_east = c_pad[1:-1, 2:, :]
            c_south = c_pad[:-2, 1:-1, :]
            c_north = c_pad[2:, 1:-1, :]

            u_exp = u_grid_ms[..., None]
            v_exp = v_grid_ms[..., None]

            # Upwind gradient -u * dC/dx - v * dC/dy
            dc_dx = np.where(u_exp >= 0.0, (c_center - c_west) / dx_m, (c_east - c_center) / dx_m)
            dc_dy = np.where(v_exp >= 0.0, (c_center - c_south) / dy_m, (c_north - c_center) / dy_m)
            adv_term = -(u_exp * dc_dx + v_exp * dc_dy)

            # Central Laplacian diffusion K * (d²C/dx² + d²C/dy²)
            d2c_dx2 = (c_east - 2.0 * c_center + c_west) / (dx_m**2)
            d2c_dy2 = (c_north - 2.0 * c_center + c_south) / (dy_m**2)
            diff_term = k_diff_m2s * (d2c_dx2 + d2c_dy2)

            c = c + sub_dt_s * (adv_term + diff_term) + sub_dt_hr * source_tendency_grid
            c = np.maximum(c, 0.5)

        # Enforce PM10 >= PM2.5 physical consistency
        if n_species >= 2:
            c[..., 1] = np.maximum(c[..., 1], c[..., 0])

        u_max = float(np.max(np.abs(u_grid_ms))) if u_grid_ms.size else 0.0
        v_max = float(np.max(np.abs(v_grid_ms))) if v_grid_ms.size else 0.0
        cfl_sub = sub_dt_s * (u_max / max(dx_m, 1.0) + v_max / max(dy_m, 1.0))

        return c, {
            "substeps": n_sub,
            "substep_cfl": round(cfl_sub, 4),
            "k_diff_m2s": round(k_diff_m2s, 1),
        }
