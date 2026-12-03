"""Stage 5 PINN Networks & Coupled ODE Attractor (adapted & extended from solution.py).

Supports the 4-species atmospheric state vector:
  X(t) = [PM2.5(t), PM10(t), NO2(t), O3(t)]  (all in µg/m³)
with explicit two-way aerosol-radiation-PBL dome feedback and RK4 integration.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

STATE_COLUMNS = ["pm25", "pm10", "no2", "o3"]

BC_COLUMNS = [
    "pbl_height_m",
    "temperature_2m_c",
    "relative_humidity_pct",
    "wind_speed_10m_ms",
    "nw_wind_component",
    "sw_radiation_wm2",
    "precipitation_mm",
    "surface_cooling_proxy",
    "upwind_frp_forcing",
    "urban_activity_proxy",
    "sin_hour",
    "cos_hour",
]


class AtmosphericAttractorODE(nn.Module):
    """Coupled reduced-order PBL box ODEs for [PM2.5, PM10, NO2, O3].

    Reuses and extends the Agentic-PINN `AtmosphericAttractorODE` formulation:
      1. Two-way aerosol-radiation dome feedback: combined fine PM2.5 + coarse PM10
         loading suppresses effective mixing height h_eff and attenuates daytime heating.
      2. Separate urban emission priors + independent PM10 coarse dust/settling dynamics.
      3. Upwind biomass-burning FRP forcing into PM2.5, PM10, and trace NO2.
      4. Wind ventilation relaxation, precipitation wet scavenging, and temperature-dependent
         Leighton NO2-O3 photochemistry.
    """

    def __init__(self) -> None:
        super().__init__()
        # Independent learnable physical priors (log-parameterized for strict positivity)
        self.log_e_pm25 = nn.Parameter(torch.tensor(9.35))      # ~11,500 µg/m²/hr
        self.log_e_pm10 = nn.Parameter(torch.tensor(10.05))     # ~23,100 µg/m²/hr (independent coarse+fine)
        self.log_e_no2 = nn.Parameter(torch.tensor(8.25))       # ~3,830 µg/m²/hr
        self.log_beta_dome = nn.Parameter(torch.tensor(-6.2))   # Radiative PBL dome collapse sensitivity
        self.log_k_vent = nn.Parameter(torch.tensor(-3.2))      # Horizontal ventilation [1 / (m/s * hr)]
        self.log_v_dep_pm25 = nn.Parameter(torch.tensor(1.15))  # Fine deposition velocity [m/hr]
        self.log_v_dep_pm10 = nn.Parameter(torch.tensor(2.25))  # Coarse settling + dry deposition [m/hr]
        self.log_k_wash_pm25 = nn.Parameter(torch.tensor(-0.8)) # Fine wet scavenging [1/mm]
        self.log_k_wash_pm10 = nn.Parameter(torch.tensor(-0.5)) # Coarse wet scavenging [1/mm]
        self.log_k_photo = nn.Parameter(torch.tensor(-2.0))     # NO2 photolysis rate [1/hr]
        self.log_k_titr = nn.Parameter(torch.tensor(-5.4))      # NOx-O3 titration rate [m³/(µg*hr)]
        self.log_alpha_fire = nn.Parameter(torch.tensor(1.5))   # Upwind FRP -> PM2.5 coupling
        self.log_alpha_fire_pm10 = nn.Parameter(torch.tensor(1.65))  # Upwind FRP -> PM10 coupling
        self.pm25_bg = nn.Parameter(torch.tensor(42.0))
        self.pm10_bg = nn.Parameter(torch.tensor(78.0))
        self.no2_bg = nn.Parameter(torch.tensor(12.0))
        self.o3_bg = nn.Parameter(torch.tensor(35.0))

    def forward(self, x: torch.Tensor, u_bc: torch.Tensor) -> torch.Tensor:
        """Compute dX/dt = f_physics(X, U) with shape [..., 4]."""
        pm25 = torch.clamp(x[..., 0], min=0.5)
        pm10 = torch.clamp(x[..., 1], min=0.5)
        no2 = torch.clamp(x[..., 2], min=0.5)
        o3 = torch.clamp(x[..., 3], min=0.5)

        h_pbl_raw = torch.clamp(u_bc[..., 0], min=45.0)
        temp_c = u_bc[..., 1]
        rh = torch.clamp(u_bc[..., 2], min=0.0, max=100.0)
        ws = torch.clamp(u_bc[..., 3], min=0.0)
        sw_rad = torch.clamp(u_bc[..., 5], min=0.0)
        precip = torch.clamp(u_bc[..., 6], min=0.0)
        cooling_proxy = u_bc[..., 7]
        frp_fire = torch.clamp(u_bc[..., 8], min=0.0)
        urban_act = torch.clamp(u_bc[..., 9], min=0.35)
        sin_h = u_bc[..., 10]
        cos_h = u_bc[..., 11]

        e_pm25 = torch.exp(self.log_e_pm25)
        e_pm10 = torch.exp(self.log_e_pm10)
        e_no2 = torch.exp(self.log_e_no2)
        beta_dome = torch.exp(self.log_beta_dome)
        k_vent = torch.exp(self.log_k_vent)
        v_dep_25 = torch.exp(self.log_v_dep_pm25)
        v_dep_10 = torch.exp(self.log_v_dep_pm10)
        k_wash_25 = torch.exp(self.log_k_wash_pm25)
        k_wash_10 = torch.exp(self.log_k_wash_pm10)
        k_photo = torch.exp(self.log_k_photo)
        k_titr = torch.exp(self.log_k_titr)
        alpha_fire = torch.exp(self.log_alpha_fire)
        alpha_fire_10 = torch.exp(self.log_alpha_fire_pm10)

        # Two-way Aerosol-Radiation-PBL Dome Feedback
        coarse_excess = torch.relu(pm10 - pm25)
        pm_optical_load = pm25 + 0.25 * coarse_excess
        stab_factor = torch.sigmoid(-cooling_proxy * 1.2)
        # Radiative dimming cools daytime surface slightly and suppresses convective PBL mixing
        tau_proxy = torch.clamp(0.0022 * pm25 + 0.0005 * coarse_excess, max=2.5)
        delta_t_aer = -0.0045 * sw_rad * (1.0 - torch.exp(-tau_proxy))
        temp_eff = temp_c + torch.clamp(delta_t_aer, min=-3.5, max=0.0)

        h_eff = h_pbl_raw * torch.exp(-beta_dome * pm_optical_load * (0.5 + 0.5 * stab_factor))
        h_eff = torch.clamp(h_eff, min=55.0)

        # Diurnal emission modulation
        diurnal_mod = torch.clamp(urban_act * (1.0 + 0.20 * (-sin_h) + 0.15 * (-cos_h)), min=0.35)

        lambda_vent = k_vent * (ws + 0.3)
        lambda_wash_25 = k_wash_25 * precip
        lambda_wash_10 = k_wash_10 * precip

        hygro_growth = 1.0 + 0.25 * torch.relu((rh - 70.0) / 30.0)

        # 1. d(PM2.5)/dt
        secondary_25 = 0.014 * hygro_growth * pm25 * torch.clamp(1.0 - pm25 / 600.0, min=0.0)
        dpm25_dt = (
            (e_pm25 * diurnal_mod) / h_eff
            + alpha_fire * frp_fire
            - lambda_vent * (pm25 - torch.clamp(self.pm25_bg, 15.0, 95.0))
            - (v_dep_25 / h_eff + lambda_wash_25) * pm25
            + secondary_25
        )

        # 2. d(PM10)/dt (independent emission flux, faster settling/washout, plus secondary fine addition)
        dust_resusp_mod = torch.clamp(0.85 + 0.25 * torch.relu(ws - 1.5), min=0.7, max=1.6)
        dpm10_dt = (
            (e_pm10 * diurnal_mod * dust_resusp_mod) / h_eff
            + alpha_fire_10 * frp_fire
            - lambda_vent * (pm10 - torch.clamp(self.pm10_bg, 30.0, 160.0))
            - (v_dep_10 / h_eff + lambda_wash_10) * pm10
            + secondary_25
        )

        # 3. d(NO2)/dt and 4. d(O3)/dt (temperature-dependent Leighton cycle)
        j_photolysis = k_photo * (sw_rad / 500.0) * torch.exp(0.02 * (temp_eff - 20.0))
        k_titr_t = k_titr * torch.exp(0.015 * (temp_eff - 20.0))
        o3_prod = 1.45 * j_photolysis * no2
        o3_titr = k_titr_t * no2 * o3

        dno2_dt = (
            (e_no2 * diurnal_mod) / h_eff
            + 0.08 * alpha_fire * frp_fire
            - lambda_vent * (no2 - torch.clamp(self.no2_bg, 5.0, 35.0))
            - j_photolysis * no2
            + (46.0 / 48.0) * o3_titr
            - (2.4 / h_eff + 0.14 * precip + 0.035) * no2
        )

        do3_dt = (
            o3_prod
            - o3_titr
            - lambda_vent * (o3 - torch.clamp(self.o3_bg, 15.0, 65.0))
            - (4.2 / h_eff) * o3
        )

        return torch.stack([dpm25_dt, dpm10_dt, dno2_dt, do3_dt], dim=-1)


class ResidualDivergencePINN(nn.Module):
    """Learns bounded residual correction N_theta(x, u_bc, t) in co-moving residual space."""

    def __init__(self, state_dim: int = 4, bc_dim: int = 12, hidden_dim: int = 64) -> None:
        super().__init__()
        in_dim = state_dim + bc_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, state_dim),
        )
        # Zero-init output head so initial model matches exact ODE physics prior
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

        self.register_buffer("x_scale", torch.tensor([150.0, 240.0, 65.0, 50.0]))
        self.register_buffer("bc_mean", torch.zeros(bc_dim))
        self.register_buffer("bc_std", torch.ones(bc_dim))
        self.register_buffer("max_rate_scale", torch.tensor([35.0, 55.0, 15.0, 12.0]))

    def set_bc_stats(self, u_bc: torch.Tensor) -> None:
        self.bc_mean.copy_(u_bc.mean(dim=0))
        self.bc_std.copy_(torch.clamp(u_bc.std(dim=0), min=1e-4))

    def forward(self, x: torch.Tensor, u_bc: torch.Tensor) -> torch.Tensor:
        x_norm = x / self.x_scale
        bc_norm = (u_bc - self.bc_mean) / self.bc_std
        inp = torch.cat([x_norm, bc_norm], dim=-1)
        # Bounded smooth tanh correction keeps residual physically constrained
        return torch.tanh(self.net(inp)) * self.max_rate_scale


def rk4_step(
    ode_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x_t: torch.Tensor,
    u_t: torch.Tensor,
    u_next: torch.Tensor,
    dt: float = 1.0,
) -> torch.Tensor:
    """Differentiable 4th-order Runge-Kutta step with physical lower bounds & PM10 >= PM2.5."""
    u_mid = 0.5 * (u_t + u_next)
    k1 = ode_fn(x_t, u_t)
    k2 = ode_fn(x_t + 0.5 * dt * k1, u_mid)
    k3 = ode_fn(x_t + 0.5 * dt * k2, u_mid)
    k4 = ode_fn(x_t + dt * k3, u_next)
    next_x = torch.clamp(x_t + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), min=0.5)
    # Enforce physical mass consistency: PM10 >= PM2.5
    pm25 = next_x[..., 0]
    pm10 = torch.maximum(next_x[..., 1], pm25)
    return torch.stack([pm25, pm10, next_x[..., 2], next_x[..., 3]], dim=-1)


def rollout_trajectory(
    ode_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    u_seq: torch.Tensor,
    dt: float = 1.0,
) -> torch.Tensor:
    """Integrate forward over `T` steps given `x0 [B, 4]` and `u_seq [B, T, bc_dim]`."""
    _, t_steps, _ = u_seq.shape
    preds = [x0]
    curr_x = x0
    for t in range(t_steps - 1):
        curr_x = rk4_step(ode_fn, curr_x, u_seq[:, t, :], u_seq[:, t + 1, :], dt=dt)
        preds.append(curr_x)
    return torch.stack(preds, dim=1)
