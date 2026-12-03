"""Stage 5: Physics-Informed Neural Network (PINN) residual correction package."""

from backend.pinn.network import (
    AtmosphericAttractorODE,
    ResidualDivergencePINN,
    rk4_step,
    rollout_trajectory,
    STATE_COLUMNS,
    BC_COLUMNS,
)
from backend.pinn.inference import PINNInferenceEngine

__all__ = [
    "AtmosphericAttractorODE",
    "ResidualDivergencePINN",
    "rk4_step",
    "rollout_trajectory",
    "STATE_COLUMNS",
    "BC_COLUMNS",
    "PINNInferenceEngine",
]
