"""Stage 4: Coupled Atmospheric Physics Engine (Transport, Inversion, Aerosol Feedback, Chemistry)."""

from backend.physics.inversion import InversionDiagnosticsCalculator
from backend.physics.aerosol_feedback import AerosolWeatherFeedback
from backend.physics.chemistry import AtmosphericChemistryModule
from backend.physics.transport import PollutionTransportModule
from backend.physics.coupled_model import CoupledAtmosphericPhysicsModel

__all__ = [
    "InversionDiagnosticsCalculator",
    "AerosolWeatherFeedback",
    "AtmosphericChemistryModule",
    "PollutionTransportModule",
    "CoupledAtmosphericPhysicsModel",
]
