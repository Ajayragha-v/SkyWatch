"""Stage 3: Total emissions aggregator E_total(t) = E_urban(t) + E_external(t)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from backend.emissions.external import ExternalEmissionsModel
from backend.emissions.urban import UrbanEmissionsModel


class EmissionsAggregator:
    """Combines local urban baseline emissions and upwind external fire forcing."""

    def __init__(
        self,
        urban_model: Optional[UrbanEmissionsModel] = None,
        external_model: Optional[ExternalEmissionsModel] = None,
    ) -> None:
        self.urban_model = urban_model or UrbanEmissionsModel()
        self.external_model = external_model or ExternalEmissionsModel()

    def build_hourly_forcing(
        self,
        timestamps_utc: Sequence[datetime],
        upwind_frp_forcing: Optional[np.ndarray] = None,
        delta_traffic_pct: float = 0.0,
        delta_stubble_pct: float = 0.0,
        spatial_density_factor: float = 1.0,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        urban = self.urban_model.evaluate_series(
            timestamps_utc=timestamps_utc,
            delta_traffic_pct=delta_traffic_pct,
            spatial_density_factor=spatial_density_factor,
        )
        frp_arr = (
            np.asarray(upwind_frp_forcing, dtype=np.float64)
            if upwind_frp_forcing is not None
            else np.zeros(len(timestamps_utc), dtype=np.float64)
        )
        ext = self.external_model.evaluate_series(
            upwind_frp_forcing=frp_arr,
            delta_stubble_pct=delta_stubble_pct,
        )

        combined: Dict[str, np.ndarray] = {**urban, **ext}
        for sp in ("pm25", "pm10", "no2", "o3"):
            combined[f"total_{sp}_flux"] = combined[f"urban_{sp}_flux"] + combined[f"external_{sp}_flux"]

        total_pm25 = np.maximum(combined["total_pm25_flux"], 1e-6)
        combined["urban_pm25_share_pct"] = (combined["urban_pm25_flux"] / total_pm25) * 100.0
        combined["external_pm25_share_pct"] = (combined["external_pm25_flux"] / total_pm25) * 100.0

        metadata: Dict[str, Any] = {
            "equation": "E(t) = E_urban(t) + E_external(t)",
            "units": "µg / m² / hr",
            "urban_provenance": self.urban_model.config.provenance,
            "urban_uncertainty_pct": self.urban_model.config.uncertainty_pct,
            "external_provenance": self.external_model.PROVENANCE,
            "mean_urban_pm25_share_pct": round(float(np.mean(combined["urban_pm25_share_pct"])), 1),
            "mean_external_pm25_share_pct": round(float(np.mean(combined["external_pm25_share_pct"])), 1),
        }
        return combined, metadata
