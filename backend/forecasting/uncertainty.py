"""Monte Carlo Ensemble Uncertainty Estimation for 72-hour weather & emission perturbations."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from backend.pinn.inference import DEVICE, PINNInferenceEngine
from backend.pinn.network import rollout_trajectory


class EnsembleUncertaintyEstimator:
    """Propagates an ensemble of perturbed weather & emission scenarios in one vectorized batch."""

    def __init__(self, pinn_engine: PINNInferenceEngine, n_members: int = 21, seed: int = 42) -> None:
        self.pinn_engine = pinn_engine
        self.n_members = max(5, int(n_members))
        self.seed = seed

    @torch.no_grad()
    def estimate_bands(
        self,
        x0: np.ndarray,
        u_seq: np.ndarray,
        traffic_scale: float = 1.0,
        stubble_scale: float = 1.0,
    ) -> Dict[str, np.ndarray]:
        """Run batched ensemble perturbations and return p10, p50, p90, std `[T, 4]`."""
        if self.pinn_engine.attractor is None:
            self.pinn_engine.reload()
        assert self.pinn_engine.attractor is not None

        rng = np.random.default_rng(self.seed)
        t_steps, bc_dim = u_seq.shape

        x0_batch = np.zeros((self.n_members, 4), dtype=np.float32)
        u_batch = np.zeros((self.n_members, t_steps, bc_dim), dtype=np.float32)

        u_scaled = np.array(u_seq, dtype=np.float32, copy=True)
        u_scaled[:, 8] = u_scaled[:, 8] * max(0.0, float(stubble_scale))
        u_scaled[:, 9] = u_scaled[:, 9] * max(0.1, float(traffic_scale))

        for m in range(self.n_members):
            x0_p = np.maximum(x0 * (1.0 + rng.normal(0.0, 0.08, size=4)), 0.5)
            x0_p[1] = max(x0_p[1], x0_p[0])
            x0_batch[m] = x0_p

            u_p = u_scaled.copy()
            pbl_mult = float(np.clip(1.0 + rng.normal(0.0, 0.14), 0.65, 1.40))
            ws_delta = float(rng.normal(0.0, 0.55))
            temp_delta = float(rng.normal(0.0, 1.0))
            rh_delta = float(rng.normal(0.0, 4.5))
            emis_mult = float(np.clip(1.0 + rng.normal(0.0, 0.18), 0.60, 1.45))
            fire_mult = float(np.clip(1.0 + rng.normal(0.0, 0.25), 0.40, 1.75))

            u_p[:, 0] = np.clip(u_p[:, 0] * pbl_mult + rng.normal(0.0, 20.0, size=t_steps), 45.0, 2500.0)
            u_p[:, 1] = u_p[:, 1] + temp_delta
            u_p[:, 2] = np.clip(u_p[:, 2] + rh_delta, 5.0, 100.0)
            u_p[:, 3] = np.clip(u_p[:, 3] + ws_delta + rng.normal(0.0, 0.2, size=t_steps), 0.15, 25.0)
            u_p[:, 4] = np.clip(u_p[:, 4] + 0.4 * ws_delta, 0.0, 25.0)
            u_p[:, 8] = np.maximum(0.0, u_p[:, 8] * fire_mult)
            u_p[:, 9] = np.maximum(0.3, u_p[:, 9] * emis_mult)
            u_batch[m] = u_p

        x0_t = torch.tensor(x0_batch, dtype=torch.float32, device=DEVICE)
        u_t = torch.tensor(u_batch, dtype=torch.float32, device=DEVICE)

        attractor = self.pinn_engine.attractor
        pinn = self.pinn_engine.pinn
        if self.pinn_engine.is_trained and pinn is not None:
            def field_fn(x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                f_phys = attractor(x, u)
                n_corr = pinn(x, u)
                max_corr = torch.maximum(0.65 * torch.abs(f_phys), torch.tensor([12.0, 20.0, 6.0, 5.0], device=x.device))
                return f_phys + torch.clamp(n_corr, min=-max_corr, max=max_corr)
        else:
            field_fn = attractor

        members = rollout_trajectory(field_fn, x0_t, u_t).cpu().numpy()

        return {
            "p10": np.percentile(members, 10, axis=0),
            "p50": np.percentile(members, 50, axis=0),
            "p90": np.percentile(members, 90, axis=0),
            "std": np.std(members, axis=0),
        }
