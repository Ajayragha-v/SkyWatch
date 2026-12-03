"""Local PINN inference loader (never retrains from scratch on forecast requests)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from backend.config.settings import settings
from backend.data.storage.sqlite_store import SQLiteStore, get_sqlite_store
from backend.pinn.network import (
    BC_COLUMNS,
    STATE_COLUMNS,
    AtmosphericAttractorODE,
    ResidualDivergencePINN,
    rollout_trajectory,
)

DEVICE = torch.device("cpu")


class PINNInferenceEngine:
    """Loads saved offline PINN checkpoints and runs local trajectory inference."""

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        store: Optional[SQLiteStore] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path or (settings.MODELS_DIR / settings.PINN_DEFAULT_CHECKPOINT))
        self.store = store or get_sqlite_store()
        self.attractor: Optional[AtmosphericAttractorODE] = None
        self.pinn: Optional[ResidualDivergencePINN] = None
        self.metadata: Dict[str, Any] = {}
        self.is_trained: bool = False
        self._load_checkpoint_if_available()

    def _load_checkpoint_if_available(self) -> None:
        if not self.checkpoint_path.exists():
            self.attractor = AtmosphericAttractorODE().to(DEVICE)
            self.pinn = None
            self.is_trained = False
            self.metadata = {
                "status": "training_pending",
                "trained": False,
                "message": "No offline PINN checkpoint saved yet. Using coupled physics prior only.",
            }
            return

        payload = torch.load(self.checkpoint_path, map_location=DEVICE, weights_only=False)
        hidden_dim = int(payload.get("hidden_dim", settings.PINN_HIDDEN_DIM))
        attractor = AtmosphericAttractorODE().to(DEVICE)
        attractor.load_state_dict(payload["attractor_state_dict"])
        attractor.eval()

        pinn = ResidualDivergencePINN(
            state_dim=len(STATE_COLUMNS),
            bc_dim=len(BC_COLUMNS),
            hidden_dim=hidden_dim,
        ).to(DEVICE)
        pinn.load_state_dict(payload["pinn_state_dict"])
        pinn.eval()

        self.attractor = attractor
        self.pinn = pinn
        self.is_trained = True
        self.metadata = {
            "status": "trained",
            "trained": True,
            "model_version": payload.get("model_version", "bigchunk_pinn_v2"),
            "trained_at_utc": payload.get("trained_at_utc"),
            "checkpoint_path": str(self.checkpoint_path),
            "train_rows": payload.get("train_rows"),
            "val_rows": payload.get("val_rows"),
            "metrics": payload.get("metrics", {}),
        }

    def reload(self) -> None:
        self._load_checkpoint_if_available()

    def get_status(self) -> Dict[str, Any]:
        reg = self.store.get_latest_model_record()
        return {
            **self.metadata,
            "registry_record": reg,
        }

    @torch.no_grad()
    def predict_trajectories(
        self,
        x0: np.ndarray,
        u_seq: np.ndarray,
        traffic_scale: float = 1.0,
        stubble_scale: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Run both Physics-Only ODE and Hybrid Physics+PINN trajectories over `u_seq [T, bc_dim]`.

        Returns `(traj_physics_only [T, 4], traj_hybrid [T, 4], uses_pinn)`.
        """
        if self.attractor is None:
            self._load_checkpoint_if_available()
        assert self.attractor is not None

        x0_t = torch.tensor(np.maximum(x0, 0.5), dtype=torch.float32, device=DEVICE).unsqueeze(0)
        x0_t[:, 1] = torch.maximum(x0_t[:, 1], x0_t[:, 0])
        u_mod = np.array(u_seq, dtype=np.float32, copy=True)
        # Apply counterfactual emission scaling cleanly to BC channels
        u_mod[:, 8] = u_mod[:, 8] * max(0.0, float(stubble_scale))
        u_mod[:, 9] = u_mod[:, 9] * max(0.1, float(traffic_scale))
        u_t = torch.tensor(u_mod, dtype=torch.float32, device=DEVICE).unsqueeze(0)

        traj_phys = rollout_trajectory(self.attractor, x0_t, u_t).squeeze(0).cpu().numpy()

        if self.is_trained and self.pinn is not None:
            def hybrid_fn(x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                f_phys = self.attractor(x, u)
                n_corr = self.pinn(x, u)
                # Physical guardrail: limit neural correction magnitude relative to physics scale
                max_corr = torch.maximum(0.65 * torch.abs(f_phys), torch.tensor([12.0, 20.0, 6.0, 5.0], device=x.device))
                n_bounded = torch.clamp(n_corr, min=-max_corr, max=max_corr)
                return f_phys + n_bounded

            traj_hyb = rollout_trajectory(hybrid_fn, x0_t, u_t).squeeze(0).cpu().numpy()
            return traj_phys, traj_hyb, True

        return traj_phys, traj_phys.copy(), False
