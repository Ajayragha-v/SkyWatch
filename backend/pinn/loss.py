"""Physics-informed loss functions: masked data loss, collocation physics residual, and regularization."""

from __future__ import annotations

from typing import Dict

import torch

LOSS_SCALE = torch.tensor([100.0, 160.0, 40.0, 35.0])


def masked_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute normalized MSE strictly on valid (observed) points, ignoring NaN gaps."""
    scale = LOSS_SCALE.to(pred.device)
    safe_target = torch.where(mask, target, pred.detach())
    sq_err = ((pred - safe_target) / scale) ** 2
    valid_float = mask.to(pred.dtype)
    denom = torch.clamp(valid_float.sum(), min=1.0)
    return (sq_err * valid_float).sum() / denom


def compute_hybrid_pinn_loss(
    pred_traj: torch.Tensor,
    target_traj: torch.Tensor,
    target_mask: torch.Tensor,
    f_physics_mid: torch.Tensor,
    n_theta_mid: torch.Tensor,
    dx_dt_emp: torch.Tensor,
    emp_mask: torch.Tensor,
    physics_weight: float = 0.35,
    reg_weight: float = 0.08,
) -> Dict[str, torch.Tensor]:
    """Compute combined PINN training loss:
      L = L_data + physics_weight * L_physics_residual + reg_weight * L_regularization
    """
    scale = LOSS_SCALE.to(pred_traj.device)
    loss_data = masked_mse_loss(pred_traj, target_traj, target_mask)

    # Collocation PDE residual: dX/dt_obs - (f_physics + N_theta) = 0 (only where neighbors observed)
    f_total = f_physics_mid + n_theta_mid
    safe_dx = torch.where(emp_mask, dx_dt_emp, f_total.detach())
    colloc_sq = ((safe_dx - f_total) / scale) ** 2
    emp_float = emp_mask.to(pred_traj.dtype)
    loss_physics = (colloc_sq * emp_float).sum() / torch.clamp(emp_float.sum(), min=1.0)

    # Regularization keeping residual N_theta small so physics stays dominant
    loss_reg = torch.mean((n_theta_mid / scale) ** 2)

    total = loss_data + physics_weight * loss_physics + reg_weight * loss_reg
    return {
        "total": total,
        "data": loss_data,
        "physics": loss_physics,
        "regularization": loss_reg,
    }
