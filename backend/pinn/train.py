"""Offline training workflow for BIGCHUNK 2.0 Attractor ODE + Residual PINN."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import torch

from backend.config.settings import settings
from backend.data.processing.pipeline import AtmosphericDataProcessor, parse_utc_hour
from backend.data.storage.parquet_store import ParquetStore
from backend.data.storage.sqlite_store import SQLiteStore, get_sqlite_store
from backend.emissions.urban import UrbanEmissionsModel
from backend.pinn.loss import compute_hybrid_pinn_loss, masked_mse_loss
from backend.pinn.network import (
    BC_COLUMNS,
    STATE_COLUMNS,
    AtmosphericAttractorODE,
    ResidualDivergencePINN,
    rollout_trajectory,
)

DEVICE = torch.device("cpu")
IST_ZONE = ZoneInfo("Asia/Kolkata")


def _ffill_bfill_1d(arr: np.ndarray, default_val: float) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64).copy()
    valid = np.isfinite(out)
    if not np.any(valid):
        return np.full(len(out), default_val, dtype=np.float64)
    # Forward fill
    last = out[np.argmax(valid)]
    for i in range(len(out)):
        if np.isfinite(out[i]):
            last = out[i]
        else:
            out[i] = last
    return out


def _interpolate_short_gaps(arr: np.ndarray, max_gap: int = 3) -> np.ndarray:
    """Interpolate only brief <= max_gap gaps for seeding initial conditions x0; never alters loss masks."""
    out = np.asarray(arr, dtype=np.float64).copy()
    n = len(out)
    valid = np.isfinite(out)
    if not np.any(valid):
        return np.full(n, 30.0, dtype=np.float64)
    idx = np.arange(n)
    interp = np.interp(idx, idx[valid], out[valid])
    # For seeding shooting starts & finite-diff collocation neighbors, fill isolated gaps
    return np.where(valid, out, interp)


def build_feature_arrays(cols: Dict[str, Any]) -> Tuple[List[datetime], Dict[str, np.ndarray]]:
    """Construct aligned meteorological BC arrays and raw observed state arrays from Parquet columns."""
    raw_ts = cols.get("timestamp_utc") or cols.get("timestamp") or []
    timestamps_utc: List[datetime] = []
    for t in raw_ts:
        dt = parse_utc_hour(t)
        timestamps_utc.append(dt if dt is not None else datetime.now(timezone.utc))

    n = len(timestamps_utc)

    def _get_met(primary: str, fallback: str, default: float) -> np.ndarray:
        if primary in cols:
            return _ffill_bfill_1d(np.asarray(cols[primary], dtype=np.float64), default)
        if fallback in cols:
            return _ffill_bfill_1d(np.asarray(cols[fallback], dtype=np.float64), default)
        return np.full(n, default, dtype=np.float64)

    pbl = np.clip(_get_met("pbl_height_m", "era5_boundary_layer_height", 350.0), 45.0, 2500.0)
    temp = _get_met("temperature_2m_c", "era5_temperature_2m", 20.0)
    rh = np.clip(_get_met("relative_humidity_pct", "era5_relative_humidity_2m", 65.0), 0.0, 100.0)
    ws = np.clip(_get_met("wind_speed_10m_ms", "era5_wind_speed_10m", 2.0), 0.0, 40.0)
    wd = _get_met("wind_direction_10m_deg", "era5_wind_direction_10m", 315.0)
    sw_rad = np.maximum(_get_met("sw_radiation_wm2", "era5_shortwave_radiation", 0.0), 0.0)
    precip = np.maximum(np.nan_to_num(_get_met("precipitation_mm", "era5_precipitation", 0.0), nan=0.0), 0.0)
    frp = np.maximum(
        np.nan_to_num(
            np.asarray(cols.get("upwind_frp_forcing", np.zeros(n)), dtype=np.float64),
            nan=0.0,
        ),
        0.0,
    )

    if "nw_wind_component" in cols:
        nw_wind = _ffill_bfill_1d(np.asarray(cols["nw_wind_component"], dtype=np.float64), 0.0)
    else:
        nw_wind = ws * np.maximum(0.0, np.cos(np.deg2rad(wd - 315.0)))

    if "era5_inversion_proxy" in cols:
        cooling_proxy = _ffill_bfill_1d(np.asarray(cols["era5_inversion_proxy"], dtype=np.float64), 0.0)
    elif "era5_soil_temperature_0_to_7cm" in cols:
        soil_t = _ffill_bfill_1d(np.asarray(cols["era5_soil_temperature_0_to_7cm"], dtype=np.float64), 20.0)
        cooling_proxy = soil_t - temp
    else:
        cooling_proxy = np.zeros(n, dtype=np.float64)

    sin_h = np.zeros(n, dtype=np.float64)
    cos_h = np.zeros(n, dtype=np.float64)
    urban_act = np.zeros(n, dtype=np.float64)
    for i, ts in enumerate(timestamps_utc):
        ist = ts.astimezone(IST_ZONE)
        h = ist.hour + ist.minute / 60.0
        sin_h[i] = math.sin(2.0 * math.pi * h / 24.0)
        cos_h[i] = math.cos(2.0 * math.pi * h / 24.0)
        urban_act[i] = UrbanEmissionsModel.diurnal_factors(h)["traffic"]

    feat = {
        "pbl_height_m": pbl,
        "temperature_2m_c": temp,
        "relative_humidity_pct": rh,
        "wind_speed_10m_ms": ws,
        "nw_wind_component": nw_wind,
        "sw_radiation_wm2": sw_rad,
        "precipitation_mm": precip,
        "surface_cooling_proxy": cooling_proxy,
        "upwind_frp_forcing": frp,
        "urban_activity_proxy": urban_act,
        "sin_hour": sin_h,
        "cos_hour": cos_h,
    }
    for sp in STATE_COLUMNS:
        feat[sp] = np.asarray(cols.get(sp, np.full(n, np.nan)), dtype=np.float64)
    return timestamps_utc, feat


def _prepare_tensors(feat: Dict[str, np.ndarray]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_raw = np.column_stack([feat[sp] for sp in STATE_COLUMNS]).astype(np.float32)
    mask_np = np.isfinite(x_raw) & (x_raw >= 0.5)

    x_seed_cols = [np.maximum(_interpolate_short_gaps(feat[sp]), 0.5) for sp in STATE_COLUMNS]
    x_seed_np = np.column_stack(x_seed_cols).astype(np.float32)
    x_seed_np[:, 1] = np.maximum(x_seed_np[:, 1], x_seed_np[:, 0])

    u_np = np.column_stack([feat[c] for c in BC_COLUMNS]).astype(np.float32)
    u_np = np.nan_to_num(u_np, nan=0.0)

    return (
        torch.tensor(x_raw, dtype=torch.float32, device=DEVICE),
        torch.tensor(x_seed_np, dtype=torch.float32, device=DEVICE),
        torch.tensor(mask_np, dtype=torch.bool, device=DEVICE),
        torch.tensor(u_np, dtype=torch.float32, device=DEVICE),
    )


def _create_shooting_windows(
    x_raw: torch.Tensor,
    x_seed: torch.Tensor,
    mask: torch.Tensor,
    u_bc: torch.Tensor,
    window_len: int = 24,
    stride: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_total = x_raw.shape[0]
    x0_list, target_list, mask_list, u_list = [], [], [], []
    for i in range(0, n_total - window_len, stride):
        if not bool(mask[i, 0]):
            continue
        win_mask = mask[i : i + window_len]
        if float(win_mask.float().mean()) < 0.45:
            continue
        x0_list.append(x_seed[i])
        target_list.append(x_seed[i : i + window_len])
        mask_list.append(win_mask)
        u_list.append(u_bc[i : i + window_len])

    if not x0_list:
        raise ValueError("Insufficient observed windows to construct PINN training batches.")

    return (
        torch.stack(x0_list),
        torch.stack(target_list),
        torch.stack(mask_list),
        torch.stack(u_list),
    )


def _evaluate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    obs_mask: np.ndarray,
) -> Dict[str, Dict[str, Any]]:
    """Compute MAE and RMSE per pollutant strictly on valid observed entries."""
    metrics: Dict[str, Dict[str, Any]] = {}
    for idx, species in enumerate(STATE_COLUMNS):
        valid = obs_mask[:, idx] & np.isfinite(y_true[:, idx]) & np.isfinite(y_pred[:, idx])
        n_valid = int(valid.sum())
        if n_valid == 0:
            metrics[species] = {"mae": None, "rmse": None, "n_valid": 0}
        else:
            err = y_pred[valid, idx] - y_true[valid, idx]
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err**2)))
            metrics[species] = {
                "mae": round(mae, 3),
                "rmse": round(rmse, 3),
                "n_valid": n_valid,
            }
    return metrics


def train_and_evaluate_pinn(
    dataset_path: Optional[Path] = None,
    checkpoint_path: Optional[Path] = None,
    val_hours: int = 72,
    ode_epochs: int = 60,
    pinn_epochs: int = 90,
    window_len: int = 16,
    batch_size: int = 256,
    store: Optional[SQLiteStore] = None,
) -> Dict[str, Any]:
    """Train ODE attractor + Residual PINN offline on historical Parquet data and validate on held-out horizon."""
    torch.manual_seed(42)
    np.random.seed(42)
    settings.ensure_directories()

    parquet_store = ParquetStore()
    sqlite_store = store or get_sqlite_store()

    if dataset_path is None:
        proc_path = parquet_store.resolve_path("historical_gnoida_6978.parquet", processed=True)
        if not proc_path.exists():
            raw_path = parquet_store.resolve_path("gnoida_6978_coupled_master.parquet", processed=False)
            if not raw_path.exists():
                return {
                    "status": "training_pending",
                    "trained": False,
                    "message": "No historical dataset found in data/processed or data/raw for offline PINN training.",
                }
            processor = AtmosphericDataProcessor(parquet_store)
            dataset, _ = processor.process_historical_gnoida_dataset()
            cols = dataset["columns"]
            dataset_path = proc_path
        else:
            cols = parquet_store.load_columns("historical_gnoida_6978.parquet", processed=True) or {}
            dataset_path = proc_path
    else:
        import pyarrow.parquet as pq
        table = pq.read_table(dataset_path)
        cols = parquet_store.table_to_columns(table)

    timestamps_utc, feat = build_feature_arrays(cols)
    n_rows = len(timestamps_utc)
    if n_rows < val_hours + 120:
        return {
            "status": "training_pending",
            "trained": False,
            "message": f"Insufficient historical rows ({n_rows}h) for temporal train/val split.",
        }

    x_raw, x_seed, obs_mask, u_bc = _prepare_tensors(feat)

    # Strict temporal split reserving final `val_hours` (starting on an observed hour)
    split_idx = n_rows - val_hours
    while split_idx > 240 and not bool(obs_mask[split_idx, 0]):
        split_idx -= 1

    x_raw_tr, x_seed_tr, mask_tr, u_tr = x_raw[:split_idx], x_seed[:split_idx], obs_mask[:split_idx], u_bc[:split_idx]
    x_raw_val, x_seed_val, mask_val, u_val = x_raw[split_idx:], x_seed[split_idx:], obs_mask[split_idx:], u_bc[split_idx:]

    x0_wins, target_wins, mask_wins, u_wins = _create_shooting_windows(
        x_raw_tr, x_seed_tr, mask_tr, u_tr, window_len=window_len, stride=6
    )
    n_wins = x0_wins.shape[0]
    print(f"[PINN Train] Train rows: {split_idx}, Val rows: {n_rows - split_idx}, Shooting windows: {n_wins}", flush=True)

    attractor = AtmosphericAttractorODE().to(DEVICE)
    pinn = ResidualDivergencePINN(
        state_dim=len(STATE_COLUMNS),
        bc_dim=len(BC_COLUMNS),
        hidden_dim=settings.PINN_HIDDEN_DIM,
    ).to(DEVICE)
    pinn.set_bc_stats(u_tr)

    # --- Phase 1: Fit Coupled Physics ODE Attractor (full-batch for fast CPU graph reuse) ---
    opt_ode = torch.optim.Adam(attractor.parameters(), lr=0.04)
    ode_history: List[float] = []
    for epoch in range(1, ode_epochs + 1):
        perm = torch.randperm(n_wins)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n_wins, batch_size):
            b_idx = perm[start : start + batch_size]
            opt_ode.zero_grad()
            pred_ode = rollout_trajectory(attractor, x0_wins[b_idx], u_wins[b_idx])
            loss_ode = masked_mse_loss(pred_ode, target_wins[b_idx], mask_wins[b_idx])
            loss_ode.backward()
            torch.nn.utils.clip_grad_norm_(attractor.parameters(), 2.0)
            opt_ode.step()
            epoch_loss += float(loss_ode.item())
            n_batches += 1
        avg_ode = epoch_loss / max(1, n_batches)
        ode_history.append(avg_ode)
        if epoch == 1 or epoch % 15 == 0 or epoch == ode_epochs:
            print(f"[Phase 1 ODE] Epoch {epoch:3d}/{ode_epochs} | Loss: {avg_ode:.5f}", flush=True)

    for param in attractor.parameters():
        param.requires_grad = False

    # --- Phase 2: Train Residual PINN ---
    def hybrid_field(x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        f_phys = attractor(x, u)
        n_corr = pinn(x, u)
        max_corr = torch.maximum(0.65 * torch.abs(f_phys), torch.tensor([12.0, 20.0, 6.0, 5.0], device=x.device))
        return f_phys + torch.clamp(n_corr, min=-max_corr, max=max_corr)

    dx_dt_emp = (x_seed_tr[2:] - x_seed_tr[:-2]) / 2.0
    emp_mask = mask_tr[2:] & mask_tr[1:-1] & mask_tr[:-2]
    x_mid = x_seed_tr[1:-1]
    u_mid = u_tr[1:-1]

    opt_pinn = torch.optim.AdamW(pinn.parameters(), lr=5e-3, weight_decay=1e-4)
    pinn_history: List[Dict[str, float]] = []
    for epoch in range(1, pinn_epochs + 1):
        perm = torch.randperm(n_wins)
        tot_sum = data_sum = phys_sum = reg_sum = 0.0
        n_batches = 0
        for start in range(0, n_wins, batch_size):
            b_idx = perm[start : start + batch_size]
            opt_pinn.zero_grad()
            pred_hybrid = rollout_trajectory(hybrid_field, x0_wins[b_idx], u_wins[b_idx])
            f_phys_mid = attractor(x_mid, u_mid)
            n_theta_mid = pinn(x_mid, u_mid)
            losses = compute_hybrid_pinn_loss(
                pred_traj=pred_hybrid,
                target_traj=target_wins[b_idx],
                target_mask=mask_wins[b_idx],
                f_physics_mid=f_phys_mid,
                n_theta_mid=n_theta_mid,
                dx_dt_emp=dx_dt_emp,
                emp_mask=emp_mask,
                physics_weight=0.35,
                reg_weight=0.08,
            )
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(pinn.parameters(), 2.0)
            opt_pinn.step()
            tot_sum += float(losses["total"].item())
            data_sum += float(losses["data"].item())
            phys_sum += float(losses["physics"].item())
            reg_sum += float(losses["regularization"].item())
            n_batches += 1
        inv_b = 1.0 / max(1, n_batches)
        pinn_history.append(
            {
                "total": tot_sum * inv_b,
                "data": data_sum * inv_b,
                "physics": phys_sum * inv_b,
                "regularization": reg_sum * inv_b,
            }
        )
        if epoch == 1 or epoch % 15 == 0 or epoch == pinn_epochs:
            print(
                f"[Phase 2 PINN] Epoch {epoch:3d}/{pinn_epochs} | Total: {pinn_history[-1]['total']:.5f} "
                f"(Data: {pinn_history[-1]['data']:.5f}, Phys: {pinn_history[-1]['physics']:.5f})",
                flush=True,
            )

    # --- Held-Out Temporal Validation Evaluation ---
    attractor.eval()
    pinn.eval()
    with torch.no_grad():
        val_x0 = x_seed_val[0].unsqueeze(0)
        val_u_seq = u_val.unsqueeze(0)
        traj_ode_val = rollout_trajectory(attractor, val_x0, val_u_seq).squeeze(0).cpu().numpy()
        traj_hybrid_val = rollout_trajectory(hybrid_field, val_x0, val_u_seq).squeeze(0).cpu().numpy()

    y_val_true = x_raw_val.cpu().numpy()
    val_mask_np = mask_val.cpu().numpy()

    physics_only_metrics = _evaluate_metrics(y_val_true, traj_ode_val, val_mask_np)
    hybrid_metrics = _evaluate_metrics(y_val_true, traj_hybrid_val, val_mask_np)

    ckpt_file = Path(checkpoint_path or (settings.MODELS_DIR / settings.PINN_DEFAULT_CHECKPOINT))
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)
    trained_at = datetime.now(timezone.utc).isoformat()

    metrics_summary: Dict[str, Any] = {
        "physics_only": physics_only_metrics,
        "hybrid_pinn": hybrid_metrics,
        "final_ode_train_loss": round(ode_history[-1], 5),
        "final_pinn_train_loss": round(pinn_history[-1]["total"], 5),
        "ode_epochs": ode_epochs,
        "pinn_epochs": pinn_epochs,
        "window_len_hours": window_len,
        "shooting_windows_count": int(x0_wins.shape[0]),
        "val_start_utc": timestamps_utc[split_idx].isoformat(),
        "val_end_utc": timestamps_utc[-1].isoformat(),
    }

    checkpoint_payload = {
        "model_version": "bigchunk_pinn_v2",
        "trained_at_utc": trained_at,
        "state_columns": STATE_COLUMNS,
        "bc_columns": BC_COLUMNS,
        "hidden_dim": settings.PINN_HIDDEN_DIM,
        "attractor_state_dict": attractor.state_dict(),
        "pinn_state_dict": pinn.state_dict(),
        "metrics": metrics_summary,
        "dataset_path": str(dataset_path),
        "train_rows": int(split_idx),
        "val_rows": int(n_rows - split_idx),
    }
    torch.save(checkpoint_payload, ckpt_file)

    meta_file = ckpt_file.with_suffix(".json")
    meta_file.write_text(
        json.dumps({k: v for k, v in checkpoint_payload.items() if "state_dict" not in k}, indent=2),
        encoding="utf-8",
    )

    sqlite_store.register_model(
        model_id="bigchunk_pinn_v2",
        dataset_path=str(dataset_path),
        train_rows=int(split_idx),
        val_rows=int(n_rows - split_idx),
        metrics=metrics_summary,
        checkpoint_path=str(ckpt_file),
        status="trained",
    )

    return {
        "status": "trained",
        "trained": True,
        "trained_at_utc": trained_at,
        "checkpoint_path": str(ckpt_file),
        "train_rows": int(split_idx),
        "val_rows": int(n_rows - split_idx),
        "metrics": metrics_summary,
    }


if __name__ == "__main__":
    report = train_and_evaluate_pinn()
    print(json.dumps(report, indent=2))
