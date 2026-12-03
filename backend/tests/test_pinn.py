"""Phase 5 tests: PINN architecture, bounded residual inference, and offline training pipeline."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from backend.data.storage.parquet_store import ParquetStore
from backend.data.storage.sqlite_store import SQLiteStore
from backend.pinn.inference import PINNInferenceEngine
from backend.pinn.network import BC_COLUMNS, STATE_COLUMNS
from backend.pinn.train import train_and_evaluate_pinn


def _make_synthetic_parquet(path: Path, n_hours: int = 240) -> Path:
    t0 = datetime(2026, 10, 15, 0, 0, tzinfo=timezone.utc)
    timestamps = [t0 + timedelta(hours=h) for h in range(n_hours)]
    hours = np.arange(n_hours, dtype=float)
    ist_h = (hours + 5.5) % 24.0
    solar = np.maximum(0.0, np.sin(np.pi * (ist_h - 6.0) / 12.0))
    pbl = 120.0 + 1100.0 * (solar**1.2)
    ws = 1.4 + 2.0 * solar
    temp = 20.0 + 6.0 * np.sin(np.pi * (ist_h - 9.0) / 12.0)

    pm25 = 110.0 + 45.0 * np.cos(2.0 * np.pi * (ist_h - 2.0) / 24.0) + 12.0 * np.sin(hours * 0.1)
    pm10 = pm25 * 1.65 + 25.0
    no2 = 45.0 + 25.0 * np.exp(-((ist_h - 9.0) ** 2) / 5.0) + 30.0 * np.exp(-((ist_h - 20.0) ** 2) / 6.0)
    o3 = np.where((ist_h >= 7.0) & (ist_h <= 18.0), 22.0 + 38.0 * solar, 14.0)

    store = ParquetStore(raw_dir=path.parent, processed_dir=path.parent)
    return store.save_columns(
        {
            "timestamp_utc": timestamps,
            "pbl_height_m": pbl,
            "temperature_2m_c": temp,
            "relative_humidity_pct": 75.0 - 25.0 * solar,
            "wind_speed_10m_ms": ws,
            "wind_direction_10m_deg": np.full(n_hours, 310.0),
            "sw_radiation_wm2": 650.0 * solar,
            "precipitation_mm": np.zeros(n_hours),
            "upwind_frp_forcing": np.where((hours > 120) & (hours < 150), 0.02, 0.0),
            "pm25": pm25,
            "pm10": pm10,
            "no2": no2,
            "o3": o3,
        },
        path.name,
        processed=True,
    )


def test_pinn_pending_state_when_untrained(tmp_path: Path):
    """Inference engine reports training_pending when no checkpoint exists and does not retrain."""
    store = SQLiteStore(tmp_path / "test.db")
    engine = PINNInferenceEngine(checkpoint_path=tmp_path / "missing.pt", store=store)
    assert engine.is_trained is False
    status = engine.get_status()
    assert status["status"] == "training_pending"

    x0 = np.array([150.0, 260.0, 55.0, 25.0])
    u_seq = np.zeros((24, len(BC_COLUMNS)), dtype=np.float32)
    u_seq[:, 0] = 350.0
    u_seq[:, 1] = 20.0
    u_seq[:, 2] = 70.0
    u_seq[:, 3] = 2.0
    u_seq[:, 9] = 1.0

    traj_phys, traj_hyb, uses_pinn = engine.predict_trajectories(x0, u_seq)
    assert uses_pinn is False
    assert traj_phys.shape == (24, 4)
    assert np.allclose(traj_phys, traj_hyb)
    assert np.all(traj_phys[:, 1] >= traj_phys[:, 0])


def test_pinn_offline_train_save_and_inference(tmp_path: Path):
    """Offline training saves checkpoint, records metrics, and inference loads checkpoint locally."""
    ds_path = _make_synthetic_parquet(tmp_path / "synthetic.parquet", 260)
    ckpt_path = tmp_path / "pinn_ckpt.pt"
    store = SQLiteStore(tmp_path / "test.db")

    report = train_and_evaluate_pinn(
        dataset_path=ds_path,
        checkpoint_path=ckpt_path,
        val_hours=48,
        ode_epochs=20,
        pinn_epochs=30,
        window_len=12,
        store=store,
    )
    assert report["trained"] is True
    assert ckpt_path.exists()
    assert "physics_only" in report["metrics"]
    assert "hybrid_pinn" in report["metrics"]
    for sp in STATE_COLUMNS:
        assert report["metrics"]["hybrid_pinn"][sp]["mae"] is not None
        assert report["metrics"]["hybrid_pinn"][sp]["rmse"] is not None

    engine = PINNInferenceEngine(checkpoint_path=ckpt_path, store=store)
    assert engine.is_trained is True

    x0 = np.array([130.0, 230.0, 50.0, 24.0])
    u_seq = np.zeros((72, len(BC_COLUMNS)), dtype=np.float32)
    u_seq[:, 0] = 300.0
    u_seq[:, 1] = 22.0
    u_seq[:, 2] = 68.0
    u_seq[:, 3] = 2.2
    u_seq[:, 9] = 1.0

    traj_phys, traj_hyb, uses_pinn = engine.predict_trajectories(x0, u_seq)
    assert uses_pinn is True
    assert traj_hyb.shape == (72, 4)
    assert np.all(traj_hyb >= 0.5)
    assert np.all(traj_hyb[:, 1] >= traj_hyb[:, 0])
