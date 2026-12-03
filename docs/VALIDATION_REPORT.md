# BIGCHUNK 2.0 — Validation & Integration Report

## 1. Automated Unit & Integration Test Suite (`pytest backend/tests/ -v`)

All **15 tests** passed (`15 passed in 99.75s`) across all six test modules:

| Test File | Tests Covered | Result |
|---|---|---|
| `backend/tests/test_collectors.py` | Blank `.env` key handling & secret redaction; Open-Meteo parsing, caching & stale fallback; OpenAQ v3 parsing & HTTP 429 retry/backoff; NASA FIRMS CSV parsing & confidence filtering | 4 / 4 PASSED |
| `backend/tests/test_processing_and_emissions.py` | Unit conversions (`ppb`/`mg/m³`/`µg/m³`), NaN preservation (no zero-fill), PyArrow Parquet reload; Urban + External FIRMS lag forcing `E_total = E_urban + E_external` | 2 / 2 PASSED |
| `backend/tests/test_physics.py` | Vertical inversion `S_inv = T(z2) - T(z1)` & soil-proxy rejection; two-way aerosol–radiation–PBL feedback loop; Leighton photolysis, washout & independent PM10 settling; CFL-checked 2D grid advection-diffusion | 4 / 4 PASSED |
| `backend/tests/test_pinn.py` | Untrained `training_pending` fallback without on-request retraining; offline train, checkpoint save & bounded hybrid inference (`PM10 >= PM2.5`) | 2 / 2 PASSED |
| `backend/tests/test_forecasting.py` | Regional Delhi-NCR cell initialization & 72h grid transport GeoJSON; cached 72h forecast rollout, P10–P90 ensemble uncertainty & What-If simulation with zero redundant API calls | 2 / 2 PASSED |
| `backend/tests/test_api_endpoints.py` | All `/api/*` endpoints (`/api/health`, `/api/data/status`, `/api/data/refresh`, `/api/forecast/generate`, `/api/forecast/latest`, `/api/forecast/history`, `/api/diagnostics/*`, `/api/model/status`, `/api/simulate`) | 1 / 1 PASSED |

## 2. Offline PINN Training & Held-Out Historical Validation (`python -u -m backend.pinn.train`)

- **Dataset**: Greater Noida Station 6978 (`data/raw/gnoida_6978_coupled_master.parquet` → `data/processed/historical_gnoida_6978.parquet`), 1,176 hourly records (`2026-10-01` to `2026-11-18` IST).
- **Temporal Split**: `1,104` training hours (`154` shooting windows of `16h`, stride `6`) / `72` held-out validation hours (`2026-11-15T18:00:00+00:00` to `2026-11-18T17:00:00+00:00`).
- **Training Convergence**:
  - Phase 1 (Coupled Physics ODE Attractor, 60 epochs): Loss `17.78504 → 0.45138`.
  - Phase 2 (Residual PINN, 90 epochs): Total loss `0.51997 → 0.34177` (Data `0.29098`, Physics collocation `0.13365`).
- **Held-Out 72-Hour Validation Metrics**:

| Pollutant | Valid Hours | Physics-Only MAE | Hybrid PINN MAE | Physics-Only RMSE | Hybrid PINN RMSE |
|---|---:|---:|---:|---:|---:|
| **PM2.5** (µg/m³) | 72 | 43.707 | **32.821** | 56.547 | **42.958** |
| **PM10** (µg/m³) | 72 | 57.051 | **42.584** | 68.425 | **49.312** |
| **NO2** (µg/m³) | 59 | 50.434 | **38.067** | 73.301 | **57.437** |
| **O3** (µg/m³) | 72 | **6.683** | 8.283 | **7.856** | 9.175 |

**Honest Interpretation**: The Hybrid Physics + PINN model reduced held-out MAE by **24.9%** on PM2.5, **25.4%** on PM10, and **24.5%** on NO2 relative to the coupled ODE baseline. On O3, the physics attractor already achieved low error (`6.683 µg/m³` MAE), while the multi-species PINN residual showed a `+1.60 µg/m³` MAE trade-off.

## 3. Frontend Production Build & Live End-to-End Smoke Verification

- **Next.js Production Build** (`cd frontend && npm run build`): Compiled and type-checked with zero errors (`Next.js 16.5.0 (Turbopack)`).
- **Live Backend Smoke Run** (`POST /api/forecast/generate` against live public Open-Meteo + trained checkpoint + blank OpenAQ/FIRMS `.env` keys):
  - Open-Meteo point + `5×5` Delhi-NCR grid batch returned `HTTP 200 OK` (2 API calls total).
  - Vertical temperature inversion diagnostics computed across `['2m_surface', '975hPa', '950hPa', '925hPa', '900hPa', '850hPa']` (`S_inv = +1.8 °C`, depth `164.1 m`, `54/72` inversion hours detected).
  - Regional `5×5` grid (`19.55 km` spacing) maintained CFL stability (`max_substeps = 2`, `max_cfl = 0.4404`).
  - Missing OpenAQ/FIRMS keys were cleanly reported without fabricating observations or credentials (`initial_state_source = historical_gnoida_climatology_seed`).
