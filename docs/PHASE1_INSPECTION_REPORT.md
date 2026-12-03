# BIGCHUNK 2.0 (SkyWatch) — Phase 1 Inspection & Implementation Report

## 1. Inspection Summary

### 1.1 Target Directory (`C:\Users\kajay\OneDrive\Desktop\SkyWatch`)
- The target folder currently exists and is empty (`created 2026-12-03`).
- Because it contains no source code yet, BIGCHUNK 2.0 will be built directly inside `C:\Users\kajay\OneDrive\Desktop\SkyWatch` while leaving the sibling `Milestone_2\` directory completely untouched.

### 1.2 Discovered Existing Assets (`C:\Users\kajay\OneDrive\Desktop\Milestone_2`)
Two prior artifacts exist in the sibling `Milestone_2\` folder:

1. **`Milestone_2\Agentic-PINN-Atmospheric-Model.zip`**:
   - `solution.py`: Implements `AtmosphericAttractorODE` (coupled ODE for `[PM2.5, NO2, O3]` with aerosol-radiation PBL dome suppression, diurnal rush-hour emissions, horizontal ventilation, wet washout, hygroscopic growth, and simplified NO2/O3 photochemistry), `ResidualDivergencePINN` (smooth `Tanh` MLP with zero-initialized final layer and normalized state/boundary inputs), an RK4 numerical integrator (`rk4_step`, `rollout_trajectory`), a two-phase training pipeline (Phase 1 ODE attractor fit, Phase 2 residual PINN with trajectory data loss + finite-difference collocation physics loss + closure regularization), and `AtmosphericDiagnosticAgent` (72h rollout, 25-member Monte Carlo boundary perturbation ensemble, counterfactual policy run, MAE/RMSE evaluation).
   - `fetch_all_data.py`: Three-source collector for Open-Meteo ERA5 archive, OpenAQ v3 ground stations (ppb-to-µg/m³ unit conversions), and NASA FIRMS VIIRS active fire detections with Haversine distance, plume bearing, and lagged wind-aligned advection forcing.
   - `gnoida_6978_coupled_master.parquet` & `.csv`: 1,176 hourly aligned rows (`2026-10-01` to `2026-11-18` IST) for Station 6978 (Knowledge Park III, Greater Noida) containing ERA5 weather + PM2.5 (1,044 valid), PM10 (1,041 valid), NO2 (1,017 valid), O3 (1,046 valid), CO (1,046 valid), SO2 (1,010 valid), and `upwind_frp_forcing`.
   - `Readme.md`, `requirement.txt`, `env.txt`.

2. **`Milestone_2\SkyWatch`** (existing v1.0 FastAPI + vanilla HTML/JS prototype; 11 pytest checks passing):
   - **Reusable modules**:
     - `app/utils/aqi_calculator.py`: Official CPCB NAAQS piecewise linear AQI calculation for PM2.5, PM10, NO2, O3, CO.
     - `app/utils/atmospheric_math.py`: Ventilation Index, Bulk Richardson Number, solar elevation, wind components, eddy diffusivity.
     - `app/api/v1/router.py`: List of 10 Delhi-NCR monitoring station coordinates (`MONITORED_NCR_STATIONS`) and What-If policy simulation interface.
   - **Identified scientific & engineering gaps relative to BIGCHUNK 2.0 / SIH26082**:
     - **Data acquisition**: `data_fetcher.py` does not integrate OpenAQ or real NASA FIRMS (uses seeded random fire hotspots); uses Open-Meteo Air Quality forecast as proxy observations; lacks persistent SQLite/Parquet caching, retry/backoff, and rate-limit handling; fallback synthesizes curves silently.
     - **Data processing**: Missing unified UTC-internal / IST-display pipeline, missingness/quality flags (without zero-filling missing values), and Parquet storage.
     - **Emissions**: No explicit separation of configurable `E_urban(t)` provenance and `E_external(t)` lagged FIRMS forcing.
     - **Physics engine**: `attractor_engine.py` uses static Fourier harmonics instead of a coupled ODE; `forecast_pipeline.py` lacks a computational aerosol -> radiation -> temperature/PBL -> transport two-way feedback loop; `estimate_temperature_inversion` uses a surface heuristic and synthesizes `pbl_temp = T - 0.0065*PBL` rather than using vertical pressure-level temperatures `T(z2) - T(z1)` (or explicitly marking unavailability/proxy).
     - **PINN**: `pinn_engine.py` re-initializes/re-trains 25 epochs on every API request instead of loading an offline-trained checkpoint (`AtmosphericAttractorODE` + `ResidualDivergencePINN` from `solution.py`), and `solution.py` only covers 3 pollutants (`PM2.5, NO2, O3`), missing independent `PM10` dynamics.
     - **Spatial grid**: `plume_dispersion.py` computes a static Gaussian puff snapshot instead of cell-to-cell advection-diffusion transport across a regional Delhi-NCR grid over 72 hours.
     - **Frontend**: `Milestone_2\SkyWatch\Frontend` is vanilla HTML/Chart.js (not present in the empty target folder); BIGCHUNK 2.0 specifies a Next.js + React + Plotly + Leaflet dark-navy/cyan dashboard with Model Information, Diagnostics, Uncertainty bands, and honest empty/availability states.

## 2. Incremental Implementation Plan (Phases 2–9)

- **Phase 2 — API Configuration, Three-Source Collectors & Local Caching**:
  - `.env` (strictly blank `OPEN_METEO_API_KEY=`, `OPENAQ_API_KEY=`, `NASA_FIRMS_MAP_KEY=`), `.env.example`, `.gitignore`.
  - `backend/data/storage/` (`sqlite_store.py` for metadata/cache/forecast runs/training metrics, `parquet_store.py` for raw/processed datasets).
  - `backend/data/collectors/` (`base.py` retry/backoff/429 rate-limit/timeout, `open_meteo.py` with vertical pressure-level temperatures `1000..850 hPa`, `openaq.py` v3 client with clear missing-key handling, `nasa_firms.py` CSV area client with clear missing-key handling).
- **Phase 3 — Data Processing & Emissions**:
  - `backend/data/processing/pipeline.py`: UTC internal timestamps, IST formatting, unit conversions (`ppb` -> `µg/m³`), invalid sensor detection, deduplication, quality flags (never zero-filling missing pollutants), hourly alignment, derived wind/atmospheric features, Parquet output. Import historical Greater Noida dataset into `data/raw/` and process into `data/processed/`.
  - `backend/emissions/` (`urban.py` configurable diurnal traffic/industrial/urban baseline with documented provenance, `external.py` lagged FIRMS FRP upwind forcing, `total.py` combining `E_total = E_urban + E_external`).
- **Phase 4 — Coupled Atmospheric Physics Engine**:
  - `backend/physics/`:
    - `inversion.py`: Vertical `S_inv = T(z2) - T(z1)` from pressure-level geopotential heights, inversion layer depth/base/top, trapping indicators, and explicit `available` / `proxy_estimated` / `unavailable` status (never presenting `T_soil - T_2m` as true atmospheric inversion).
    - `aerosol_feedback.py`: Parameterized two-way aerosol-radiation-PBL feedback (`PM2.5` + `PM10` radiative attenuation/heating tendency -> temperature & PBL height adjustment -> modified dispersion & trapping).
    - `chemistry.py`: Simplified NO2-O3 photochemistry, temperature-dependent rates, dry deposition, wet scavenging, and independent PM10 coarse-mode dynamics.
    - `transport.py` & `coupled_model.py`: Reduced-order advection-diffusion-reaction ODE/step solver with CFL/stability checks and coupled feedback loop.
- **Phase 5 — Local PINN Correction Engine & Offline Training**:
  - Reuse & extend `AtmosphericAttractorODE` and `ResidualDivergencePINN` from `solution.py` into 4-state `[PM2.5, PM10, NO2, O3]` modules (`backend/pinn/network.py`, `loss.py`, `train.py`, `inference.py`).
  - Offline training workflow on historical Greater Noida Parquet data with temporal train/validation split, data loss + physics residual loss + regularization loss, saved checkpoints in `data/models/`, and real physics-only vs. hybrid MAE/RMSE comparison.
- **Phase 6 — Regional Spatial Grid & 72-Hour Forecast Engine**:
  - `backend/forecasting/regional_grid.py`: Configurable Delhi-NCR spatial cell grid with explicit cell-to-cell upwind advection + diffusion transport, local urban emissions, and external plume inflow.
  - `backend/forecasting/uncertainty.py` & `forecast_engine.py`: 72-hour hourly rollout using cached inputs + loaded PINN checkpoint + Monte Carlo perturbed weather/emission uncertainty bands + What-If counterfactual support.
- **Phase 7 — FastAPI Backend**:
  - Modular FastAPI backend implementing all 11 required `/api/*` endpoints (`/api/health`, `/api/data/status`, `/api/data/refresh`, `/api/forecast/generate`, `/api/forecast/latest`, `/api/forecast/history`, `/api/diagnostics/inversion`, `/api/diagnostics/emissions`, `/api/diagnostics/dispersion`, `/api/model/status`, `/api/model/train`) plus `/api/stations` and `/api/simulate`.
- **Phase 8 — Next.js Operational Dashboard**:
  - Next.js + React + Plotly + Leaflet dashboard in `frontend/` (dark navy/charcoal theme with cyan/turquoise accents) covering Overview, 72-Hour Forecast (with uncertainty intervals), Atmospheric Diagnostics, Pollution Dispersion Map, Emissions Attribution, Model Information (physics vs. hybrid MAE/RMSE, training status, freshness, missing-data warnings), and What-If Simulator.
- **Phase 9 — Integration Testing & Final Verification**:
  - End-to-end automated backend test suite (all 13 required verification areas), offline PINN training & evaluation benchmark run, frontend production build check, and complete `README.md` + docs.
