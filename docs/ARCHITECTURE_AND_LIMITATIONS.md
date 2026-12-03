# BIGCHUNK 2.0 — Scientific Architecture, Assumptions & Limitations

## 1. Seven-Stage System Architecture

1. **Stage 1 — Data Acquisition (`backend/data/collectors/`)**:
   - **Open-Meteo** (`/v1/forecast` single-point & multi-coordinate grid batch): Temperature, humidity, precipitation, shortwave radiation, boundary-layer height, 10m/100m wind vectors, and vertical pressure-level profiles (`1000..850 hPa` temperature & geopotential height). Public endpoints work without an API key; customer key optional.
   - **OpenAQ v3** (`/v3/locations`, `/v3/sensors/{id}/hours`): Ground-level PM2.5, PM10, NO2, O3 (plus SO2, CO) station measurements via `X-API-Key`.
   - **NASA FIRMS** (`/api/area/csv`): VIIRS active fire coordinates, timestamps, and Fire Radiative Power (FRP) across `73.5,28.0,77.6,32.5`.
   - **Caching & Resilience**: SQLite (`data/skywatch.db`) caches responses with TTLs, enforces exponential backoff on transient failures, respects HTTP 429 `Retry-After`, serves stale cache on upstream outage, and never invents fake credentials or fake observations when keys are blank.

2. **Stage 2 — Data Processing (`backend/data/processing/pipeline.py`)**:
   - Normalizes timestamps internally to UTC and exposes IST (`Asia/Kolkata`) strings.
   - Converts units (`ppb`/`ppm`/`mg/m³` -> `µg/m³` for PM2.5, PM10, NO2, O3, SO2; `mg/m³` for CO).
   - Flags invalid/out-of-range readings as `NaN` (`*_qc`, `*_is_missing`) — **never zero-filling missing pollutant measurements**.
   - Stores unified and historical hourly datasets in Apache Parquet (`pyarrow`).

3. **Stage 3 — Emissions & Atmospheric Initialization (`backend/emissions/`)**:
   - **Urban Baseline (`urban.py`)**: Configurable diurnal traffic, industrial, and residential/road-dust priors with documented provenance and `±30%` uncertainty. Not claimed as a facility-level stack inventory.
   - **External Fire Forcing (`external.py`)**: Estimates upwind FRP forcing using Haversine distance, forward plume bearing, wind alignment, and wind-speed transport lag. Treated strictly as an upwind emission forcing proxy, never as a direct PM2.5 measurement.
   - Combined forcing: $E(t) = E_{\text{urban}}(t) + E_{\text{external}}(t)$.

4. **Stage 4 — Coupled Atmospheric Physics Engine (`backend/physics/`)**:
   - **Module A (`transport.py`)**: Reduced-order advection-diffusion-reaction equation $\partial C / \partial t = -\mathbf{u}\cdot\nabla C + \nabla\cdot(K\nabla C) + E + R - L$, plus CFL/Fourier-substepped 2D finite-volume cell-to-cell transport.
   - **Module B (`inversion.py`)**: Vertical atmospheric temperature inversion strength $S_{\text{inv}} = T(z_2) - T(z_1)$, layer depth, base/top altitude, Bulk Richardson number, and ventilation index from vertical pressure-level profiles. Explicitly reports `unavailable` when vertical profiles are missing (never misrepresenting `T_soil - T_2m` as true atmospheric inversion).
   - **Module C (`aerosol_feedback.py`)**: Parameterized two-way aerosol-radiation-PBL feedback loop (`[PM2.5, PM10]` -> optical attenuation -> surface radiative cooling $Q_{\text{rad}}$ & aloft heating -> effective temperature & PBL compression -> modified stability, diffusivity, and dispersion).
   - **Module D (`chemistry.py`)**: Reduced-order temperature-dependent NO2-O3 Leighton photostationary cycling, RH-dependent secondary PM2.5 enhancement, dry deposition (faster coarse PM10 settling), and wet precipitation scavenging.

5. **Stage 5 — Local PINN Correction Engine (`backend/pinn/`)**:
   - Reuses and extends `AtmosphericAttractorODE` and `ResidualDivergencePINN` with RK4 integration across `[PM2.5, PM10, NO2, O3]` (with independent PM10 parameters and physical `PM10 >= PM2.5` constraint).
   - Trained offline via a two-phase procedure (Phase 1: ODE Attractor fit; Phase 2: Residual PINN trained with masked data loss + empirical collocation physics residual + closure regularization) on temporally separated historical Parquet data.
   - Forecast endpoints load the persisted checkpoint from `data/models/bigchunk_pinn_v2.pt` and apply bounded physical clamping to neural corrections.

6. **Stage 6 — Regional Grid & 72-Hour Forecast Generator (`backend/forecasting/`)**:
   - Configurable Delhi-NCR 2D spatial grid (`5×5` default) with IDW station initialization (when live station data exists) or urban-density prior, tracking hourly cell-to-cell plume movement and plume centroids.
   - 21-member batched Monte Carlo boundary perturbation ensemble providing `P10`–`P90` uncertainty intervals.

7. **Stage 7 — FastAPI Backend & Next.js Operational Dashboard**:
   - FastAPI serves `/api/*` endpoints from cached SQLite/Parquet data without triggering upstream APIs on dashboard loads.
   - Next.js + Plotly + Leaflet dark-navy interface presents Overview, 72-Hour Forecast, Atmospheric Diagnostics, Regional Dispersion Map, Emissions & Fires, and Model Benchmark / Policy Simulator.

## 2. Explicit Scientific Limitations

- **Reduced-order 2D spatial column**: The regional grid integrates a single boundary-layer column per cell across horizontal `(lat, lon)` coordinates rather than resolving 3D vertical Navier–Stokes / terrain-following sigma coordinates (e.g., WRF-Chem).
- **Simplified chemistry**: Tracks `[PM2.5, PM10, NO2, O3]` with parameterized photolysis, titration, hygroscopic growth, and deposition; excludes explicit speciated VOCs, HOx/ROx radical chains, and thermodynamic aerosol partitioning (ISORROPIA).
- **Parameterized aerosol-radiation feedback**: Uses an empirical Beer-Lambert extinction proxy and exponential PBL dome suppression rather than full Mie scattering and multi-band radiative transfer.
- **Urban emission priors**: Local emissions use configurable sector priors calibrated to Delhi-NCR diurnal profiles rather than an observed facility-level stack inventory.
- **Runtime note**: On Windows environments enforcing Application Control policies against newly downloaded Cython `.pyd` extensions (`pandas`, `scikit-learn`), BIGCHUNK 2.0 executes all Parquet I/O, time alignment, and metric calculations natively via `pyarrow`, `numpy`, `scipy`, and `torch`.
