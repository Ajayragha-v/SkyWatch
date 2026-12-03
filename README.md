# BIGCHUNK 2.0 (SkyWatch) — Hybrid Physics-Informed Atmospheric Forecasting

**Smart India Hackathon 2026 — SIH26082**  
72-hour coupled weather–pollution forecasting system for **Delhi-NCR**, combining a reduced-order coupled atmospheric physics engine with a locally trained Residual Physics-Informed Neural Network (**PINN**).

---

## Architecture Overview (7 Stages)

1. **Stage 1 — Data Acquisition (`backend/data/collectors/`)**
   - **Open-Meteo** (`/v1/forecast`): Temperature, relative humidity, wind speed & direction (10m/100m), precipitation, shortwave radiation, boundary-layer height, and vertical atmospheric pressure-level temperatures (`1000..850 hPa`) + geopotential heights. Public endpoints work without an API key.
   - **OpenAQ v3** (`/v3/locations`, `/v3/sensors/{id}/hours`): Ground station measurements (`PM2.5`, `PM10`, `NO2`, `O3`, `SO2`, `CO`) via `X-API-Key`.
   - **NASA FIRMS** (`/api/area/csv`): VIIRS active fire locations, acquisition timestamps, and Fire Radiative Power (`FRP`) across Punjab, Haryana, West UP, and NCR (`73.5,28.0,77.6,32.5`).
   - **API-Light Caching**: Responses are cached in SQLite (`data/skywatch.db`) with configurable TTLs, exponential backoff retries, HTTP `429` `Retry-After` handling, and stale-cache fallback on upstream outages. Dashboard views and forecast generation never trigger redundant API calls.

2. **Stage 2 — Data Processing (`backend/data/processing/pipeline.py`)**
   - Converts timestamps internally to **UTC** and formats outputs for display in **IST (`Asia/Kolkata`)**.
   - Standardizes units (`ppb`/`ppm`/`mg/m³` → `µg/m³` for particulates and gases; `mg/m³` for `CO`).
   - Rejects out-of-range sensor readings into `NaN` with quality flags (`*_qc`, `*_is_missing`) — **missing pollutant values are never silently replaced with `0`**.
   - Persists aligned hourly datasets in **Apache Parquet** via `pyarrow` (`data/processed/`).

3. **Stage 3 — Emissions & Initialization (`backend/emissions/`)**
   - **Urban Baseline (`urban.py`)**: Configurable diurnal sector priors (traffic, industrial, residential/road dust) with explicit provenance and `±30%` uncertainty metadata.
   - **External Fire Forcing (`external.py`)**: Computes Haversine distance, plume bearing, wind alignment, and wind-speed transport lag from NASA FIRMS FRP detections (`E_external(t)`). Fire detections are treated as upwind emission forcing proxies, not direct concentration readings.
   - Combined forcing: $E(t) = E_{\text{urban}}(t) + E_{\text{external}}(t)$.

4. **Stage 4 — Coupled Atmospheric Physics Engine (`backend/physics/`)**
   - **Module A (`transport.py`)**: Advection–diffusion–reaction equation with CFL/Fourier-checked 2D upwind + diffusion substepping.
   - **Module B (`inversion.py`)**: Vertical temperature inversion strength $S_{\text{inv}} = T(z_2) - T(z_1)$, inversion layer depth, base/top altitude, Bulk Richardson number, and ventilation index. Marks inversion as `unavailable` when vertical profiles are missing (never presents soil-vs-2m temperature as a true inversion).
   - **Module C (`aerosol_feedback.py`)**: Parameterized two-way aerosol–radiation–PBL feedback loop (`[PM2.5, PM10]` → radiative attenuation $Q_{\text{rad}}$ → temperature & PBL compression → modified mixing & dispersion).
   - **Module D (`chemistry.py`)**: Reduced-order temperature-dependent `NO2`–`O3` Leighton photostationary cycle, RH-mediated secondary fine aerosol enhancement, dry deposition (with faster coarse `PM10` settling), and wet precipitation washout.

5. **Stage 5 — Local PINN Correction Engine (`backend/pinn/`)**
   - Extends `AtmosphericAttractorODE` and `ResidualDivergencePINN` (reused from the Greater Noida `Agentic-PINN-Atmospheric-Model` prototype) to 4 independent species `[PM2.5, PM10, NO2, O3]` with RK4 integration and `PM10 >= PM2.5` enforcement.
   - **Offline Training (`backend/pinn/train.py`)**: Two-phase training (ODE Attractor fit → Residual PINN with masked trajectory data loss + collocation physics derivative loss + closure regularization) on temporally split historical Parquet data, reporting Physics-Only vs. Hybrid MAE/RMSE and saving checkpoints to `data/models/`.

6. **Stage 6 — Regional Grid & 72-Hour Forecast Generator (`backend/forecasting/`)**
   - Configurable Delhi-NCR spatial grid (`5×5` default) tracking hourly cell-to-cell pollutant movement and plume centroid trajectories.
   - 21-member batched Monte Carlo boundary perturbation ensemble producing `P10`–`P90` uncertainty intervals.

7. **Stage 7 — FastAPI Backend & Next.js Dashboard (`backend/`, `frontend/`)**
   - REST API under `/api/*` (`backend/main.py`) and interactive dark-navy/cyan Next.js dashboard with Plotly & Leaflet (`frontend/`).

---

## Configuration (`.env`)

Root `.env` ships with three blank API variables:

```env
OPEN_METEO_API_KEY=
OPENAQ_API_KEY=
NASA_FIRMS_MAP_KEY=
```

- **Open-Meteo**: Works out of the box with a blank key using public endpoints.
- **OpenAQ & NASA FIRMS**: Required only for live station observations and satellite fire detections. When blank, the system reports clear configuration messages in `/api/data/status` and the dashboard without failing or fabricating measurements.

---

## Setup & Execution

### 1. Backend Setup
```powershell
cd C:\Users\kajay\OneDrive\Desktop\SkyWatch
python -m pip install -r backend/requirements.txt
```

### 2. Offline PINN Training & Validation (Optional / Recommended Before First Run)
```powershell
python -m backend.pinn.train
```
This processes `data/raw/gnoida_6978_coupled_master.parquet` into `data/processed/historical_gnoida_6978.parquet`, trains the coupled ODE + Residual PINN offline, logs Physics-Only vs. Hybrid MAE/RMSE on the held-out 72-hour split, and saves `data/models/bigchunk_pinn_v2.pt`.

### 3. Start FastAPI Backend
```powershell
python run.py --host 0.0.0.0 --port 8000
```
API docs available at `http://localhost:8000/docs`.

### 4. Start Next.js Dashboard
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000`.

### 5. Run Automated Tests
```powershell
python -m pytest backend/tests/ -v
```

---

## Key Backend Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Runtime, PyTorch, grid, and credential readiness |
| `GET` | `/api/data/status` | Cache timestamps, source status, and Parquet availability |
| `POST` | `/api/data/refresh` | Explicitly refresh external Open-Meteo, OpenAQ, and FIRMS feeds |
| `POST` | `/api/forecast/generate` | Generate 72-hour hybrid forecast (uses cached data by default) |
| `GET` | `/api/forecast/latest` | Retrieve latest persisted forecast from SQLite (zero API calls) |
| `GET` | `/api/forecast/history` | List previous persisted forecast runs |
| `GET` | `/api/diagnostics/inversion` | 72-hour vertical inversion & aerosol-PBL feedback timeline |
| `GET` | `/api/diagnostics/emissions` | Urban baseline vs. FIRMS external forcing attribution |
| `GET` | `/api/diagnostics/dispersion` | Regional grid GeoJSON snapshots & plume trajectories |
| `GET` | `/api/model/status` | Offline PINN checkpoint status & validation MAE/RMSE |
| `POST` | `/api/model/train` | Trigger offline training and reload checkpoint |
| `POST` | `/api/simulate` | Run counterfactual policy/wind/rain What-If scenario on cached data |
