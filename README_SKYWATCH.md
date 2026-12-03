# SKYWATCH

## 72-Hour Air Pollution--Weather Coupled Forecasting System for Delhi-NCR

**Smart India Hackathon 2026 \| Problem Statement: SIH26082**\
**Tagline:** *See the Atmosphere. Predict the Change.*

SKYWATCH is a prototype atmospheric forecasting platform designed to
explore the interaction between weather conditions and air pollution
across the Delhi-NCR region. It combines external weather and
air-quality data, satellite fire detections, a reduced-order atmospheric
physics model, and a locally trained Physics-Informed Neural Network
(PINN) correction model.

The system is designed to generate hourly forecasts for **PM2.5, PM10,
NO2 and O3** over a 72-hour horizon, alongside atmospheric diagnostics
such as temperature inversion indicators, boundary-layer conditions,
emissions estimates and regional pollutant dispersion.

> **Project status and scientific scope:** SKYWATCH is a reduced-order
> prototype, not a full 3D numerical weather-chemistry model such as
> WRF-Chem. Its outputs depend on data availability, parameterized
> emissions and simplified atmospheric processes. Validation results in
> this repository are limited to the dataset and evaluation period
> described below; they should not be interpreted as proof of
> operational accuracy across all of Delhi-NCR or all seasons.

------------------------------------------------------------------------

## Table of Contents

1.  [Planning and Problem
    Identification](#1-planning-and-problem-identification)
2.  [Project Objectives and Scope](#2-project-objectives-and-scope)
3.  [System Design and Architecture](#3-system-design-and-architecture)
4.  [Development and Technology
    Stack](#4-development-and-technology-stack)
5.  [Implementation](#5-implementation)
6.  [Installation and Execution](#6-installation-and-execution)
7.  [API Reference](#7-api-reference)
8.  [Testing and Verification](#8-testing-and-verification)
9.  [Results](#9-results)
10. [Limitations](#10-limitations)
11. [Conclusion](#11-conclusion)
12. [Future Work](#12-future-work)
13. [Project Structure](#13-project-structure)
14. [Data Sources and
    Acknowledgements](#14-data-sources-and-acknowledgements)

------------------------------------------------------------------------

## 1. Planning and Problem Identification

### 1.1 Problem Statement

Delhi-NCR experiences severe air-quality episodes, particularly during
periods when unfavourable meteorological conditions coincide with high
pollutant emissions. Pollution levels are influenced not only by the
amount of emissions but also by wind speed and direction, atmospheric
mixing, precipitation, boundary-layer height and temperature inversions.

A temperature inversion occurs when air temperature increases with
altitude over a vertical layer. This can suppress vertical mixing and
contribute to the accumulation of pollutants near the surface. External
emission sources, including crop-residue fires, can also influence
regional air quality depending on their location and the prevailing wind
field.

A forecasting system for this problem therefore needs to consider the
interaction between atmospheric conditions and pollutant behaviour
rather than relying only on historical AQI values.

### 1.2 Identified Challenges

-   Weather conditions influence pollutant transport, dilution and
    removal.
-   Temperature inversions and a shallow planetary boundary layer can
    limit atmospheric mixing.
-   Regional fires can act as external emission sources.
-   Ground monitoring observations may be sparse or incomplete.
-   A fully coupled, high-resolution atmospheric chemistry model can be
    computationally demanding for a student-scale implementation.
-   A forecasting model must distinguish measured observations, model
    estimates and missing data.

### 1.3 Proposed Approach

SKYWATCH uses a hybrid approach:

1.  Collect weather, air-quality and active-fire information from
    external data providers.
2.  Clean, align and quality-check the observations.
3.  Estimate urban and external emission forcing and initialize the
    atmospheric state.
4.  Generate a baseline using a reduced-order atmospheric physics
    engine.
5.  Apply a locally trained PINN to learn residual corrections to the
    physics baseline.
6.  Generate regional forecast outputs and uncertainty intervals.
7.  Present forecasts and diagnostics through a web dashboard and REST
    API.

------------------------------------------------------------------------

## 2. Project Objectives and Scope

### 2.1 Objectives

-   Develop a 72-hour forecasting workflow for selected air pollutants.
-   Combine meteorological information with ground-level pollution
    observations.
-   Incorporate satellite fire detections as potential external emission
    forcing.
-   Estimate temperature inversion strength when suitable vertical
    temperature data are available.
-   Represent pollutant transport and selected atmospheric feedback
    processes.
-   Evaluate whether a PINN residual correction improves the
    physics-only baseline on held-out historical data.
-   Display forecast and diagnostic information through an interactive
    dashboard.

### 2.2 Forecast Variables

  Variable   Description
  ---------- ------------------------------------
  PM2.5      Fine particulate matter
  PM10       Coarse and fine particulate matter
  NO2        Nitrogen dioxide
  O3         Ground-level ozone

Additional meteorological and diagnostic variables include temperature,
relative humidity, wind speed and direction, precipitation, shortwave
radiation, boundary-layer height, inversion indicators and plume
movement.

### 2.3 Geographic Scope

The primary target region is Delhi-NCR. The regional forecasting
component uses a configurable horizontal grid, with a default
configuration of 5 × 5 cells. This is a simplified regional
representation and does not resolve full three-dimensional atmospheric
structure.

------------------------------------------------------------------------

## 3. System Design and Architecture

SKYWATCH is organized into seven stages.

### Stage 1 --- Data Acquisition

The data collection layer uses three external sources:

-   **Open-Meteo:** Weather forecasts and atmospheric variables,
    including temperature, humidity, wind, precipitation, radiation,
    boundary-layer height and available pressure-level data.
-   **OpenAQ:** Ground monitoring observations for air pollutants,
    subject to API access, station coverage and data availability.
-   **NASA FIRMS:** Satellite active-fire detections, acquisition time,
    location and Fire Radiative Power (FRP).

The collectors use caching and retry handling to reduce repeated
requests and improve resilience to temporary upstream service failures.

### Stage 2 --- Data Processing

The processing pipeline:

-   Aligns source observations to an hourly timeline.
-   Normalizes timestamps internally to UTC and formats displayed times
    for India Standard Time (IST).
-   Converts supported measurement units to a consistent representation.
-   Identifies invalid or out-of-range observations.
-   Preserves missing measurements as missing values rather than
    silently replacing them with zero.
-   Stores processed historical data in Parquet format.

### Stage 3 --- Emissions and Atmospheric Initialization

**Urban emissions:** Configurable sector-based priors represent broad
traffic, industrial, residential and road-dust contributions. These are
model inputs, not direct measurements of emissions from individual
facilities.

**External fire forcing:** FIRMS detections are processed using
location, distance, wind alignment and estimated transport lag. Fire
detections are treated as potential upwind emission forcing, not as
direct measurements of ground-level PM2.5.

The combined forcing is represented conceptually as:

\[ E\_{`\mathrm{total}`{=tex}}(t) = E\_{`\mathrm{urban}`{=tex}}(t) +
E\_{`\mathrm{external}`{=tex}}(t) \]

The initial atmospheric state is assembled from available observations
and configured model inputs. The system must report when it relies on
estimates or fallback values.

### Stage 4 --- Reduced-Order Coupled Atmospheric Physics

The physics layer contains four principal components:

1.  **Pollutant transport:** A reduced-order
    advection--diffusion--reaction formulation represents horizontal
    transport, diffusion, emissions and removal.
2.  **Temperature inversion diagnostics:** Where vertical temperature
    profiles are available, inversion strength is calculated as:

\[ S\_{`\mathrm{inv}`{=tex}} = T(z_2) - T(z_1), `\quad `{=tex}z_2 \> z_1
\]

A positive value indicates that the higher level is warmer than the
lower level over the selected layer. If suitable vertical profile data
are unavailable, inversion strength should be reported as unavailable
rather than inferred from surface temperature alone. 3.
**Aerosol--radiation--PBL feedback:** A parameterized feedback component
represents how particulate loading can influence radiative conditions
and boundary-layer development, which in turn affects pollutant mixing
and dispersion. 4. **Simplified chemistry and removal:** Reduced-order
processes represent selected NO2--O3 interactions, humidity-related
aerosol effects, deposition and precipitation washout.

These components are approximations intended for a computationally
manageable prototype. They are not a substitute for a full atmospheric
chemistry and transport model.

### Stage 5 --- Physics-Informed Neural Network Correction

The hybrid model combines a physics-based baseline with a learned
residual correction:

\[ `\text{Hybrid Forecast}`{=tex} = `\text{Physics Baseline}`{=tex} +
`\text{PINN Residual}`{=tex} \]

The PINN is trained offline using historical data and physics-related
constraints. The repository includes a two-phase training workflow and a
saved model checkpoint. Forecast inference loads the trained model
rather than requiring retraining for every forecast.

The implementation tracks four pollutant variables: PM2.5, PM10, NO2 and
O3. Model performance must be assessed against a held-out temporal
dataset and compared with the physics-only baseline.

### Stage 6 --- Regional Grid and Forecast Generation

The forecasting layer:

-   Initializes the regional grid from available atmospheric
    information.
-   Advances pollutant fields over hourly time steps.
-   Tracks regional pollutant movement and plume-centroid trajectories.
-   Produces forecast outputs for the selected pollutants.
-   Uses a 21-member boundary-perturbation ensemble to estimate P10--P90
    uncertainty intervals.

Forecast timestamps must be future timestamps. If the required future
input data are unavailable, the system should report an incomplete
forecast rather than treating historical timestamps as future
predictions.

### Stage 7 --- API and Dashboard

The backend is built with FastAPI and exposes endpoints for data status,
forecast generation, diagnostics, model status and scenario simulation.

The frontend is built with Next.js and includes visual components for:

-   System overview and data status.
-   72-hour pollutant forecasts.
-   Atmospheric and inversion diagnostics.
-   Regional dispersion visualization.
-   Emission and fire information.
-   Model status and validation information.
-   What-if scenario exploration.

------------------------------------------------------------------------

## 4. Development and Technology Stack

  -----------------------------------------------------------------------
  Component               Technology              Purpose
  ----------------------- ----------------------- -----------------------
  Backend language        Python                  Data processing and
                                                  modelling

  API framework           FastAPI                 REST API

  Data validation         Pydantic                Request and response
                                                  schemas

  Numerical computing     NumPy, SciPy            Numerical operations
                                                  and physics
                                                  calculations

  Machine learning        PyTorch                 PINN training and
                                                  inference

  Tabular processing      PyArrow / Parquet       Historical and
                                                  processed data storage

  Local database          SQLite                  Cached API responses
                                                  and application data

  Weather data            Open-Meteo              Meteorological inputs

  Air-quality data        OpenAQ                  Ground monitoring
                                                  observations

  Fire data               NASA FIRMS              Active-fire detections

  Frontend                Next.js, React,         Interactive web
                          TypeScript              dashboard

  Charts                  Plotly                  Forecast and diagnostic
                                                  plots

  Maps                    Leaflet                 Regional map
                                                  visualizations

  Testing                 Pytest                  Backend unit and
                                                  integration tests
  -----------------------------------------------------------------------

The system is designed so that the core processing, physics calculations
and PINN inference run locally. External APIs are used to obtain source
data; an external LLM API is not required by the described forecasting
architecture.

------------------------------------------------------------------------

## 5. Implementation

### 5.1 Backend

The backend contains separate modules for:

-   API routes and request schemas.
-   Configuration and environment settings.
-   External data collectors.
-   Data processing and storage.
-   Urban and external emission estimation.
-   Atmospheric physics.
-   PINN training and inference.
-   Regional forecasting and uncertainty estimation.

### 5.2 Frontend

The Next.js application communicates with the FastAPI backend. It
presents forecast timelines, regional maps and atmospheric diagnostics.
Values displayed as forecasts or observations should be sourced from
backend responses and should retain their data-status information.

### 5.3 Configuration and API Keys

Create a local `.env` file in the project root using `.env.example` as a
template.

Example:

``` env
OPEN_METEO_API_KEY=
OPENAQ_API_KEY=
NASA_FIRMS_MAP_KEY=
```

Open-Meteo's public forecast endpoint can be used without a key, subject
to its service terms and usage limits. OpenAQ and NASA FIRMS credentials
should be configured according to the current access requirements of
those services.

**Security requirements:**

-   Never commit `.env` to version control.
-   Never include populated credentials in a shared ZIP or public
    repository.
-   Keep API keys on the backend; do not expose them in frontend code.
-   If a credential has been distributed accidentally, rotate or revoke
    it.

------------------------------------------------------------------------

## 6. Installation and Execution

### 6.1 Prerequisites

-   Python 3.10 or a compatible version supported by the installed
    dependencies.
-   Node.js and npm.
-   Internet access for external data collection.
-   A compatible PyTorch installation.
-   API credentials for data providers that require them.

### 6.2 Clone the Repository

``` bash
git clone <YOUR_REPOSITORY_URL>
cd SkyWatch
```

Replace `<YOUR_REPOSITORY_URL>` with the actual repository URL.

### 6.3 Configure Environment

Copy `.env.example` to `.env` and add the credentials available to you.

On Windows PowerShell:

``` powershell
Copy-Item .env.example .env
```

On macOS or Linux:

``` bash
cp .env.example .env
```

### 6.4 Install Backend Dependencies

``` bash
python -m pip install -r backend/requirements.txt
```

### 6.5 Optional: Train the PINN

The repository includes an offline training workflow:

``` bash
python -m backend.pinn.train
```

Training uses the historical dataset available in `data/raw/` and writes
model artifacts under `data/models/`. Review the training output and
model status before relying on a checkpoint.

### 6.6 Start the Backend

From the project root:

``` bash
python run.py --host 127.0.0.1 --port 8000
```

The API documentation is available at:

``` text
http://localhost:8000/docs
```

### 6.7 Start the Frontend

Open a second terminal:

``` bash
cd frontend
npm install
npm run dev
```

Open the dashboard at:

``` text
http://localhost:3000
```

### 6.8 Run Backend Tests

From the project root:

``` bash
python -m pytest backend/tests/ -v
```

------------------------------------------------------------------------

## 7. API Reference

The backend exposes the following application endpoints.

  -------------------------------------------------------------------------------
  Method                  Endpoint                        Purpose
  ----------------------- ------------------------------- -----------------------
  GET                     `/`                             Root project and
                                                          endpoint information

  GET                     `/api/health`                   Backend and runtime
                                                          health

  GET                     `/api/stations`                 Monitoring station
                                                          information

  GET                     `/api/data/status`              Data-source and cache
                                                          status

  POST                    `/api/data/refresh`             Refresh configured
                                                          external data sources

  POST                    `/api/forecast/generate`        Generate a forecast

  GET                     `/api/forecast/latest`          Retrieve the latest
                                                          stored forecast

  GET                     `/api/forecast/history`         Retrieve forecast run
                                                          history

  GET                     `/api/diagnostics/inversion`    Inversion and
                                                          atmospheric diagnostics

  GET                     `/api/diagnostics/emissions`    Urban and external
                                                          emission estimates

  GET                     `/api/diagnostics/dispersion`   Regional dispersion and
                                                          plume information

  GET                     `/api/model/status`             PINN checkpoint and
                                                          model status

  POST                    `/api/model/train`              Trigger model training

  POST                    `/api/simulate`                 Run a configured
                                                          what-if scenario
  -------------------------------------------------------------------------------

For request parameters and response schemas, run the backend and use the
interactive API documentation at `http://localhost:8000/docs`.

------------------------------------------------------------------------

## 8. Testing and Verification

The repository includes automated tests covering the main backend
components.

The validation report currently included in the repository records **15
passing tests** across the following areas:

  -----------------------------------------------------------------------
  Test Area                           Coverage
  ----------------------------------- -----------------------------------
  Data collectors                     Parsing, caching, retry handling
                                      and credential handling

  Processing and emissions            Unit conversions, missing-value
                                      handling, storage and emission
                                      forcing

  Atmospheric physics                 Inversion diagnostics, aerosol
                                      feedback, chemistry and transport

  PINN                                Training, checkpoint handling and
                                      inference constraints

  Forecasting                         Regional grid, forecast generation,
                                      uncertainty and scenario simulation

  API endpoints                       Health, data, forecast, diagnostics
                                      and simulation routes
  -----------------------------------------------------------------------

To reproduce the test results, run:

``` bash
python -m pytest backend/tests/ -v
```

A test result should only be described as successful when it has been
executed in the current environment. Results recorded in a previous
validation report are not a substitute for rerunning the tests after
code changes.

### Verification Checklist

-   [ ] Backend starts without errors.
-   [ ] Frontend builds and starts successfully.
-   [ ] API health endpoint responds.
-   [ ] Data-source status correctly reports available and unavailable
    sources.
-   [ ] Missing observations remain marked as missing.
-   [ ] Forecast timestamps are in the future.
-   [ ] Inversion diagnostics are only reported when suitable vertical
    profile data exist.
-   [ ] PINN status reflects whether a trained checkpoint is available.
-   [ ] Dashboard values are populated from API responses.
-   [ ] No secrets are included in source control or shared archives.

------------------------------------------------------------------------

## 9. Results

### 9.1 Historical PINN Evaluation

The repository's validation report describes an offline experiment using
**1,176 hourly records** from Greater Noida Station 6978, covering 1
October 2026 to 18 November 2026.

The reported temporal split used 1,104 training hours and 72 held-out
validation hours. The following metrics are transcribed from that
report.

  -----------------------------------------------------------------------
  Pollutant     Physics-only    Hybrid PINN   Physics-only    Hybrid PINN
                 MAE (µg/m³)    MAE (µg/m³)   RMSE (µg/m³)   RMSE (µg/m³)
  ----------- -------------- -------------- -------------- --------------
  PM2.5               43.707         32.821         56.547         42.958

  PM10                57.051         42.584         68.425         49.312

  NO2                 50.434         38.067         73.301         57.437

  O3                   6.683          8.283          7.856          9.175
  -----------------------------------------------------------------------

According to the report, the hybrid model reduced held-out MAE for
PM2.5, PM10 and NO2 relative to the physics-only baseline. For O3, the
hybrid model had a higher MAE than the physics-only baseline.

These results are limited to the reported station, dataset, split and
experiment configuration. They do not establish regional or seasonal
generalization.

### 9.2 Reported Integration Checks

The repository validation report also records:

-   A successful Next.js production build.
-   A live Open-Meteo request returning HTTP 200.
-   A 5 × 5 regional grid forecast run.
-   Inversion diagnostics generated from available vertical temperature
    data.
-   Missing OpenAQ and FIRMS credentials reported without fabricating
    observations.

These are results recorded in the repository's validation document.
Re-run the checks in the target deployment environment before making
current operational claims.

------------------------------------------------------------------------

## 10. Limitations

SKYWATCH is a reduced-order prototype and has the following limitations:

1.  **Reduced spatial and vertical representation:** The regional model
    uses a horizontal grid with simplified atmospheric representation.
    It does not resolve full three-dimensional atmospheric dynamics.
2.  **Simplified chemistry:** The model represents selected pollutant
    interactions and removal processes. It does not include a complete
    chemical mechanism with all relevant gas-phase and aerosol species.
3.  **Parameterized aerosol feedback:** Aerosol-radiation and
    boundary-layer effects are approximated rather than calculated using
    a full radiative-transfer model.
4.  **Emission estimates:** Urban emission inputs are sector-based
    priors, not a continuously measured facility-level emissions
    inventory.
5.  **Fire-source uncertainty:** Fire detections and FRP provide
    indicators of potential external emissions; they do not directly
    quantify ground-level concentration contributions.
6.  **Monitoring coverage:** Air-quality observations depend on the
    availability, location and quality of monitoring stations.
7.  **PINN generalization:** The reported held-out evaluation uses a
    limited historical dataset from one Greater Noida station. Wider
    geographic and seasonal validation is required.
8.  **Forecast uncertainty:** Ensemble intervals represent uncertainty
    from the implemented perturbation procedure and do not capture every
    source of real-world atmospheric uncertainty.

------------------------------------------------------------------------

## 11. Conclusion

SKYWATCH presents a hybrid approach to short-term air-pollution
forecasting for Delhi-NCR. It brings together meteorological forecasts,
ground-level air-quality observations and satellite fire detections,
then processes these inputs through a reduced-order atmospheric physics
model and a locally trained PINN correction stage.

The project also emphasizes atmospheric diagnostics, including
temperature inversion indicators, boundary-layer conditions, emission
estimates and regional pollutant movement. Its modular architecture
separates data acquisition, processing, modelling, forecasting and
visualization, making the prototype easier to inspect, test and extend.

The current implementation provides a foundation for further
experimentation. Broader data coverage, stronger scientific validation
and more detailed atmospheric modelling are needed before the system can
be considered an operational forecasting service.

------------------------------------------------------------------------

## 12. Future Work

Potential next steps include:

-   Expand historical training and validation datasets across more
    Delhi-NCR monitoring stations and seasons.
-   Use spatially and temporally separated evaluation to test regional
    generalization.
-   Improve emission inventories using validated traffic, industrial,
    construction and crop-residue-burning datasets.
-   Improve the treatment of vertical atmospheric structure and
    boundary-layer dynamics.
-   Extend pollutant chemistry and aerosol processes using more detailed
    mechanisms.
-   Calibrate uncertainty estimates against observed forecast errors.
-   Add automated data-quality monitoring and clearer provenance for
    every forecast input.
-   Improve missing-data handling and forecast-horizon validation.
-   Benchmark the reduced-order model against established atmospheric
    models and independent observations.
-   Add model versioning, reproducible training configurations and
    experiment tracking.
-   Evaluate performance under real operational conditions before public
    deployment.

------------------------------------------------------------------------

## 13. Project Structure

``` text
SkyWatch/
├── backend/
│   ├── api/
│   │   ├── routes/
│   │   └── schemas/
│   ├── config/
│   ├── data/
│   │   ├── collectors/
│   │   ├── processing/
│   │   └── storage/
│   ├── emissions/
│   ├── forecasting/
│   ├── physics/
│   ├── pinn/
│   ├── tests/
│   ├── main.py
│   └── requirements.txt
├── data/
│   ├── models/
│   ├── processed/
│   └── raw/
├── docs/
│   ├── ARCHITECTURE_AND_LIMITATIONS.md
│   ├── PHASE1_INSPECTION_REPORT.md
│   └── VALIDATION_REPORT.md
├── frontend/
│   ├── app/
│   ├── components/
│   └── package.json
├── .env.example
├── .gitignore
└── run.py
```

Generated files, local databases, model checkpoints and datasets may
vary by distribution. Do not commit credentials or sensitive local
configuration files.

------------------------------------------------------------------------

## 14. Data Sources and Acknowledgements

SKYWATCH uses or is designed to integrate data from the following
providers:

-   [Open-Meteo](https://open-meteo.com/) --- Weather forecast and
    atmospheric data.
-   [OpenAQ](https://openaq.org/) --- Open air-quality observations and
    API services.
-   [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) --- Satellite
    active-fire information.

Use of each provider's data is subject to its current API terms,
attribution requirements, rate limits and availability.

**Developed for:** Smart India Hackathon 2026\
**Problem Statement:** SIH26082 --- Air Pollution-Weather Coupled
Forecasting System (Delhi NCR Focus)\
**Project:** SKYWATCH\
**Tagline:** *See the Atmosphere. Predict the Change.*
