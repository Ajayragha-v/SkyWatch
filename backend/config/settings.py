"""Centralized configuration for SkyWatch.

Loads environment variables from the root `.env` file via `python-dotenv`
without ever exposing or logging credentials.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root: .../SkyWatch
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ENV_PATH = ROOT_DIR / ".env"

# Load root .env into process environment without overriding explicit env vars
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH, override=False)


MONITORED_NCR_STATIONS: List[Dict[str, Any]] = [
    {"id": "delhi-cen", "name": "Delhi Central (Connaught Place)", "latitude": 28.6315, "longitude": 77.2167},
    {"id": "anand-vihar", "name": "Anand Vihar (East Delhi)", "latitude": 28.6469, "longitude": 77.3160},
    {"id": "punjabi-bagh", "name": "Punjabi Bagh (West Delhi)", "latitude": 28.6683, "longitude": 77.1167},
    {"id": "jahangirpuri", "name": "Jahangirpuri (North Delhi)", "latitude": 28.7259, "longitude": 77.1650},
    {"id": "okhla", "name": "Okhla Phase-2 (South Delhi)", "latitude": 28.5308, "longitude": 77.2713},
    {"id": "noida-sec62", "name": "Noida Sector 62", "latitude": 28.6258, "longitude": 77.3649},
    {"id": "gnoida-6978", "name": "Knowledge Park III, Greater Noida (CPCB 6978)", "latitude": 28.47272, "longitude": 77.48200},
    {"id": "ghaziabad-vas", "name": "Ghaziabad (Vasundhara)", "latitude": 28.6603, "longitude": 77.3573},
    {"id": "gurugram-cyber", "name": "Gurugram (Cyber City)", "latitude": 28.4950, "longitude": 77.0895},
    {"id": "faridabad-sec16", "name": "Faridabad Sector 16A", "latitude": 28.4111, "longitude": 77.3178},
    {"id": "narela-border", "name": "Narela / Sonipat Border", "latitude": 28.8500, "longitude": 77.0500},
]


class Settings(BaseSettings):
    """Application settings loaded from root `.env` and environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_PATH),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application Metadata
    PROJECT_NAME: str = "SkyWatch"
    VERSION: str = "2.0.0"
    DESCRIPTION: str = (
        "Hybrid Physics-Informed Atmospheric Forecasting System for Delhi-NCR "
        "(SIH26082: Coupled Weather-Pollution Dynamics + Residual PINN)"
    )
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False
    CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    @field_validator("DEBUG", mode="before")
    @classmethod
    def _parse_debug(cls, value: Any) -> bool:
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes", "debug", "dev", "development"}
        return bool(value)

    @model_validator(mode="after")
    def _validate_cors_policy(self) -> "Settings":
        self.CORS_ORIGINS = [origin.strip().rstrip("/") for origin in self.CORS_ORIGINS if origin.strip()]
        if not self.DEBUG and "*" in self.CORS_ORIGINS:
            raise ValueError("CORS_ORIGINS cannot contain '*' when DEBUG is false.")
        return self

    # API Credentials (all blank by default in .env; never fabricated or logged)
    OPEN_METEO_API_KEY: str = ""
    OPENAQ_API_KEY: str = ""
    NASA_FIRMS_MAP_KEY: str = ""

    # External API Base Endpoints
    OPEN_METEO_FORECAST_URL: str = "https://api.open-meteo.com/v1/forecast"
    OPEN_METEO_CUSTOMER_FORECAST_URL: str = "https://customer-api.open-meteo.com/v1/forecast"
    OPEN_METEO_ARCHIVE_URL: str = "https://archive-api.open-meteo.com/v1/archive"
    OPEN_METEO_CUSTOMER_ARCHIVE_URL: str = "https://customer-api.open-meteo.com/v1/archive"
    OPENAQ_BASE_URL: str = "https://api.openaq.org/v3"
    NASA_FIRMS_BASE_URL: str = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"

    # API HTTP Resilience & Caching TTLs (seconds)
    API_TIMEOUT_SECONDS: float = 15.0
    API_MAX_RETRIES: int = 3
    API_BACKOFF_BASE_SECONDS: float = 0.75
    WEATHER_CACHE_TTL_SECONDS: int = 3600
    POLLUTION_CACHE_TTL_SECONDS: int = 1800
    FIRES_CACHE_TTL_SECONDS: int = 3600

    # Local Storage Paths
    DATA_DIR: Path = ROOT_DIR / "data"
    RAW_DATA_DIR: Path = ROOT_DIR / "data" / "raw"
    PROCESSED_DATA_DIR: Path = ROOT_DIR / "data" / "processed"
    MODELS_DIR: Path = ROOT_DIR / "data" / "models"
    SQLITE_DB_PATH: Path = ROOT_DIR / "data" / "skywatch.db"

    # Delhi-NCR Domain & Regional Grid Configuration
    DEFAULT_LATITUDE: float = 28.6139
    DEFAULT_LONGITUDE: float = 77.2090
    DEFAULT_CITY: str = "Delhi-NCR"
    NCR_MIN_LAT: float = 28.20
    NCR_MAX_LAT: float = 28.95
    NCR_MIN_LON: float = 76.80
    NCR_MAX_LON: float = 77.60
    GRID_ROWS: int = 5
    GRID_COLS: int = 5
    UPWIND_FIRMS_BBOX: str = "73.5,28.0,77.6,32.5"  # Punjab, Haryana, West UP, NCR

    # Physics & PINN Configuration
    FORECAST_HORIZON_HOURS: int = 72
    ENSEMBLE_MEMBERS: int = 21
    INVERSION_VENTILATION_THRESHOLD: float = 2000.0
    STUBBLE_NW_BEARING_MIN: float = 280.0
    STUBBLE_NW_BEARING_MAX: float = 340.0
    PINN_HIDDEN_DIM: int = 64
    PINN_DEFAULT_CHECKPOINT: str = "bigchunk_pinn_v2.pt"

    def ensure_directories(self) -> None:
        """Create required local storage directories if missing."""
        for directory in (
            self.DATA_DIR,
            self.RAW_DATA_DIR,
            self.PROCESSED_DATA_DIR,
            self.MODELS_DIR,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def credential_status(self) -> Dict[str, Dict[str, Any]]:
        """Return non-secret configuration flags for each external data provider."""
        return {
            "open_meteo": {
                "configured": True,  # Public endpoints work without an API key
                "api_key_present": bool(self.OPEN_METEO_API_KEY.strip()),
                "key_required": False,
                "message": (
                    "Using authenticated Open-Meteo endpoint."
                    if self.OPEN_METEO_API_KEY.strip()
                    else "Using public Open-Meteo endpoint (API key optional)."
                ),
            },
            "openaq": {
                "configured": bool(self.OPENAQ_API_KEY.strip()),
                "api_key_present": bool(self.OPENAQ_API_KEY.strip()),
                "key_required": True,
                "message": (
                    "OPENAQ_API_KEY configured."
                    if self.OPENAQ_API_KEY.strip()
                    else "OPENAQ_API_KEY is blank in .env. Set OPENAQ_API_KEY to fetch live ground station measurements."
                ),
            },
            "nasa_firms": {
                "configured": bool(self.NASA_FIRMS_MAP_KEY.strip()),
                "api_key_present": bool(self.NASA_FIRMS_MAP_KEY.strip()),
                "key_required": True,
                "message": (
                    "NASA_FIRMS_MAP_KEY configured."
                    if self.NASA_FIRMS_MAP_KEY.strip()
                    else "NASA_FIRMS_MAP_KEY is blank in .env. Set NASA_FIRMS_MAP_KEY to fetch live VIIRS fire detections."
                ),
            },
        }

    def redact_secrets(self, text: str) -> str:
        """Mask any configured credentials before writing strings to logs or responses."""
        redacted = text
        for secret in (
            self.OPEN_METEO_API_KEY.strip(),
            self.OPENAQ_API_KEY.strip(),
            self.NASA_FIRMS_MAP_KEY.strip(),
        ):
            if secret:
                redacted = redacted.replace(secret, "***REDACTED***")
        return redacted


settings = Settings()
settings.ensure_directories()
