"""Open-Meteo weather and vertical atmospheric profile collector."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from backend.config.settings import settings
from backend.data.collectors.base import APIClientError, ResilientHTTPClient
from backend.data.storage.sqlite_store import SQLiteStore, get_sqlite_store

logger = logging.getLogger("bigchunk.collectors.open_meteo")

OPEN_METEO_HOURLY_VARS: List[str] = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "surface_pressure",
    "cloud_cover",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "boundary_layer_height",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_speed_100m",
    "wind_direction_100m",
    "temperature_1000hPa",
    "temperature_975hPa",
    "temperature_950hPa",
    "temperature_925hPa",
    "temperature_900hPa",
    "temperature_850hPa",
    "geopotential_height_1000hPa",
    "geopotential_height_975hPa",
    "geopotential_height_950hPa",
    "geopotential_height_925hPa",
    "geopotential_height_900hPa",
    "geopotential_height_850hPa",
]


class OpenMeteoCollector:
    """Fetches meteorological forecasts and vertical temperature levels from Open-Meteo with local caching."""

    SOURCE_NAME = "open_meteo"

    def __init__(
        self,
        store: Optional[SQLiteStore] = None,
        http_client: Optional[ResilientHTTPClient] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.store = store or get_sqlite_store()
        self.http = http_client or ResilientHTTPClient()
        raw_key = (api_key if api_key is not None else settings.OPEN_METEO_API_KEY).strip()
        self.api_key = self._extract_api_key(raw_key)

    @staticmethod
    def _extract_api_key(raw_value: str) -> str:
        """Accept either a plain Open-Meteo API key or extract `apikey` if user pasted a full URL."""
        if not raw_value:
            return ""
        if raw_value.startswith("http"):
            parsed = urlparse(raw_value)
            qs = parse_qs(parsed.query)
            return str(qs.get("apikey", [""])[0]).strip()
        return raw_value

    def _forecast_endpoint(self) -> str:
        if self.api_key:
            return settings.OPEN_METEO_CUSTOMER_FORECAST_URL
        return settings.OPEN_METEO_FORECAST_URL

    @staticmethod
    def _validate_single_payload(payload: Dict[str, Any]) -> None:
        if not isinstance(payload, dict) or "hourly" not in payload or "time" not in payload["hourly"]:
            raise ValueError("Invalid Open-Meteo response: missing 'hourly.time' fields.")

    async def fetch_forecast(
        self,
        latitude: float,
        longitude: float,
        forecast_days: int = 4,
        past_days: int = 2,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """Fetch hourly forecast + recent past days for a single coordinate, returning cached data unless refresh is needed."""
        cache_key = f"open_meteo:v2:point:{latitude:.4f}:{longitude:.4f}:{past_days}:{forecast_days}"
        if not force_refresh:
            cached = self.store.get_cache(cache_key, allow_stale=False)
            if cached is not None:
                return {
                    **cached["payload"],
                    "_meta": {
                        "source": self.SOURCE_NAME,
                        "status": "ok",
                        "from_cache": True,
                        "stale_fallback": False,
                        "fetched_at_utc": cached["fetched_at_utc"],
                    },
                }

        url = self._forecast_endpoint()
        params: Dict[str, Any] = {
            "latitude": round(latitude, 5),
            "longitude": round(longitude, 5),
            "hourly": ",".join(OPEN_METEO_HOURLY_VARS),
            "past_days": past_days,
            "forecast_days": forecast_days,
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        }
        if self.api_key:
            params["apikey"] = self.api_key

        try:
            payload = await self.http.get(url, params=params, expect_json=True)
            self._validate_single_payload(payload)
            fetched_at = self.store.set_cache(
                cache_key=cache_key,
                source=self.SOURCE_NAME,
                payload=payload,
                ttl_seconds=settings.WEATHER_CACHE_TTL_SECONDS,
                status="ok",
                message="Fetched from Open-Meteo",
            )
            self.store.record_source_status(
                source=self.SOURCE_NAME,
                configured=True,
                status="ok",
                message="Open-Meteo weather & vertical profile forecast cached.",
                record_count=len(payload["hourly"]["time"]),
                success=True,
            )
            return {
                **payload,
                "_meta": {
                    "source": self.SOURCE_NAME,
                    "status": "ok",
                    "from_cache": False,
                    "stale_fallback": False,
                    "fetched_at_utc": fetched_at,
                },
            }
        except (APIClientError, ValueError, KeyError) as exc:
            err_msg = settings.redact_secrets(str(exc))
            logger.warning("Open-Meteo fetch failed: %s", err_msg)
            stale = self.store.get_cache(cache_key, allow_stale=True)
            if stale is not None:
                self.store.record_source_status(
                    source=self.SOURCE_NAME,
                    configured=True,
                    status="degraded_cached",
                    message=f"Using stale cached weather after upstream error: {err_msg}",
                    record_count=len(stale["payload"].get("hourly", {}).get("time", [])),
                    success=False,
                )
                return {
                    **stale["payload"],
                    "_meta": {
                        "source": self.SOURCE_NAME,
                        "status": "degraded_cached",
                        "from_cache": True,
                        "stale_fallback": True,
                        "fetched_at_utc": stale["fetched_at_utc"],
                        "warning": err_msg,
                    },
                }

            self.store.record_source_status(
                source=self.SOURCE_NAME,
                configured=True,
                status="unavailable",
                message=f"Open-Meteo unavailable and no cached weather exists: {err_msg}",
                record_count=0,
                success=False,
            )
            return {
                "latitude": latitude,
                "longitude": longitude,
                "hourly": {},
                "_meta": {
                    "source": self.SOURCE_NAME,
                    "status": "unavailable",
                    "from_cache": False,
                    "stale_fallback": False,
                    "error": err_msg,
                },
            }

    async def fetch_grid_weather(
        self,
        coordinates: List[Tuple[float, float]],
        forecast_days: int = 4,
        past_days: int = 2,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """Fetch hourly weather for an entire spatial grid in ONE Open-Meteo batch API request."""
        if not coordinates:
            return {"locations": [], "_meta": {"source": self.SOURCE_NAME, "status": "empty"}}

        coord_sig = f"{len(coordinates)}:{coordinates[0][0]:.3f},{coordinates[0][1]:.3f}:{coordinates[-1][0]:.3f},{coordinates[-1][1]:.3f}"
        cache_key = f"open_meteo:v2:grid:{coord_sig}:{past_days}:{forecast_days}"

        if not force_refresh:
            cached = self.store.get_cache(cache_key, allow_stale=False)
            if cached is not None:
                return {
                    "locations": cached["payload"],
                    "_meta": {
                        "source": self.SOURCE_NAME,
                        "status": "ok",
                        "from_cache": True,
                        "stale_fallback": False,
                        "fetched_at_utc": cached["fetched_at_utc"],
                    },
                }

        url = self._forecast_endpoint()
        params: Dict[str, Any] = {
            "latitude": ",".join(f"{lat:.4f}" for lat, _ in coordinates),
            "longitude": ",".join(f"{lon:.4f}" for _, lon in coordinates),
            "hourly": ",".join(OPEN_METEO_HOURLY_VARS),
            "past_days": past_days,
            "forecast_days": forecast_days,
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        }
        if self.api_key:
            params["apikey"] = self.api_key

        try:
            raw = await self.http.get(url, params=params, expect_json=True)
            locations = raw if isinstance(raw, list) else [raw]
            for item in locations:
                self._validate_single_payload(item)
            fetched_at = self.store.set_cache(
                cache_key=cache_key,
                source=self.SOURCE_NAME,
                payload=locations,
                ttl_seconds=settings.WEATHER_CACHE_TTL_SECONDS,
                status="ok",
                message=f"Batch fetched {len(locations)} grid points",
            )
            self.store.record_source_status(
                source=self.SOURCE_NAME,
                configured=True,
                status="ok",
                message=f"Open-Meteo batch grid weather cached ({len(locations)} cells).",
                record_count=len(locations) * len(locations[0]["hourly"]["time"]),
                success=True,
            )
            return {
                "locations": locations,
                "_meta": {
                    "source": self.SOURCE_NAME,
                    "status": "ok",
                    "from_cache": False,
                    "stale_fallback": False,
                    "fetched_at_utc": fetched_at,
                },
            }
        except (APIClientError, ValueError, KeyError) as exc:
            err_msg = settings.redact_secrets(str(exc))
            logger.warning("Open-Meteo grid fetch failed: %s", err_msg)
            stale = self.store.get_cache(cache_key, allow_stale=True)
            if stale is not None:
                return {
                    "locations": stale["payload"],
                    "_meta": {
                        "source": self.SOURCE_NAME,
                        "status": "degraded_cached",
                        "from_cache": True,
                        "stale_fallback": True,
                        "fetched_at_utc": stale["fetched_at_utc"],
                        "warning": err_msg,
                    },
                }
            return {
                "locations": [],
                "_meta": {
                    "source": self.SOURCE_NAME,
                    "status": "unavailable",
                    "from_cache": False,
                    "stale_fallback": False,
                    "error": err_msg,
                },
            }
