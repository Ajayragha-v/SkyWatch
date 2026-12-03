"""OpenAQ v3 ground air-quality observation collector."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from backend.config.settings import settings
from backend.data.collectors.base import APIClientError, ResilientHTTPClient
from backend.data.storage.sqlite_store import SQLiteStore, get_sqlite_store

logger = logging.getLogger("bigchunk.collectors.openaq")

TARGET_PARAMETERS = {"pm25", "pm10", "no2", "o3", "so2", "co"}


class OpenAQCollector:
    """Collects hourly station observations for PM2.5, PM10, NO2, O3 (plus SO2, CO) from OpenAQ v3."""

    SOURCE_NAME = "openaq"

    def __init__(
        self,
        store: Optional[SQLiteStore] = None,
        http_client: Optional[ResilientHTTPClient] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.store = store or get_sqlite_store()
        self.http = http_client or ResilientHTTPClient()
        self.api_key = (api_key if api_key is not None else settings.OPENAQ_API_KEY).strip()

    @staticmethod
    def _extract_utc_timestamp(item: Dict[str, Any]) -> Optional[str]:
        period = item.get("period") or {}
        dt_to = period.get("datetimeTo") or item.get("datetime") or {}
        if isinstance(dt_to, dict):
            return dt_to.get("utc") or dt_to.get("local")
        if isinstance(dt_to, str):
            return dt_to
        return None

    async def fetch_observations(
        self,
        latitude: float,
        longitude: float,
        radius_m: int = 25000,
        lookback_hours: int = 72,
        max_stations: int = 6,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """Fetch ground pollutant measurements around `(latitude, longitude)` with caching & graceful key handling."""
        cache_key = f"openaq:{latitude:.3f}:{longitude:.3f}:{radius_m}:{lookback_hours}"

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

        if not self.api_key:
            msg = (
                "OPENAQ_API_KEY is not configured in .env. "
                "Add a valid OpenAQ v3 API key in .env to fetch live ground station observations."
            )
            stale = self.store.get_cache(cache_key, allow_stale=True)
            self.store.record_source_status(
                source=self.SOURCE_NAME,
                configured=False,
                status="configuration_required",
                message=msg,
                record_count=len(stale["payload"].get("observations", [])) if stale else 0,
                success=False,
            )
            if stale is not None:
                return {
                    **stale["payload"],
                    "_meta": {
                        "source": self.SOURCE_NAME,
                        "status": "configuration_required_cached",
                        "from_cache": True,
                        "stale_fallback": True,
                        "fetched_at_utc": stale["fetched_at_utc"],
                        "message": msg,
                    },
                }
            return {
                "stations": [],
                "observations": [],
                "_meta": {
                    "source": self.SOURCE_NAME,
                    "status": "configuration_required",
                    "from_cache": False,
                    "stale_fallback": False,
                    "message": msg,
                },
            }

        headers = {"X-API-Key": self.api_key, "Accept": "application/json"}
        now_utc = datetime.now(timezone.utc)
        dt_from = (now_utc - timedelta(hours=lookback_hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
        dt_to = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

        try:
            loc_url = f"{settings.OPENAQ_BASE_URL}/locations"
            loc_payload = await self.http.get(
                loc_url,
                params={
                    "coordinates": f"{latitude:.4f},{longitude:.4f}",
                    "radius": min(max(1000, radius_m), 25000),
                    "limit": max_stations,
                },
                headers=headers,
                expect_json=True,
            )

            raw_locations = loc_payload.get("results", []) if isinstance(loc_payload, dict) else []
            stations: List[Dict[str, Any]] = []
            observations: List[Dict[str, Any]] = []

            for loc in raw_locations[:max_stations]:
                coords = loc.get("coordinates") or {}
                s_lat = coords.get("latitude")
                s_lon = coords.get("longitude")
                loc_id = loc.get("id")
                loc_name = loc.get("name", f"Station {loc_id}")
                stations.append(
                    {
                        "station_id": loc_id,
                        "station_name": loc_name,
                        "latitude": s_lat,
                        "longitude": s_lon,
                        "provider": (loc.get("provider") or {}).get("name"),
                        "is_active": loc.get("isActivelyMonitoring"),
                    }
                )

                for sensor in loc.get("sensors") or []:
                    param = sensor.get("parameter") or {}
                    p_name = str(param.get("name", "")).lower().strip()
                    if p_name not in TARGET_PARAMETERS:
                        continue
                    sensor_id = sensor.get("id")
                    if sensor_id is None:
                        continue

                    hours_url = f"{settings.OPENAQ_BASE_URL}/sensors/{sensor_id}/hours"
                    meas_payload = await self.http.get(
                        hours_url,
                        params={
                            "datetime_from": dt_from,
                            "datetime_to": dt_to,
                            "limit": min(1000, lookback_hours + 24),
                        },
                        headers=headers,
                        expect_json=True,
                    )
                    for row in meas_payload.get("results", []) if isinstance(meas_payload, dict) else []:
                        ts_utc = self._extract_utc_timestamp(row)
                        val = row.get("value")
                        if ts_utc is None or val is None:
                            continue
                        row_param = row.get("parameter") or param
                        observations.append(
                            {
                                "timestamp_utc": ts_utc,
                                "station_id": loc_id,
                                "station_name": loc_name,
                                "latitude": s_lat,
                                "longitude": s_lon,
                                "parameter": p_name,
                                "value": float(val),
                                "units": str(row_param.get("units", param.get("units", "µg/m³"))).strip(),
                                "source": self.SOURCE_NAME,
                            }
                        )

            result_payload = {"stations": stations, "observations": observations}
            fetched_at = self.store.set_cache(
                cache_key=cache_key,
                source=self.SOURCE_NAME,
                payload=result_payload,
                ttl_seconds=settings.POLLUTION_CACHE_TTL_SECONDS,
                status="ok",
                message=f"Fetched {len(observations)} hourly observations from {len(stations)} stations.",
            )
            self.store.record_source_status(
                source=self.SOURCE_NAME,
                configured=True,
                status="ok",
                message=f"Retrieved {len(observations)} observations across {len(stations)} stations.",
                record_count=len(observations),
                success=True,
            )
            return {
                **result_payload,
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
            logger.warning("OpenAQ fetch failed: %s", err_msg)
            stale = self.store.get_cache(cache_key, allow_stale=True)
            if stale is not None:
                self.store.record_source_status(
                    source=self.SOURCE_NAME,
                    configured=True,
                    status="degraded_cached",
                    message=f"Using stale cached OpenAQ observations: {err_msg}",
                    record_count=len(stale["payload"].get("observations", [])),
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
                message=f"OpenAQ unavailable and no cached data exists: {err_msg}",
                record_count=0,
                success=False,
            )
            return {
                "stations": [],
                "observations": [],
                "_meta": {
                    "source": self.SOURCE_NAME,
                    "status": "unavailable",
                    "from_cache": False,
                    "stale_fallback": False,
                    "error": err_msg,
                },
            }
