"""NASA FIRMS active fire detection collector."""

from __future__ import annotations

import csv
import io
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.config.settings import settings
from backend.data.collectors.base import APIClientError, ResilientHTTPClient
from backend.data.storage.sqlite_store import SQLiteStore, get_sqlite_store

logger = logging.getLogger("bigchunk.collectors.nasa_firms")


class NASAFIRMSCollector:
    """Collects active thermal fire anomalies (coordinates, timestamps, FRP) from NASA FIRMS CSV API."""

    SOURCE_NAME = "nasa_firms"

    def __init__(
        self,
        store: Optional[SQLiteStore] = None,
        http_client: Optional[ResilientHTTPClient] = None,
        map_key: Optional[str] = None,
    ) -> None:
        self.store = store or get_sqlite_store()
        self.http = http_client or ResilientHTTPClient()
        self.map_key = (map_key if map_key is not None else settings.NASA_FIRMS_MAP_KEY).strip()

    @staticmethod
    def parse_firms_csv(csv_text: str) -> List[Dict[str, Any]]:
        """Parse NASA FIRMS CSV response into normalized fire detection dictionaries."""
        stripped = (csv_text or "").strip()
        if not stripped:
            return []
        reader = csv.DictReader(io.StringIO(stripped))
        if not reader.fieldnames or "latitude" not in reader.fieldnames:
            return []

        fires: List[Dict[str, Any]] = []
        for row in reader:
            try:
                conf = str(row.get("confidence", "nominal")).strip().lower()
                if conf == "l" or conf == "low":
                    continue
                lat = float(row["latitude"])
                lon = float(row["longitude"])
                frp = float(row.get("frp") or 0.0)
                bright = float(row.get("bright_ti4") or row.get("brightness") or 0.0)
                acq_date = str(row.get("acq_date", "")).strip()
                acq_time = str(row.get("acq_time", "0000")).strip().zfill(4)
                if not acq_date:
                    continue
                acq_dt = datetime.strptime(f"{acq_date} {acq_time}", "%Y-%m-%d %H%M").replace(
                    tzinfo=timezone.utc
                )
                fires.append(
                    {
                        "latitude": lat,
                        "longitude": lon,
                        "frp_mw": max(0.0, frp),
                        "brightness_temp_k": bright,
                        "confidence": conf or "nominal",
                        "satellite": str(row.get("satellite", "VIIRS")).strip(),
                        "acq_timestamp_utc": acq_dt.isoformat(),
                    }
                )
            except (TypeError, ValueError, KeyError):
                continue
        return fires

    async def fetch_active_fires(
        self,
        bbox: Optional[str] = None,
        day_range: int = 2,
        product: str = "VIIRS_SNPP_NRT",
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """Fetch active fire detections within `bbox` over `day_range` days with caching & fallback."""
        bbox_val = bbox or settings.UPWIND_FIRMS_BBOX
        cache_key = f"nasa_firms:{product}:{bbox_val}:{day_range}"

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

        if not self.map_key:
            msg = (
                "NASA_FIRMS_MAP_KEY is not configured in .env. "
                "Add your NASA FIRMS MAP_KEY in .env to fetch live active fire detections."
            )
            stale = self.store.get_cache(cache_key, allow_stale=True)
            self.store.record_source_status(
                source=self.SOURCE_NAME,
                configured=False,
                status="configuration_required",
                message=msg,
                record_count=len(stale["payload"].get("detections", [])) if stale else 0,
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
                "bbox": bbox_val,
                "product": product,
                "detections": [],
                "_meta": {
                    "source": self.SOURCE_NAME,
                    "status": "configuration_required",
                    "from_cache": False,
                    "stale_fallback": False,
                    "message": msg,
                },
            }

        url = f"{settings.NASA_FIRMS_BASE_URL}/{self.map_key}/{product}/{bbox_val}/{day_range}"
        try:
            csv_text = await self.http.get(url, expect_json=False)
            if "Invalid MAP_KEY" in csv_text or "exceeded" in csv_text.lower():
                raise APIClientError(f"NASA FIRMS API rejected request: {csv_text[:180]}")

            detections = self.parse_firms_csv(csv_text)
            payload = {
                "bbox": bbox_val,
                "product": product,
                "detections": detections,
            }
            fetched_at = self.store.set_cache(
                cache_key=cache_key,
                source=self.SOURCE_NAME,
                payload=payload,
                ttl_seconds=settings.FIRES_CACHE_TTL_SECONDS,
                status="ok",
                message=f"Fetched {len(detections)} VIIRS fire detections.",
            )
            self.store.record_source_status(
                source=self.SOURCE_NAME,
                configured=True,
                status="ok",
                message=f"Cached {len(detections)} active fire detections ({product}).",
                record_count=len(detections),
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
        except (APIClientError, ValueError) as exc:
            err_msg = settings.redact_secrets(str(exc))
            logger.warning("NASA FIRMS fetch failed: %s", err_msg)
            stale = self.store.get_cache(cache_key, allow_stale=True)
            if stale is not None:
                self.store.record_source_status(
                    source=self.SOURCE_NAME,
                    configured=True,
                    status="degraded_cached",
                    message=f"Using stale cached FIRMS detections: {err_msg}",
                    record_count=len(stale["payload"].get("detections", [])),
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
                message=f"NASA FIRMS unavailable and no cached detections exist: {err_msg}",
                record_count=0,
                success=False,
            )
            return {
                "bbox": bbox_val,
                "product": product,
                "detections": [],
                "_meta": {
                    "source": self.SOURCE_NAME,
                    "status": "unavailable",
                    "from_cache": False,
                    "stale_fallback": False,
                    "error": err_msg,
                },
            }
