"""SQLite metadata, API response cache, forecast ledger, and model registry."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config.settings import settings


class SQLiteStore:
    """Thread-safe SQLite persistence layer for BIGCHUNK 2.0 metadata and caching."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path or settings.SQLITE_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS api_cache (
                    cache_key TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    fetched_at_utc TEXT NOT NULL,
                    expires_at_utc TEXT NOT NULL,
                    status TEXT NOT NULL,
                    message TEXT
                );

                CREATE TABLE IF NOT EXISTS source_status (
                    source TEXT PRIMARY KEY,
                    configured INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    message TEXT NOT NULL,
                    last_attempt_utc TEXT NOT NULL,
                    last_success_utc TEXT,
                    record_count INTEGER DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS forecast_runs (
                    run_id TEXT PRIMARY KEY,
                    created_at_utc TEXT NOT NULL,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    city TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    uses_pinn INTEGER NOT NULL,
                    summary_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_registry (
                    model_id TEXT PRIMARY KEY,
                    trained_at_utc TEXT NOT NULL,
                    dataset_path TEXT NOT NULL,
                    train_rows INTEGER NOT NULL,
                    val_rows INTEGER NOT NULL,
                    metrics_json TEXT NOT NULL,
                    checkpoint_path TEXT NOT NULL,
                    status TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _utc_now() -> datetime:
        return datetime.now(timezone.utc)

    # ------------------------------------------------------------------
    # API Cache Operations
    # ------------------------------------------------------------------
    def get_cache(self, cache_key: str, allow_stale: bool = False) -> Optional[Dict[str, Any]]:
        """Retrieve cached payload if present and (fresh or allow_stale)."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM api_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None

        now = self._utc_now()
        expires_at = datetime.fromisoformat(row["expires_at_utc"])
        is_fresh = now <= expires_at
        if not is_fresh and not allow_stale:
            return None

        return {
            "cache_key": row["cache_key"],
            "source": row["source"],
            "payload": json.loads(row["payload_json"]),
            "fetched_at_utc": row["fetched_at_utc"],
            "expires_at_utc": row["expires_at_utc"],
            "status": row["status"],
            "message": row["message"],
            "is_fresh": is_fresh,
            "is_stale": not is_fresh,
        }

    def set_cache(
        self,
        cache_key: str,
        source: str,
        payload: Any,
        ttl_seconds: int,
        status: str = "ok",
        message: str = "",
    ) -> str:
        """Persist API response payload in SQLite with UTC expiry timestamp."""
        now = self._utc_now()
        expires_at = now + timedelta(seconds=max(0, ttl_seconds))
        fetched_iso = now.isoformat()
        expires_iso = expires_at.isoformat()
        payload_json = json.dumps(payload, default=str)

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO api_cache (cache_key, source, payload_json, fetched_at_utc, expires_at_utc, status, message)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    source = excluded.source,
                    payload_json = excluded.payload_json,
                    fetched_at_utc = excluded.fetched_at_utc,
                    expires_at_utc = excluded.expires_at_utc,
                    status = excluded.status,
                    message = excluded.message
                """,
                (cache_key, source, payload_json, fetched_iso, expires_iso, status, message),
            )
        return fetched_iso

    # ------------------------------------------------------------------
    # Data Source Status Tracking
    # ------------------------------------------------------------------
    def record_source_status(
        self,
        source: str,
        configured: bool,
        status: str,
        message: str,
        record_count: int = 0,
        success: bool = False,
    ) -> None:
        now_iso = self._utc_now().isoformat()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT last_success_utc FROM source_status WHERE source = ?",
                (source,),
            ).fetchone()
            last_success = now_iso if success else (existing["last_success_utc"] if existing else None)
            conn.execute(
                """
                INSERT INTO source_status (source, configured, status, message, last_attempt_utc, last_success_utc, record_count)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source) DO UPDATE SET
                    configured = excluded.configured,
                    status = excluded.status,
                    message = excluded.message,
                    last_attempt_utc = excluded.last_attempt_utc,
                    last_success_utc = excluded.last_success_utc,
                    record_count = excluded.record_count
                """,
                (source, int(configured), status, message, now_iso, last_success, record_count),
            )

    def get_all_source_statuses(self) -> Dict[str, Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM source_status").fetchall()
        return {
            row["source"]: {
                "source": row["source"],
                "configured": bool(row["configured"]),
                "status": row["status"],
                "message": row["message"],
                "last_attempt_utc": row["last_attempt_utc"],
                "last_success_utc": row["last_success_utc"],
                "record_count": row["record_count"],
            }
            for row in rows
        }

    # ------------------------------------------------------------------
    # Forecast History
    # ------------------------------------------------------------------
    def save_forecast_run(
        self,
        run_id: str,
        latitude: float,
        longitude: float,
        city: str,
        model_version: str,
        uses_pinn: bool,
        summary: Dict[str, Any],
        payload: Dict[str, Any],
        created_at_utc: Optional[str] = None,
    ) -> None:
        created_iso = created_at_utc or self._utc_now().isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO forecast_runs (
                    run_id, created_at_utc, latitude, longitude, city,
                    model_version, uses_pinn, summary_json, payload_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    created_at_utc = excluded.created_at_utc,
                    summary_json = excluded.summary_json,
                    payload_json = excluded.payload_json
                """,
                (
                    run_id,
                    created_iso,
                    latitude,
                    longitude,
                    city,
                    model_version,
                    int(uses_pinn),
                    json.dumps(summary, default=str),
                    json.dumps(payload, default=str),
                ),
            )

    def get_latest_forecast(self) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM forecast_runs ORDER BY created_at_utc DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["payload_json"])

    def get_forecast_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, created_at_utc, latitude, longitude, city,
                       model_version, uses_pinn, summary_json
                FROM forecast_runs
                ORDER BY created_at_utc DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "run_id": row["run_id"],
                "created_at_utc": row["created_at_utc"],
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "city": row["city"],
                "model_version": row["model_version"],
                "uses_pinn": bool(row["uses_pinn"]),
                "summary": json.loads(row["summary_json"]),
            }
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Model Registry
    # ------------------------------------------------------------------
    def register_model(
        self,
        model_id: str,
        dataset_path: str,
        train_rows: int,
        val_rows: int,
        metrics: Dict[str, Any],
        checkpoint_path: str,
        status: str = "trained",
    ) -> None:
        now_iso = self._utc_now().isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO model_registry (
                    model_id, trained_at_utc, dataset_path, train_rows,
                    val_rows, metrics_json, checkpoint_path, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_id) DO UPDATE SET
                    trained_at_utc = excluded.trained_at_utc,
                    dataset_path = excluded.dataset_path,
                    train_rows = excluded.train_rows,
                    val_rows = excluded.val_rows,
                    metrics_json = excluded.metrics_json,
                    checkpoint_path = excluded.checkpoint_path,
                    status = excluded.status
                """,
                (
                    model_id,
                    now_iso,
                    dataset_path,
                    train_rows,
                    val_rows,
                    json.dumps(metrics, default=str),
                    checkpoint_path,
                    status,
                ),
            )

    def get_latest_model_record(self) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_registry ORDER BY trained_at_utc DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return {
            "model_id": row["model_id"],
            "trained_at_utc": row["trained_at_utc"],
            "dataset_path": row["dataset_path"],
            "train_rows": row["train_rows"],
            "val_rows": row["val_rows"],
            "metrics": json.loads(row["metrics_json"]),
            "checkpoint_path": row["checkpoint_path"],
            "status": row["status"],
        }


_DEFAULT_STORE: Optional[SQLiteStore] = None


def get_sqlite_store() -> SQLiteStore:
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        _DEFAULT_STORE = SQLiteStore()
    return _DEFAULT_STORE
