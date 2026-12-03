"""Parquet storage helpers using PyArrow for historical and unified atmospheric datasets."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from backend.config.settings import settings


class ParquetStore:
    """Manages local Parquet persistence inside `data/raw` and `data/processed` via PyArrow."""

    def __init__(
        self,
        raw_dir: Optional[Path] = None,
        processed_dir: Optional[Path] = None,
    ) -> None:
        self.raw_dir = Path(raw_dir or settings.RAW_DATA_DIR)
        self.processed_dir = Path(processed_dir or settings.PROCESSED_DATA_DIR)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def resolve_path(self, filename: str, processed: bool = True) -> Path:
        target_dir = self.processed_dir if processed else self.raw_dir
        return target_dir / filename

    @staticmethod
    def _to_arrow_column(values: Any) -> pa.Array:
        if isinstance(values, np.ndarray):
            if values.dtype == np.bool_:
                return pa.array(values.tolist(), type=pa.bool_())
            if np.issubdtype(values.dtype, np.floating):
                return pa.array(values.astype(np.float64).tolist(), type=pa.float64(), from_pandas=True)
            if np.issubdtype(values.dtype, np.integer):
                return pa.array(values.astype(np.int64).tolist(), type=pa.int64())
            return pa.array(values.tolist())
        if isinstance(values, list) and values and isinstance(values[0], datetime):
            utc_list = [
                dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
                for dt in values
            ]
            return pa.array(utc_list, type=pa.timestamp("us", tz="UTC"))
        return pa.array(values)

    def save_columns(
        self,
        columns: Dict[str, Any],
        filename: str,
        processed: bool = True,
    ) -> Path:
        """Persist a column-oriented dictionary of lists / NumPy arrays to Parquet."""
        path = self.resolve_path(filename, processed=processed)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {name: self._to_arrow_column(vals) for name, vals in columns.items()}
        table = pa.table(arrays)
        pq.write_table(table, path)
        return path

    def load_columns(
        self,
        filename: str,
        processed: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Load a Parquet file as a column dictionary of Python lists / float64 NumPy arrays."""
        path = self.resolve_path(filename, processed=processed)
        if not path.exists():
            return None
        table = pq.read_table(path)
        return self.table_to_columns(table)

    @staticmethod
    def table_to_columns(table: pa.Table) -> Dict[str, Any]:
        cols: Dict[str, Any] = {}
        for name in table.column_names:
            col = table[name]
            if pa.types.is_floating(col.type):
                cols[name] = np.array(
                    [np.nan if v is None else float(v) for v in col.to_pylist()],
                    dtype=np.float64,
                )
            elif pa.types.is_integer(col.type):
                raw_list = col.to_pylist()
                if any(v is None for v in raw_list):
                    cols[name] = np.array([np.nan if v is None else float(v) for v in raw_list], dtype=np.float64)
                else:
                    cols[name] = np.array(raw_list, dtype=np.int64)
            elif pa.types.is_boolean(col.type):
                cols[name] = np.array(col.to_pylist(), dtype=bool)
            else:
                cols[name] = col.to_pylist()
        return cols
