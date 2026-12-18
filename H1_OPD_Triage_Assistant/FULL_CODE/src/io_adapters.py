"""Modular patient intake adapters for TriageGuard.

Provides a unified ``PatientIntakeSource`` interface so the same triage,
vital-sanitization, and escalation pipeline operates identically on:
  - ``BatchCSVAdapter``: competition train/test CSV batches
  - ``SimulatedStreamAdapter``: single-patient UI forms and synthetic replay
  - ``HardwareSensorAdapter``: Day 3 ESP32 / Arduino serial or Bluetooth vitals
"""
from __future__ import annotations

import json
import math
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

INTAKE_COLUMNS: Tuple[str, ...] = (  # type: ignore[name-defined]
    "visit_id",
    "arrival_ts",
    "age_years",
    "age_months",
    "sex",
    "pregnant",
    "arrival_mode",
    "bp_systolic",
    "bp_diastolic",
    "pulse_bpm",
    "temp_c",
    "spo2_pct",
    "chief_complaint",
    "known_conditions",
    "current_medications",
)


def _clean_optional_str(value: Any) -> str:
    """Return stripped string or empty string for missing/NaN inputs."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    s = str(value).strip()
    return "" if s.lower() == "nan" else s


def _clean_optional_float(value: Any) -> Optional[float]:
    """Convert numeric input to float, returning None for empty or NaN values."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return None if (math.isnan(f) or math.isinf(f)) else f
    s = str(value).strip()
    if s == "" or s.lower() in {"nan", "na", "none", "null", "-", "--"}:
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    return None if (math.isnan(f) or math.isinf(f)) else f


def normalize_intake_record(
    raw: Mapping[str, Any],
    source_type: str = "unknown",
    sensor_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Normalize a raw patient intake mapping into the standard TriageGuard schema."""
    age_y = _clean_optional_float(raw.get("age_years"))
    age_m = _clean_optional_float(raw.get("age_months"))

    record: Dict[str, Any] = {
        "visit_id": _clean_optional_str(raw.get("visit_id")) or "OPD-LIVE-0001",
        "arrival_ts": _clean_optional_str(raw.get("arrival_ts")),
        "age_years": int(age_y) if age_y is not None else 0,
        "age_months": int(age_m) if age_m is not None else None,
        "sex": _clean_optional_str(raw.get("sex")) or "Other",
        "pregnant": _clean_optional_str(raw.get("pregnant")),
        "arrival_mode": _clean_optional_str(raw.get("arrival_mode")) or "walk-in",
        "bp_systolic": _clean_optional_float(raw.get("bp_systolic")),
        "bp_diastolic": _clean_optional_float(raw.get("bp_diastolic")),
        "pulse_bpm": _clean_optional_float(raw.get("pulse_bpm")),
        "temp_c": _clean_optional_float(raw.get("temp_c")),
        "spo2_pct": _clean_optional_float(raw.get("spo2_pct")),
        "chief_complaint": _clean_optional_str(raw.get("chief_complaint")),
        "known_conditions": _clean_optional_str(raw.get("known_conditions")),
        "current_medications": _clean_optional_str(raw.get("current_medications")),
        "source_type": source_type,
    }
    if sensor_metadata is not None:
        record["sensor_metadata"] = sensor_metadata
    if raw.get("uploaded_doc") is not None:
        record["uploaded_doc"] = raw["uploaded_doc"]
    if raw.get("prior_visits") is not None:
        record["prior_visits"] = raw["prior_visits"]
    return record


class PatientIntakeSource(ABC):
    """Abstract base class yielding standardized patient intake dictionaries."""

    @abstractmethod
    def iter_records(self) -> Iterator[Dict[str, Any]]:
        """Yield standardized patient intake records one by one."""

    def read_all(self) -> List[Dict[str, Any]]:
        """Materialize all records from the source into a list."""
        return list(self.iter_records())

    def to_dataframe(self) -> pd.DataFrame:
        """Convert yielded intake records into a DataFrame with canonical columns."""
        records = self.read_all()
        if not records:
            return pd.DataFrame(columns=list(INTAKE_COLUMNS))
        df = pd.DataFrame(records)
        for col in INTAKE_COLUMNS:
            if col not in df.columns:
                df[col] = None
        return df[list(INTAKE_COLUMNS)]


class BatchCSVAdapter(PatientIntakeSource):
    """Adapter for batch CSV files such as ``data/intake_train.csv`` or ``intake_test.csv``."""

    def __init__(
        self,
        csv_path: str | Path,
        limit: Optional[int] = None,
        chunksize: int = 5000,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.limit = limit
        self.chunksize = chunksize

    def load_dataframe(self) -> pd.DataFrame:
        """Fast vectorized DataFrame load preserving raw CSV columns."""
        return pd.read_csv(
            self.csv_path,
            nrows=self.limit,
            encoding="utf-8",
            keep_default_na=True,
        )

    def iter_records(self) -> Iterator[Dict[str, Any]]:
        yielded = 0
        for chunk in pd.read_csv(
            self.csv_path,
            chunksize=self.chunksize,
            encoding="utf-8",
            keep_default_na=True,
        ):
            for raw in chunk.to_dict(orient="records"):
                yield normalize_intake_record(raw, source_type="batch_csv")
                yielded += 1
                if self.limit is not None and yielded >= self.limit:
                    return


class SimulatedStreamAdapter(PatientIntakeSource):
    """In-memory / UI-form / CSV-replay adapter for single-patient streaming and edge tests."""

    def __init__(
        self,
        records: Optional[Iterable[Mapping[str, Any]]] = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self._queue: List[Dict[str, Any]] = []
        self.delay_seconds = max(0.0, float(delay_seconds))
        if records is not None:
            for rec in records:
                self.push(rec)

    @classmethod
    def from_single_patient(cls, record: Mapping[str, Any]) -> "SimulatedStreamAdapter":
        """Convenience constructor for a single live nurse-desk intake form."""
        return cls(records=[record], delay_seconds=0.0)

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
        limit: Optional[int] = None,
        delay_seconds: float = 0.0,
    ) -> "SimulatedStreamAdapter":
        """Replay rows from a CSV file as a simulated real-time stream."""
        batch = BatchCSVAdapter(csv_path, limit=limit)
        return cls(records=batch.iter_records(), delay_seconds=delay_seconds)

    def push(self, record: Mapping[str, Any]) -> None:
        """Append a patient intake record to the simulated stream buffer."""
        self._queue.append(normalize_intake_record(record, source_type="simulated_stream"))

    def iter_records(self) -> Iterator[Dict[str, Any]]:
        for idx, record in enumerate(self._queue):
            if idx > 0 and self.delay_seconds > 0:
                time.sleep(self.delay_seconds)
            yield dict(record)


class HardwareSensorAdapter(PatientIntakeSource):
    """Day-3 adapter for ESP32 / Arduino physiological sensors over serial or Bluetooth SPP.

    Expected sensor frame formats (single line terminated by ``\\n``):
      - JSON: ``{"temp_c": 38.6, "pulse_bpm": 136, "spo2_pct": 89}``
      - Key-Value CSV: ``TEMP:38.6,HR:136,SPO2:89``
      - Positional CSV (``temp_c,pulse_bpm,spo2_pct``): ``38.6,136,89``

    If hardware is disconnected, times out, or sends sensor fault codes
    (e.g. ``-1``, ``0``, ``999``), the adapter records diagnostic quality
    flags and falls back cleanly to ``fallback_vitals`` / ``patient_context``.
    """

    SENSOR_FAULT_SENTINELS = {-999.0, -1.0, 0.0, 999.0}

    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = 115200,
        timeout_seconds: float = 2.0,
        patient_context: Optional[Mapping[str, Any]] = None,
        fallback_vitals: Optional[Mapping[str, Any]] = None,
        simulated_frames: Optional[Sequence[str]] = None,
        max_frames: int = 1,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout_seconds = timeout_seconds
        self.patient_context = dict(patient_context or {})
        self.fallback_vitals = dict(fallback_vitals or {})
        self.simulated_frames = list(simulated_frames or [])
        self.max_frames = max(1, int(max_frames))

    @classmethod
    def parse_sensor_payload(cls, line: str) -> Dict[str, Any]:
        """Parse a raw serial/Bluetooth sensor line into normalized vital fields and quality flags."""
        raw_line = (line or "").strip()
        if not raw_line:
            return {"vitals": {}, "parse_status": "empty_frame", "warnings": ["Empty sensor frame"]}

        parsed: Dict[str, Any] = {}
        parse_status = "ok"
        warnings: List[str] = []

        if raw_line.startswith("{"):
            try:
                obj = json.loads(raw_line)
                if isinstance(obj, dict):
                    key_map = {
                        "temp": "temp_c",
                        "temperature": "temp_c",
                        "temp_c": "temp_c",
                        "hr": "pulse_bpm",
                        "pulse": "pulse_bpm",
                        "pulse_bpm": "pulse_bpm",
                        "bpm": "pulse_bpm",
                        "spo2": "spo2_pct",
                        "spo2_pct": "spo2_pct",
                        "sbp": "bp_systolic",
                        "bp_systolic": "bp_systolic",
                        "dbp": "bp_diastolic",
                        "bp_diastolic": "bp_diastolic",
                    }
                    for k, v in obj.items():
                        canon = key_map.get(str(k).strip().lower())
                        if canon:
                            parsed[canon] = v
                else:
                    parse_status = "malformed_json"
                    warnings.append("JSON payload is not an object")
            except json.JSONDecodeError as exc:
                parse_status = "malformed_json"
                warnings.append(f"JSON decode error: {exc}")
        elif ":" in raw_line or "=" in raw_line:
            key_map = {
                "temp": "temp_c",
                "temp_c": "temp_c",
                "t": "temp_c",
                "hr": "pulse_bpm",
                "pulse": "pulse_bpm",
                "pulse_bpm": "pulse_bpm",
                "spo2": "spo2_pct",
                "spo2_pct": "spo2_pct",
                "sbp": "bp_systolic",
                "dbp": "bp_diastolic",
            }
            for token in raw_line.replace(";", ",").split(","):
                sep = ":" if ":" in token else ("=" if "=" in token else None)
                if sep is None:
                    continue
                k, v = token.split(sep, 1)
                canon = key_map.get(k.strip().lower())
                if canon:
                    parsed[canon] = v.strip()
        else:
            parts = [p.strip() for p in raw_line.split(",")]
            positional = ("temp_c", "pulse_bpm", "spo2_pct", "bp_systolic", "bp_diastolic")
            for key, val in zip(positional, parts):
                if val:
                    parsed[key] = val

        clean_vitals: Dict[str, Optional[float]] = {}
        for vital_key in ("temp_c", "pulse_bpm", "spo2_pct", "bp_systolic", "bp_diastolic"):
            if vital_key not in parsed:
                continue
            num = _clean_optional_float(parsed[vital_key])
            if num is None or num in cls.SENSOR_FAULT_SENTINELS:
                warnings.append(f"Sensor fault/missing reading for {vital_key}: {parsed[vital_key]!r}")
                clean_vitals[vital_key] = None
            else:
                clean_vitals[vital_key] = num

        if not clean_vitals and parse_status == "ok":
            parse_status = "no_valid_vitals"
            warnings.append("No usable vital keys parsed from frame")

        return {
            "vitals": clean_vitals,
            "parse_status": parse_status,
            "warnings": warnings,
            "raw_frame": raw_line,
        }

    def _read_serial_lines(self) -> List[str]:
        """Read up to ``max_frames`` lines from serial port; returns empty list on fallback."""
        if self.simulated_frames:
            return self.simulated_frames[: self.max_frames]
        if not self.port:
            return []
        try:
            import serial  # type: ignore[import-not-found]
        except ImportError:
            return []

        lines: List[str] = []
        with serial.Serial(self.port, self.baudrate, timeout=self.timeout_seconds) as ser:
            for _ in range(self.max_frames):
                raw = ser.readline().decode("utf-8", errors="replace").strip()
                if raw:
                    lines.append(raw)
        return lines

    def build_record_from_frame(self, line: Optional[str]) -> Dict[str, Any]:
        """Merge a single sensor line (or None for fallback) with patient demographics."""
        merged: Dict[str, Any] = dict(self.patient_context)
        fallback_used: List[str] = []

        if line is None:
            sensor_info: Dict[str, Any] = {
                "port": self.port,
                "status": "fallback_disconnected",
                "warnings": ["Hardware port unavailable or timed out; used fallback/manual vitals"],
                "fallback_fields": [],
            }
            for k in ("temp_c", "pulse_bpm", "spo2_pct", "bp_systolic", "bp_diastolic"):
                if k not in merged or merged.get(k) is None:
                    if k in self.fallback_vitals:
                        merged[k] = self.fallback_vitals[k]
                        fallback_used.append(k)
            sensor_info["fallback_fields"] = fallback_used
            return normalize_intake_record(
                merged,
                source_type="hardware_sensor_fallback",
                sensor_metadata=sensor_info,
            )

        parsed = self.parse_sensor_payload(line)
        vitals = parsed["vitals"]
        for k in ("temp_c", "pulse_bpm", "spo2_pct", "bp_systolic", "bp_diastolic"):
            sensor_val = vitals.get(k)
            if sensor_val is not None:
                merged[k] = sensor_val
            elif merged.get(k) is None and k in self.fallback_vitals:
                merged[k] = self.fallback_vitals[k]
                fallback_used.append(k)

        sensor_info = {
            "port": self.port or "simulated_serial",
            "status": parsed["parse_status"],
            "warnings": parsed["warnings"],
            "fallback_fields": fallback_used,
            "raw_frame": parsed.get("raw_frame", ""),
        }
        return normalize_intake_record(
            merged,
            source_type="hardware_sensor",
            sensor_metadata=sensor_info,
        )

    def iter_records(self) -> Iterator[Dict[str, Any]]:
        lines = self._read_serial_lines()
        if not lines:
            yield self.build_record_from_frame(None)
            return
        for line in lines:
            yield self.build_record_from_frame(line)
