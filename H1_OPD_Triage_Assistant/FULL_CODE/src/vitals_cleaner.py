"""Vital-sign sanitization and primer-aligned status classification for TriageGuard.

Implements ``data/triage_primer.md`` Sections 3, 7, and 8:
  - Swapped systolic/diastolic BP correction (when both > 0 and swapped pair is plausible)
  - Fahrenheit-to-Celsius conversion for temperatures recorded in [86, 113] °F
  - Physical plausibility bounds:
      * SBP: 20–260 mmHg, DBP: 10–160 mmHg (0 or out-of-range treated as missing)
      * Pulse (HR): 25–250 /min
      * Temperature: 30.0–45.0 °C (after °F conversion)
      * SpO2: 50–100 %
  - Usable-vital counting for Section 7 unassessable detection
  - Age- and pregnancy-aware vital status: ``normal``, ``amber``, ``danger``, ``level1``
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd

# Physical plausibility bounds (triage_primer.md Section 7 + Task 0.1 spec)
SBP_MIN, SBP_MAX = 20.0, 260.0
DBP_MIN, DBP_MAX = 10.0, 160.0
HR_MIN, HR_MAX = 25.0, 250.0
TEMP_C_MIN, TEMP_C_MAX = 30.0, 45.0
TEMP_F_MIN, TEMP_F_MAX = 86.0, 113.0
SPO2_MIN, SPO2_MAX = 50.0, 100.0

STATUS_RANK: Dict[str, int] = {
    "missing": 0,
    "normal": 1,
    "amber": 2,
    "danger": 3,
    "level1": 4,
}


def _to_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(f) or math.isinf(f)) else f


def compute_age_years(age_years: Any, age_months: Any = None) -> float:
    """Compute exact age in years, preferring ``age_months / 12`` for children < 2 years."""
    m = _to_float(age_months)
    if m is not None and m >= 0:
        return m / 12.0
    y = _to_float(age_years)
    return max(0.0, y) if y is not None else 0.0


def _pals_hypotension_threshold(age_years_exact: float) -> Optional[float]:
    """Return PALS systolic hypotension limit (mmHg) for children < 10y, or None if >= 10y."""
    if age_years_exact >= 10.0:
        return None
    if age_years_exact < (1.0 / 12.0):
        return 60.0
    if age_years_exact < 1.0:
        return 70.0
    return 70.0 + 2.0 * int(math.floor(age_years_exact))


def classify_vital_statuses(
    age_years_exact: float,
    pregnant: str,
    sbp: Optional[float],
    dbp: Optional[float],
    hr: Optional[float],
    temp_c: Optional[float],
    spo2: Optional[float],
) -> Dict[str, str]:
    """Classify per-vital and overall status in {missing, normal, amber, danger, level1}."""
    preg_y = str(pregnant or "").strip().upper() == "Y"

    # --- SpO2 ---
    if spo2 is None:
        spo2_status = "missing"
    elif spo2 < 85.0:
        spo2_status = "level1"
    elif spo2 < 92.0:
        spo2_status = "danger"
    elif spo2 <= 93.0:
        spo2_status = "amber"
    else:
        spo2_status = "normal"

    # --- Blood Pressure (SBP / DBP) ---
    if sbp is None and dbp is None:
        bp_status = "missing"
    else:
        bp_status = "normal"
        # Level 1 shock thresholds
        if sbp is not None:
            if age_years_exact >= 10.0 and sbp < 80.0:
                bp_status = "level1"
            else:
                pals_limit = _pals_hypotension_threshold(age_years_exact)
                if pals_limit is not None and sbp < pals_limit:
                    bp_status = "level1"

        # Level 2 danger-zone BP thresholds
        if bp_status != "level1":
            if sbp is not None and age_years_exact >= 10.0 and sbp <= 90.0:
                bp_status = "danger"
            elif sbp is not None and age_years_exact >= 16.0 and sbp >= 220.0:
                bp_status = "danger"
            elif preg_y and ((sbp is not None and sbp >= 160.0) or (dbp is not None and dbp >= 110.0)):
                bp_status = "danger"
            elif preg_y and ((sbp is not None and 140.0 <= sbp <= 159.0) or (dbp is not None and 90.0 <= dbp <= 109.0)):
                bp_status = "amber"

    # --- Heart Rate (Pulse) ---
    if hr is None:
        hr_status = "missing"
    elif age_years_exact < 8.0 and hr < 60.0:
        hr_status = "level1"
    elif age_years_exact < 0.25 and hr > 180.0:
        hr_status = "danger"
    elif 0.25 <= age_years_exact < 3.0 and hr > 160.0:
        hr_status = "danger"
    elif 3.0 <= age_years_exact < 8.0 and hr > 140.0:
        hr_status = "danger"
    elif 8.0 <= age_years_exact < 16.0 and (hr > 120.0 or hr <= 40.0):
        hr_status = "danger"
    elif age_years_exact >= 16.0 and (hr >= 131.0 or hr <= 40.0):
        hr_status = "danger"
    elif age_years_exact >= 16.0 and 111.0 <= hr <= 130.0:
        hr_status = "amber"
    else:
        hr_status = "normal"

    # --- Temperature ---
    if temp_c is None:
        temp_status = "missing"
    elif temp_c <= 35.0:
        temp_status = "danger"
    elif age_years_exact < 0.25 and (temp_c >= 38.0 or temp_c < 36.0):
        temp_status = "danger"
    elif age_years_exact >= 0.25 and temp_c >= 39.1:
        temp_status = "amber"
    else:
        temp_status = "normal"

    statuses = (spo2_status, bp_status, hr_status, temp_status)
    overall = max(statuses, key=lambda s: STATUS_RANK[s])

    return {
        "spo2_status": spo2_status,
        "bp_status": bp_status,
        "hr_status": hr_status,
        "temp_status": temp_status,
        "overall_status": overall,
    }


@dataclass
class CleanedVitals:
    """Sanitized vitals, data-quality flags, usable counts, and status labels."""

    sbp: Optional[float]
    dbp: Optional[float]
    hr: Optional[float]
    temp_c: Optional[float]
    spo2: Optional[float]
    age_years_exact: float
    pregnant: str

    # Data quality / anomaly flags
    bp_swapped: bool
    bp_zero_or_invalid: bool
    hr_out_of_range: bool
    temp_converted_from_f: bool
    temp_out_of_range: bool
    spo2_out_of_range: bool

    # Missingness indicators
    sbp_missing: bool
    dbp_missing: bool
    bp_pair_missing: bool
    hr_missing: bool
    temp_missing: bool
    spo2_missing: bool
    pediatric_bp_expected_missing: bool

    # Usable vital counts (BP + HR + Temp + SpO2 -> 0..4)
    n_usable_vitals: int          # Section 7 strict: requires valid BP pair (sbp & dbp)
    n_usable_vitals_sbp: int      # Lenient BP count: requires valid sbp

    # Age & pregnancy-aware vital status
    spo2_status: str
    bp_status: str
    hr_status: str
    temp_status: str
    overall_status: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def clean_vitals_record(record: Mapping[str, Any]) -> CleanedVitals:
    """Clean and classify vitals for a single standardized patient intake record."""
    age_exact = compute_age_years(record.get("age_years"), record.get("age_months"))
    pregnant = str(record.get("pregnant") or "").strip()

    raw_sbp = _to_float(record.get("bp_systolic"))
    raw_dbp = _to_float(record.get("bp_diastolic"))
    raw_hr = _to_float(record.get("pulse_bpm"))
    raw_temp = _to_float(record.get("temp_c"))
    raw_spo2 = _to_float(record.get("spo2_pct"))

    # --- BP sanitization ---
    bp_swapped = False
    bp_zero_or_invalid = False
    sbp = raw_sbp
    dbp = raw_dbp

    # Swap only when both are positive, sbp < dbp, and swapped values fall inside physical bounds
    if (
        sbp is not None
        and dbp is not None
        and sbp > 0.0
        and dbp > 0.0
        and sbp < dbp
        and (SBP_MIN <= dbp <= SBP_MAX)
        and (DBP_MIN <= sbp <= DBP_MAX)
    ):
        sbp, dbp = dbp, sbp
        bp_swapped = True

    if sbp is not None and not (SBP_MIN <= sbp <= SBP_MAX):
        bp_zero_or_invalid = True
        sbp = None
    if dbp is not None and not (DBP_MIN <= dbp <= DBP_MAX):
        bp_zero_or_invalid = True
        dbp = None
    # Guard against equal or inverted residual BP (e.g. 80/120 where 80<120 failed bounds or sbp==dbp)
    if sbp is not None and dbp is not None and sbp <= dbp:
        bp_zero_or_invalid = True
        sbp, dbp = None, None

    # --- Pulse sanitization ---
    hr_out_of_range = False
    hr = raw_hr
    if hr is not None and not (HR_MIN <= hr <= HR_MAX):
        hr_out_of_range = True
        hr = None

    # --- Temperature sanitization (°F -> °C if in [86, 113]) ---
    temp_converted_from_f = False
    temp_out_of_range = False
    temp_c = raw_temp
    if temp_c is not None:
        if TEMP_F_MIN <= temp_c <= TEMP_F_MAX:
            temp_c = round((temp_c - 32.0) * 5.0 / 9.0, 2)
            temp_converted_from_f = True
        if not (TEMP_C_MIN <= temp_c <= TEMP_C_MAX):
            temp_out_of_range = True
            temp_c = None

    # --- SpO2 sanitization ---
    spo2_out_of_range = False
    spo2 = raw_spo2
    if spo2 is not None and not (SPO2_MIN <= spo2 <= SPO2_MAX):
        spo2_out_of_range = True
        spo2 = None

    sbp_missing = sbp is None
    dbp_missing = dbp is None
    bp_pair_missing = sbp is None or dbp is None
    hr_missing = hr is None
    temp_missing = temp_c is None
    spo2_missing = spo2 is None
    pediatric_bp_expected_missing = (age_exact < 2.0) and bp_pair_missing

    n_usable_vitals = int(not bp_pair_missing) + int(not hr_missing) + int(not temp_missing) + int(not spo2_missing)
    n_usable_vitals_sbp = int(not sbp_missing) + int(not hr_missing) + int(not temp_missing) + int(not spo2_missing)

    statuses = classify_vital_statuses(
        age_years_exact=age_exact,
        pregnant=pregnant,
        sbp=sbp,
        dbp=dbp,
        hr=hr,
        temp_c=temp_c,
        spo2=spo2,
    )

    return CleanedVitals(
        sbp=sbp,
        dbp=dbp,
        hr=hr,
        temp_c=temp_c,
        spo2=spo2,
        age_years_exact=age_exact,
        pregnant=pregnant,
        bp_swapped=bp_swapped,
        bp_zero_or_invalid=bp_zero_or_invalid,
        hr_out_of_range=hr_out_of_range,
        temp_converted_from_f=temp_converted_from_f,
        temp_out_of_range=temp_out_of_range,
        spo2_out_of_range=spo2_out_of_range,
        sbp_missing=sbp_missing,
        dbp_missing=dbp_missing,
        bp_pair_missing=bp_pair_missing,
        hr_missing=hr_missing,
        temp_missing=temp_missing,
        spo2_missing=spo2_missing,
        pediatric_bp_expected_missing=pediatric_bp_expected_missing,
        n_usable_vitals=n_usable_vitals,
        n_usable_vitals_sbp=n_usable_vitals_sbp,
        **statuses,
    )


def clean_vitals_df(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized vital sanitization and status summary over an intake DataFrame."""
    records = df.to_dict(orient="records")
    cleaned = [clean_vitals_record(rec).to_dict() for rec in records]
    out = pd.DataFrame(cleaned, index=df.index)
    # Also attach raw-anomaly helpers useful for audits
    raw_s = pd.to_numeric(df["bp_systolic"], errors="coerce")
    raw_d = pd.to_numeric(df["bp_diastolic"], errors="coerce")
    out["raw_bp_zero"] = (raw_s == 0) | (raw_d == 0)
    out["raw_bp_present"] = raw_s.notna() | raw_d.notna()
    out["raw_temp_f_like"] = pd.to_numeric(df["temp_c"], errors="coerce").between(TEMP_F_MIN, TEMP_F_MAX)
    return out
