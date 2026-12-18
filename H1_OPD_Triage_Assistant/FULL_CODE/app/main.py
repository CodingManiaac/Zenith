"""TriageGuard Nurse Workstation & Clinical API Server.

Includes:
  - Hospital & Staff Authentication (PBKDF2 + HMAC session cookie & Bearer token)
  - Persistent Longitudinal Database (MongoDB via ``MONGODB_URI`` + built-in SQLite fallback)
  - Returning Patient Lookup by Unique Patient ID or Name (auto-populates history & Rx docs)
  - 4-Phase TriageEngine API, Dynamic Patient-Tailored Checks, Live Priority Queue & QR Verify

Run from the pack root (``E:\\Zenith\\H1_OPD_Triage_Assistant``):
    python FULL_CODE/app/main.py --port 8000
"""
from __future__ import annotations

import argparse
import base64
import csv
import ctypes
import ctypes.wintypes
import hashlib
import hmac
import html
import io
import json
import os
import re
import secrets
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser
import zlib
from datetime import datetime, timezone
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import parse_qs, quote, urlencode, urlparse

APP_DIR = Path(__file__).resolve().parent
FULL_CODE_DIR = APP_DIR.parent
REPO_ROOT = FULL_CODE_DIR.parent
for p in (str(FULL_CODE_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.audit_logger import ClinicalAuditLogger  # noqa: E402
from src.clinical_context import (  # noqa: E402
    compute_prior_history_delta,
    evaluate_medicine_validations,
    evaluate_previous_condition_intelligence,
    filter_tailored_checks,
    ocr_image_base64,
    parse_document_text,
    parse_voice_command,
)
from src.database import HospitalDatabase  # noqa: E402
from src.decision_engine import DEPARTMENTS  # noqa: E402
from src.escalation_rules import evaluate_escalation  # noqa: E402
from src.inference import (  # noqa: E402
    TriageEngine,
    _build_escalation_actions,
    _build_guided_questions,
    _build_section8_checklist,
)
from src.io_adapters import SimulatedStreamAdapter, normalize_intake_record  # noqa: E402
from src.queue_simulator import run_wait_time_analysis  # noqa: E402

try:
    import qrcode  # type: ignore[import-not-found]

    HAS_QRCODE = True
except ImportError:
    qrcode = None
    HAS_QRCODE = False

STATIC_DIR = APP_DIR / "static"

# Strictly L1 (0) -> ABSTAIN (1) -> L2 (2) -> L3 (3) -> L4 (4) -> L5 (5)
PRIORITY_RANK_MAP = {"1": 0, "ABSTAIN": 1, "2": 2, "3": 3, "4": 4, "5": 5}
CONSULT_DUR_MIN = {"1": 10.0, "ABSTAIN": 2.5, "2": 7.0, "3": 5.0, "4": 4.0, "5": 3.0}
def _get_qr_secret() -> str:
    """Return QR token HMAC checksum key from env, or local-dev fallback."""
    return (os.environ.get("FIRSTPULSE_QR_SECRET") or "").strip() or "firstpulse-opd-local-dev-qr-key"


def compute_queue_wait_times(ordered_items: Sequence[Dict[str, Any]]) -> List[float]:
    """2-doctor realistic OPD wait-time estimator (immediately calls emergencies, tracks doctor slots)."""
    waits: List[float] = []
    doc_free = [0.0, 0.0]
    for rank_idx, item in enumerate(ordered_items):
        lvl_str = str(item.get("triage_level") or "4").upper()
        dur = float(CONSULT_DUR_MIN.get(lvl_str, 4.0))
        if rank_idx == 0:
            est = 0.0
            doc_free[0] = dur
        elif rank_idx == 1:
            if lvl_str in ("1", "2", "ABSTAIN"):
                est = 0.0
                doc_free[1] = dur
            else:
                # Doctor 2 finishes an active ongoing routine consultation (~3.5m) before taking slot #2
                est = 3.5
                doc_free[1] = 3.5 + dur
        else:
            doc_idx = 0 if doc_free[0] <= doc_free[1] else 1
            est = round(doc_free[doc_idx], 1)
            doc_free[doc_idx] += dur
        waits.append(round(est, 1))
    return waits

DEMO_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "critical_spo2_bp",
        "label": "Critical SpO2 + Swapped BP",
        "record": {
            "visit_id": "DEMO-SEC8-01",
            "patient_name": "Kiran Rao",
            "arrival_ts": "2026-09-02T09:12:00",
            "age_years": 54,
            "age_months": None,
            "sex": "F",
            "pregnant": "N",
            "arrival_mode": "walk-in",
            "bp_systolic": 70,
            "bp_diastolic": 110,
            "pulse_bpm": 118,
            "temp_c": 102.2,
            "spo2_pct": 84,
            "chief_complaint": "thoda sa saans phool raha hai, kamzori hai",
            "known_conditions": "HTN",
            "current_medications": "Amlochand 5",
        },
    },
    {
        "id": "masked_diabetic_gas",
        "label": "Masked Diabetic 'Gas'",
        "record": {
            "visit_id": "DEMO-CARD-02",
            "patient_name": "Suresh Sharma",
            "arrival_ts": "2026-09-02T09:18:00",
            "age_years": 68,
            "age_months": None,
            "sex": "M",
            "pregnant": "",
            "arrival_mode": "brought by family",
            "bp_systolic": 138,
            "bp_diastolic": 86,
            "pulse_bpm": 76,
            "temp_c": 36.8,
            "spo2_pct": 97,
            "chief_complaint": "subah se pet mein gas aur ghabrahat ho rahi hai, paseena aa raha hai",
            "known_conditions": "T2DM; HTN",
            "current_medications": "metformin 500; atenolol 50",
        },
    },
    {
        "id": "severe_bleeding_bb",
        "label": "Severe Bleeding (Blood Bank)",
        "record": {
            "visit_id": "DEMO-BLD-03",
            "patient_name": "Meena Kumari",
            "arrival_ts": "2026-09-02T09:24:00",
            "age_years": 38,
            "age_months": None,
            "sex": "F",
            "pregnant": "N",
            "arrival_mode": "brought by family",
            "bp_systolic": 90,
            "bp_diastolic": 60,
            "pulse_bpm": 124,
            "temp_c": 36.7,
            "spo2_pct": 95,
            "chief_complaint": "khoon ki ulti band nahi ho rahi, vomiting blood x 2 hours with dizziness",
            "known_conditions": "Liver Disease",
            "current_medications": "none",
        },
    },
    {
        "id": "unassessable_opd",
        "label": "Unassessable ('OPD' + BP 0/0)",
        "record": {
            "visit_id": "DEMO-ABS-04",
            "patient_name": "Unknown Walk-In",
            "arrival_ts": "2026-09-02T09:36:00",
            "age_years": 35,
            "age_months": None,
            "sex": "M",
            "pregnant": "",
            "arrival_mode": "walk-in",
            "bp_systolic": 0,
            "bp_diastolic": 0,
            "pulse_bpm": None,
            "temp_c": None,
            "spo2_pct": None,
            "chief_complaint": "OPD",
            "known_conditions": "",
            "current_medications": "",
        },
    },
    {
        "id": "liver_jaundice",
        "label": "Liver / Jaundice (SpO2 Normal)",
        "record": {
            "visit_id": "DEMO-LIV-05",
            "patient_name": "Manoj Verma",
            "arrival_ts": "2026-09-02T09:42:00",
            "age_years": 44,
            "age_months": None,
            "sex": "M",
            "pregnant": "",
            "arrival_mode": "walk-in",
            "bp_systolic": 118,
            "bp_diastolic": 76,
            "pulse_bpm": 86,
            "temp_c": 36.8,
            "spo2_pct": 98,
            "chief_complaint": "jaundice, yellow eyes and dark urine since 4 days",
            "known_conditions": "Liver Disease",
            "current_medications": "lactulose",
        },
    },
]

_STREAM_NAMES = (
    "Ramesh Yadav", "Lakshmi Devi", "Arjun Nair", "Sunita Patil", "Imran Khan",
    "Kavita Joshi", "Deepak Reddy", "Anita Das", "Vikram Singh", "Priya Menon",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def _norm_level(val: Any) -> Any:
    s = str(val).strip().upper()
    if s == "ABSTAIN":
        return "ABSTAIN"
    try:
        v = int(float(s))
        return v if 1 <= v <= 5 else 4
    except ValueError:
        return 4


def _level_label(lvl: Any) -> str:
    return "ABSTAIN" if str(lvl).upper() == "ABSTAIN" else f"Level {lvl}"


def _compute_qr_checksum(visit_id: str, triage_level: Any, department: str) -> str:
    lvl_norm = str(_norm_level(triage_level)).upper()
    dept_str = str(department or "Nurse Desk").strip()
    msg = f"{str(visit_id).strip()}|{lvl_norm}|{dept_str}|{_get_qr_secret()}"
    return hashlib.sha256(msg.encode("utf-8")).hexdigest()[:12]


def _sign_qr_token(visit_id: str, triage_level: Any, department: str) -> str:
    lvl_norm = _norm_level(triage_level)
    dept_str = str(department or "Nurse Desk").strip()
    payload = {
        "visit_id": str(visit_id).strip(),
        "triage_level": lvl_norm,
        "department": dept_str,
        "checksum": _compute_qr_checksum(str(visit_id), lvl_norm, dept_str),
    }
    return json.dumps(payload, separators=(",", ":"))


def _build_qr_matrix(token_text: str) -> Optional[List[List[int]]]:
    """Generate a real ISO-18004 scannable QR matrix when qrcode is installed."""
    if not HAS_QRCODE or qrcode is None:
        return None
    try:
        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=1,
            border=2,
        )
        qr.add_data(token_text)
        qr.make(fit=True)
        return [[1 if cell else 0 for cell in row] for row in qr.get_matrix()]
    except Exception:  # noqa: BLE001
        return None


def _verify_qr_signature(payload: Dict[str, Any]) -> bool:
    vid = str(payload.get("visit_id") or "").strip()
    lvl = payload.get("triage_level")
    dept = str(payload.get("department") or "").strip()
    provided = str(payload.get("checksum") or "").strip()
    if not vid or lvl is None or not provided:
        return False
    expected = _compute_qr_checksum(vid, lvl, dept)
    return hmac.compare_digest(provided, expected)


class AppContext:
    """Shared hospital runtime holding ML engine, persistent DB, and per-hospital state."""

    def __init__(self, data_dir: Path, models_dir: Path, require_auth: bool = True) -> None:
        self.data_dir = data_dir
        self.models_dir = models_dir
        self.require_auth = require_auth
        # Load .env variables into os.environ cleanly if not already exported
        for env_p in (REPO_ROOT / ".env", FULL_CODE_DIR / ".env"):
            if env_p.exists():
                try:
                    for raw_line in env_p.read_text(encoding="utf-8").splitlines():
                        s = raw_line.strip()
                        if not s or s.startswith("#") or "=" not in s:
                            continue
                        k, v = s.split("=", 1)
                        k = k.strip()
                        if k and not os.environ.get(k):
                            os.environ[k] = v.strip().strip('"').strip("'")
                except Exception:  # noqa: BLE001
                    pass
        model_bundle = models_dir / "triage_engine.joblib"
        if not model_bundle.exists():
            raise FileNotFoundError(
                f"Model bundle not found at '{model_bundle}'. "
                "On a fresh clone with competition data/, generate it first by running:\n"
                "  python FULL_CODE/src/train.py --data-dir data --models-dir models --out submission/H1_predictions.csv"
            )
        self.engine = TriageEngine.load(model_bundle)
        self.db = HospitalDatabase(models_dir)
        self.audit = ClinicalAuditLogger(models_dir / "clinical_audit_log.jsonl")
        self.rf_defs = self._load_rf_defs()
        self.benchmarks = self._load_benchmarks()

        test_csv = self.data_dir / "intake_test.csv"
        self._test_records: List[Dict[str, Any]] = (
            SimulatedStreamAdapter.from_csv(test_csv, limit=300).read_all()
            if test_csv.exists()
            else [p["record"] for p in DEMO_PRESETS]
        )
        self._rush_cursor = 13 if len(self._test_records) > 20 else 0
        self._batch_cursor = 0
        self._stream_lock = threading.Lock()
        self._queue_lock = threading.RLock()
        self._seq_counter = 100
        self._seen_by_hosp: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._timelines_by_hosp: Dict[str, Dict[str, List[Dict[str, str]]]] = {}
        self._consulting_by_hosp: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._rush_cursor_by_hosp: Dict[str, int] = {}
        self._clip_hwnd: Any = None
        if os.name == "nt":
            try:
                u32_init = ctypes.windll.user32
                u32_init.CreateWindowExW.argtypes = (
                    ctypes.wintypes.DWORD, ctypes.wintypes.LPCWSTR, ctypes.wintypes.LPCWSTR,
                    ctypes.wintypes.DWORD, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.wintypes.HWND, ctypes.wintypes.HMENU, ctypes.wintypes.HINSTANCE, ctypes.wintypes.LPVOID,
                )
                u32_init.CreateWindowExW.restype = ctypes.wintypes.HWND
                self._clip_hwnd = u32_init.CreateWindowExW(
                    0, "STATIC", "FirstPulseClipOwner", 0, 0, 0, 0, 0,
                    ctypes.c_void_p(-3), None, None, None
                )
            except Exception:  # noqa: BLE001
                self._clip_hwnd = None

    def _hosp_seen(self, hospital_id: str) -> Dict[str, Dict[str, Any]]:
        return self._seen_by_hosp.setdefault(hospital_id, {})

    def _hosp_consulting(self, hospital_id: str) -> Dict[str, Dict[str, Any]]:
        return self._consulting_by_hosp.setdefault(hospital_id, {})

    def _append_timeline(self, hospital_id: str, visit_id: str, event: str, ts: str | None = None) -> None:
        tmap = self._timelines_by_hosp.setdefault(hospital_id, {})
        events = tmap.setdefault(visit_id, [])
        events.append({"ts": ts or _now_iso(), "event": event})
        if len(events) > 30:
            del events[:-30]

    @staticmethod
    def _sort_key(item: Dict[str, Any]):
        lvl_str = str(item["triage_level"]).upper()
        det_boost = 0 if (item.get("is_deteriorated") and lvl_str in ("1", "2")) else 1
        raw_prio = float(PRIORITY_RANK_MAP.get(lvl_str, 4))
        wait_min = float(item.get("wait_elapsed_min") or 0.0)
        if lvl_str in ("3", "4", "5") and wait_min >= 20.0:
            aged_steps = int(wait_min // 20.0)
            prio = max(2.1, raw_prio - aged_steps)
        else:
            prio = raw_prio
        return (det_boost, prio, str(item.get("added_ts") or ""), int(item.get("seq", 0)))

    def get_queue_payload(self, hospital_id: str) -> Dict[str, Any]:
        with self._queue_lock:
            raw_items = self.db.store.list_queue(hospital_id)
            ordered = sorted(raw_items, key=self._sort_key)
            wait_estimates = compute_queue_wait_times(ordered)
            out: List[Dict[str, Any]] = []
            em_waits: List[float] = []

            for rank_idx, item in enumerate(ordered):
                lvl = _norm_level(item["triage_level"])
                lvl_str = str(lvl).upper()
                is_em = lvl_str in ("1", "2", "ABSTAIN")
                est_wait = wait_estimates[rank_idx]
                if is_em:
                    em_waits.append(est_wait)

                vid = str(item["visit_id"])
                dept = str(item.get("department") or "Nurse Desk")
                esc = dict(
                    item.get("escalation_actions")
                    or _build_escalation_actions(lvl, item.get("red_flags") or [], float(item.get("age_years") or 35))
                )
                qr_tok = _sign_qr_token(vid, lvl, dept)
                out.append(
                    {
                        "rank": rank_idx + 1,
                        "visit_id": vid,
                        "patient_id": str(item.get("patient_id") or vid),
                        "patient_name": str(item.get("patient_name") or "Walk-In Patient"),
                        "patient_mobile": str(item.get("patient_mobile") or ""),
                        "triage_level": lvl,
                        "triage_label": _level_label(lvl),
                        "department": dept,
                        "chief_complaint": str(item.get("chief_complaint") or "—"),
                        "age_years": item.get("age_years") if item.get("age_years") is not None else 0,
                        "sex": str(item.get("sex") or "Other"),
                        "vitals_summary": str(item.get("vitals_summary") or "BP — | HR — | T — | SpO2 —"),
                        "red_flags": list(item.get("red_flags") or []),
                        "masking_alerts": list(item.get("masking_alerts") or []),
                        "triggered_rules": list(item.get("triggered_rules") or []),
                        "guided_questions": list(item.get("guided_questions") or []),
                        "confidence": round(float(item.get("confidence") or 0.9), 2),
                        "acuity_score": int(item.get("acuity_score") or 30),
                        "doctor_brief": dict(item.get("doctor_brief") or {}),
                        "level_reasoning": dict(item.get("level_reasoning") or {}),
                        "prescription_analysis": item.get("prescription_analysis"),
                        "rx_impact_comparison": item.get("rx_impact_comparison"),
                        "medicine_validations": list(item.get("medicine_validations") or []),
                        "condition_intelligence": item.get("condition_intelligence"),
                        "history_impact": item.get("history_impact"),
                        "estimated_wait_min": est_wait,
                        "is_emergency": is_em,
                        "is_deteriorated": bool(item.get("is_deteriorated", False)),
                        "is_new": bool(item.get("is_new", False)),
                        "vitals_verified": bool(item.get("vitals_verified", True)),
                        "counter_verified": bool(item.get("counter_verified", False)),
                        "doctor_status": "cleared_waiting" if item.get("counter_verified") else "pending_qr",
                        "verified_at": str(item.get("verified_at") or ""),
                        "verified_method": str(item.get("verified_method") or ""),
                        "enrollment_mode": str(item.get("enrollment_mode") or "nurse_station"),
                        "nurse_override": bool(item.get("nurse_override", False)),
                        "wait_elapsed_min": float(item.get("wait_elapsed_min") or 0.0),
                        "aged_tiers": int(float(item.get("wait_elapsed_min") or 0.0) // 20.0) if lvl_str in ("3", "4", "5") else 0,
                        "escalation_actions": esc,
                        "qr_token": qr_tok,
                        "qr_matrix": _build_qr_matrix(qr_tok),
                        "added_ts": str(item.get("added_ts") or _now_iso()),
                    }
                )

            verified_raw = [it for it in ordered if it.get("counter_verified")]
            verified_waits = compute_queue_wait_times(verified_raw)
            verified_doctor_queue: List[Dict[str, Any]] = []
            ver_em_waits: List[float] = []
            v_idx = 0
            unverified_holding: List[Dict[str, Any]] = []
            for row_out in out:
                if row_out["counter_verified"]:
                    v_copy = dict(row_out)
                    v_copy["doctor_rank"] = v_idx + 1
                    v_wait = verified_waits[v_idx] if v_idx < len(verified_waits) else row_out["estimated_wait_min"]
                    v_copy["estimated_wait_min"] = v_wait
                    if v_copy["is_emergency"]:
                        ver_em_waits.append(v_wait)
                    verified_doctor_queue.append(v_copy)
                    v_idx += 1
                else:
                    unverified_holding.append(row_out)

            consult_map = self._hosp_consulting(hospital_id)
            consulting_rooms = [
                {
                    "room": r_name,
                    "occupied": r_name in consult_map,
                    "patient": consult_map.get(r_name),
                }
                for r_name in ("Doctor Room 1", "Doctor Room 2")
            ]
            avg_em = round(sum(em_waits) / len(em_waits), 1) if em_waits else 0.0
            ver_avg_em = round(sum(ver_em_waits) / len(ver_em_waits), 1) if ver_em_waits else 0.0
            ver_cnt = len(verified_doctor_queue)
            return {
                "queue": out,
                "verified_doctor_queue": verified_doctor_queue,
                "unverified_holding": unverified_holding,
                "consulting_rooms": consulting_rooms,
                "kpis": {
                    "patients_waiting": len(out),
                    "verified_waiting": ver_cnt,
                    "emergencies_at_front": len(em_waits),
                    "verified_emergencies_at_front": len(ver_em_waits),
                    "avg_emergency_wait_min": avg_em,
                    "verified_avg_emergency_wait_min": ver_avg_em,
                    "fcfs_baseline_wait_min": 33.97,
                    "verified_count": ver_cnt,
                    "pending_verification_count": len(unverified_holding),
                    "in_consultation_count": sum(1 for rm in consulting_rooms if rm["occupied"]),
                    "iso_qr_enabled": HAS_QRCODE,
                },
            }

    def run_patient_triage(self, hospital_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Run 4-phase TriageEngine enriched with DB longitudinal history for returning patients."""
        pname = str(body.get("patient_name") or "").strip()
        pid = str(body.get("patient_id") or "").strip()
        pmob = str(body.get("patient_mobile") or "").strip()
        existing = None
        if pid:
            existing = self.db.get_patient(hospital_id, pid)
        elif pmob:
            mob_d = "".join(c for c in pmob if c.isdigit())[-10:]
            if len(mob_d) >= 7:
                m_hits = [p for p in self.db.lookup_patients(hospital_id, mob_d, limit=5) if p.get("mobile_digits") == mob_d]
                if m_hits:
                    existing = m_hits[0]
        if existing is None and pname:
            matches = [
                p for p in self.db.lookup_patients(hospital_id, pname, limit=5)
                if p.get("patient_name", "").strip().lower() == pname.lower()
            ]
            if matches:
                existing = matches[0]

        rec = dict(body)
        if existing:
            rec["patient_id"] = existing["patient_id"]
            rec["patient_name"] = existing["patient_name"]
            if not pmob and existing.get("mobile_number"):
                pmob = existing["mobile_number"]
            if not str(rec.get("known_conditions") or "").strip():
                rec["known_conditions"] = existing.get("known_conditions", "")
            if not str(rec.get("current_medications") or "").strip():
                rec["current_medications"] = existing.get("current_medications", "")
            rec["prior_visits"] = list(existing.get("visit_history") or [])
        if body.get("uploaded_doc"):
            rec["uploaded_doc"] = body.get("uploaded_doc")
        elif existing and existing.get("uploaded_documents"):
            rec["uploaded_doc"] = existing["uploaded_documents"][0]

        t0 = time.perf_counter()
        result = self.engine.predict_one(rec)
        result["inference_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        result["raw_record"] = rec
        result["patient_id"] = existing["patient_id"] if existing else pid
        result["patient_name"] = pname or (existing["patient_name"] if existing else "Walk-In Patient")
        result["patient_mobile"] = pmob
        result["is_returning"] = existing is not None
        result["prior_visits"] = list(existing.get("visit_history") or []) if existing else []
        result["uploaded_documents"] = list(existing.get("uploaded_documents") or []) if existing else []
        return result

    def _build_queue_item_from_prediction(
        self,
        raw_record: Dict[str, Any],
        pred: Dict[str, Any],
        patient_doc: Dict[str, Any],
        final_level: Any = None,
        final_dept: str | None = None,
        is_deteriorated: bool = False,
        is_new: bool = True,
        vitals_verified: bool = True,
        enrollment_mode: str = "nurse_station",
        nurse_override: bool = False,
    ) -> Dict[str, Any]:
        self._seq_counter += 1
        lvl = _norm_level(final_level if final_level is not None else pred["triage_level"])
        dept = str(final_dept if final_dept is not None else (pred.get("department") or ""))
        if str(lvl).upper() == "ABSTAIN":
            dept = "Nurse Re-Assessment"
        elif not dept:
            dept = "Emergency/Casualty" if str(lvl) in ("1", "2") else "General Medicine"

        red_flags = list(pred.get("red_flags") or [])
        age_y = raw_record.get("age_years")
        age_m = raw_record.get("age_months")
        age_exact = float(age_m) / 12.0 if age_m is not None else float(age_y or 0)

        esc_actions = pred.get("escalation_actions") or _build_escalation_actions(lvl, red_flags, age_exact)
        if final_level is not None:
            esc_actions = _build_escalation_actions(lvl, red_flags, age_exact)

        return {
            "seq": self._seq_counter,
            "visit_id": str(raw_record.get("visit_id") or pred["visit_id"]),
            "patient_id": patient_doc["patient_id"],
            "patient_name": patient_doc["patient_name"],
            "patient_mobile": str(patient_doc.get("mobile_number") or raw_record.get("patient_mobile") or ""),
            "triage_level": lvl,
            "department": dept,
            "chief_complaint": str(raw_record.get("chief_complaint") or "—")[:160],
            "age_years": int(age_y) if age_y is not None else 35,
            "sex": str(raw_record.get("sex") or "Other"),
            "vitals_summary": str(pred.get("vitals_summary") or "BP — | HR — | T — | SpO2 —"),
            "cleaned_vitals": dict(pred.get("cleaned_vitals") or {}),
            "section8_checks": list(pred.get("section8_checks") or []),
            "red_flags": red_flags,
            "masking_alerts": list(pred.get("masking_alerts") or []),
            "triggered_rules": [r.get("rule_id", "") for r in (pred.get("triggered_critical_rules") or [])],
            "guided_questions": list(pred.get("guided_questions") or []),
            "confidence": round(float(pred.get("confidence") or 0.9), 2),
            "acuity_score": int(pred.get("acuity_score") or 30),
            "doctor_brief": dict(pred.get("doctor_brief") or {}),
            "level_reasoning": dict(pred.get("level_reasoning") or {}),
            "prescription_analysis": pred.get("prescription_analysis"),
            "rx_impact_comparison": pred.get("rx_impact_comparison"),
            "medicine_validations": list(pred.get("medicine_validations") or []),
            "condition_intelligence": pred.get("condition_intelligence"),
            "history_impact": pred.get("history_impact"),
            "is_deteriorated": is_deteriorated,
            "is_new": is_new,
            "vitals_verified": vitals_verified,
            "counter_verified": False,
            "verified_at": "",
            "verified_method": "",
            "enrollment_mode": enrollment_mode,
            "nurse_override": nurse_override,
            "wait_elapsed_min": 0.0,
            "escalation_actions": esc_actions,
            "added_ts": _now_iso(),
            "raw_record": dict(raw_record),
        }

    def add_to_queue(self, hospital_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        raw_rec = dict(body.get("raw_record") or body)
        pred = body.get("prediction")
        if not pred:
            pred = self.engine.predict_one(SimulatedStreamAdapter.from_single_patient(raw_rec))
        vid = str(body.get("visit_id") or raw_rec.get("visit_id") or pred["visit_id"])
        raw_rec["visit_id"] = vid

        patient_doc = self.db.resolve_or_create_patient(
            hospital_id=hospital_id,
            patient_name=str(body.get("patient_name") or raw_rec.get("patient_name") or pred.get("patient_name") or "Walk-In Patient"),
            patient_id=str(body.get("patient_id") or raw_rec.get("patient_id") or pred.get("patient_id") or ""),
            mobile_number=str(body.get("patient_mobile") or raw_rec.get("patient_mobile") or pred.get("patient_mobile") or ""),
            age_years=raw_rec.get("age_years", 35),
            age_months=raw_rec.get("age_months"),
            sex=str(raw_rec.get("sex") or "M"),
            pregnant=str(raw_rec.get("pregnant") or ""),
            known_conditions=str(raw_rec.get("known_conditions") or ""),
            current_medications=str(raw_rec.get("current_medications") or ""),
            uploaded_doc=body.get("uploaded_doc"),
        )

        enr_mode = str(body.get("enrollment_mode") or "nurse_station")
        v_verified = bool(body.get("vitals_verified", enr_mode != "self_kiosk"))
        item = self._build_queue_item_from_prediction(
            raw_record=raw_rec,
            pred=pred,
            patient_doc=patient_doc,
            final_level=body.get("final_triage_level", body.get("triage_level")),
            final_dept=body.get("final_department", body.get("department")),
            is_deteriorated=False,
            is_new=True,
            vitals_verified=v_verified,
            enrollment_mode=enr_mode,
            nurse_override=bool(body.get("overridden", False)),
        )
        self.db.record_patient_visit(
            hospital_id,
            patient_doc,
            {
                "visit_id": vid,
                "timestamp": item["added_ts"],
                "chief_complaint": item["chief_complaint"],
                "vitals_summary": item["vitals_summary"],
                "triage_level": str(item["triage_level"]),
                "acuity_score": item["acuity_score"],
                "department": item["department"],
                "red_flags": item["red_flags"],
                "doctor_brief_headline": item["doctor_brief"].get("headline", ""),
                "action_taken": "Self-Check-In Kiosk (Pending Vitals)" if not v_verified else ("Nurse Override" if body.get("overridden") else "Confirmed to Queue"),
            },
        )

        with self._queue_lock:
            for existing in self.db.store.list_queue(hospital_id):
                if existing.get("is_new"):
                    existing["is_new"] = False
                    self.db.store.upsert_queue_item(hospital_id, existing["visit_id"], existing)
            self._hosp_seen(hospital_id).pop(vid, None)
            self.db.store.upsert_queue_item(hospital_id, vid, item)
            ev_text = (
                f"Self-Check-In Kiosk enrolled {_level_label(item['triage_level'])} (Vitals Pending)"
                if not v_verified
                else (
                    f"Nurse override -> {_level_label(item['triage_level'])} ({item['department']})"
                    if body.get("overridden")
                    else f"Confirmed {_level_label(item['triage_level'])} -> {item['department']}"
                )
            )
            self._append_timeline(hospital_id, vid, ev_text, ts=item["added_ts"])
        return self.get_queue_payload(hospital_id)

    def rush_append_five(self, hospital_id: str, count: int = 5) -> Dict[str, Any]:
        batch_n = max(1, min(50, int(count or 5)))
        with self._stream_lock:
            cursor = self._rush_cursor_by_hosp.get(hospital_id, 13 if len(self._test_records) > 20 else 0)
            recs: List[Dict[str, Any]] = []
            for idx in range(batch_n):
                rec = dict(self._test_records[cursor])
                rec["patient_name"] = _STREAM_NAMES[(cursor + idx) % len(_STREAM_NAMES)]
                recs.append(rec)
                cursor = (cursor + 1) % len(self._test_records)
            self._rush_cursor_by_hosp[hospital_id] = cursor

        scored = [
            self.engine.predict_one(
                SimulatedStreamAdapter.from_single_patient(r),
                include_rx_comparison=(batch_n <= 10),
            )
            for r in recs
        ]
        with self._queue_lock:
            existing_rows = self.db.store.list_queue(hospital_id)
            existing_ids = {x["visit_id"] for x in existing_rows}
            for ex in existing_rows:
                if ex.get("is_new"):
                    ex["is_new"] = False
                    self.db.store.upsert_queue_item(hospital_id, ex["visit_id"], ex)

            for rec, pred in zip(recs, scored):
                vid = str(rec["visit_id"])
                if vid in existing_ids:
                    vid = f"{vid}-{self._seq_counter + 1}"
                    rec["visit_id"] = vid
                existing_ids.add(vid)
                pdoc = self.db.resolve_or_create_patient(
                    hospital_id=hospital_id,
                    patient_name=rec["patient_name"],
                    age_years=rec.get("age_years", 35),
                    age_months=rec.get("age_months"),
                    sex=str(rec.get("sex") or "M"),
                    pregnant=str(rec.get("pregnant") or ""),
                    known_conditions=str(rec.get("known_conditions") or ""),
                    current_medications=str(rec.get("current_medications") or ""),
                )
                item = self._build_queue_item_from_prediction(rec, pred, pdoc, is_new=True, enrollment_mode="crowd_stream")
                self.db.record_patient_visit(
                    hospital_id,
                    pdoc,
                    {
                        "visit_id": vid,
                        "timestamp": item["added_ts"],
                        "chief_complaint": item["chief_complaint"],
                        "vitals_summary": item["vitals_summary"],
                        "triage_level": str(item["triage_level"]),
                        "acuity_score": item["acuity_score"],
                        "department": item["department"],
                        "red_flags": item["red_flags"],
                        "doctor_brief_headline": item["doctor_brief"].get("headline", ""),
                        "action_taken": "Stream Intake",
                    },
                )
                self._hosp_seen(hospital_id).pop(vid, None)
                self.db.store.upsert_queue_item(hospital_id, vid, item)
                self._append_timeline(
                    hospital_id,
                    vid,
                    f"Stream intake triaged as {_level_label(item['triage_level'])} ({item['department']})",
                    ts=item["added_ts"],
                )
        return self.get_queue_payload(hospital_id)

    def deteriorate_patient(
        self,
        hospital_id: str,
        visit_id: str,
        new_spo2: float = 88.0,
        new_note: str = "sudden breathlessness / confusion",
    ) -> Dict[str, Any]:
        with self._queue_lock:
            rows = self.db.store.list_queue(hospital_id)
            target = next((x for x in rows if x["visit_id"] == visit_id), None)
            if target is None:
                return self.get_queue_payload(hospital_id)
            raw_rec = dict(target.get("raw_record") or {"visit_id": visit_id, "age_years": target.get("age_years", 45), "sex": target.get("sex", "M")})
            raw_rec["spo2_pct"] = float(new_spo2)
            base_cc = str(raw_rec.get("chief_complaint") or "").strip()
            raw_rec["chief_complaint"] = f"{base_cc}; DETERIORATION: {new_note}".strip("; ")

        pred = self.engine.predict_one(SimulatedStreamAdapter.from_single_patient(raw_rec))
        pdoc = self.db.get_patient(hospital_id, str(target.get("patient_id") or "")) or {
            "patient_id": str(target.get("patient_id") or visit_id),
            "patient_name": str(target.get("patient_name") or "Patient"),
        }
        updated_item = self._build_queue_item_from_prediction(
            raw_record=raw_rec, pred=pred, patient_doc=pdoc, is_deteriorated=True, is_new=True
        )
        with self._queue_lock:
            for ex in self.db.store.list_queue(hospital_id):
                if ex["visit_id"] != visit_id and ex.get("is_new"):
                    ex["is_new"] = False
                    self.db.store.upsert_queue_item(hospital_id, ex["visit_id"], ex)
            self.db.store.upsert_queue_item(hospital_id, visit_id, updated_item)
            self._append_timeline(
                hospital_id,
                visit_id,
                f"Vitals dropped (SpO2 {new_spo2:.0f}%: {new_note}) -> Escalated to {_level_label(updated_item['triage_level'])}",
            )

        audit_entry = {
            "logged_at_utc": _now_iso(),
            "event_type": "DETERIORATION_ESCALATION",
            "visit_id": visit_id,
            "patient_id": pdoc["patient_id"],
            "patient_name": pdoc["patient_name"],
            "nurse_id": "Waiting_Room_Monitor",
            "source_type": "queue_deterioration",
            "system_triage_level": str(target["triage_level"]),
            "system_department": str(target["department"]),
            "system_red_flags": updated_item["red_flags"],
            "triggered_rule_ids": updated_item["triggered_rules"],
            "final_triage_level": str(updated_item["triage_level"]),
            "final_department": updated_item["department"],
            "overridden": True,
            "override_reason": f"SpO2 dropped to {new_spo2:.0f}% ({new_note})",
            "confidence": updated_item["confidence"],
        }
        self.db.store.append_audit(hospital_id, audit_entry)
        self.audit.log_decision(audit_entry)
        return self.get_queue_payload(hospital_id)

    def record_escalation_action(self, hospital_id: str, visit_id: str, action: str) -> Dict[str, Any]:
        action_norm = action.strip().lower()
        spec_label = "Dr. Rao — On-Call Anaesthesia / Emergency Physician (ETA 4 min)"
        with self._queue_lock:
            rows = self.db.store.list_queue(hospital_id)
            target = next((x for x in rows if x["visit_id"] == visit_id), None)
            if target and target.get("escalation_actions", {}).get("specialist_label"):
                spec_label = target["escalation_actions"]["specialist_label"]
            if action_norm == "blood_bank":
                if target:
                    target.setdefault("escalation_actions", {})["blood_bank_notified"] = True
                    self.db.store.upsert_queue_item(hospital_id, visit_id, target)
                msg = "Blood Bank Pre-Alert Sent (O- / Cross-Match Prep)"
                evt = "BLOOD_BANK_ALERT"
            else:
                if target:
                    target.setdefault("escalation_actions", {})["specialist_notified"] = True
                    self.db.store.upsert_queue_item(hospital_id, visit_id, target)
                msg = f"On-Call Specialist Pinged — {spec_label}"
                evt = "SPECIALIST_PING"
            self._append_timeline(hospital_id, visit_id, msg)

        audit_entry = {
            "logged_at_utc": _now_iso(),
            "event_type": evt,
            "visit_id": visit_id,
            "patient_id": target.get("patient_id", "") if target else "",
            "patient_name": target.get("patient_name", "") if target else "",
            "nurse_id": "Nurse_Desk_01",
            "source_type": "escalation_action",
            "system_triage_level": str(target["triage_level"]) if target else "1/2",
            "system_department": str(target["department"]) if target else "Emergency/Casualty",
            "final_triage_level": str(target["triage_level"]) if target else "1/2",
            "final_department": str(target["department"]) if target else "Emergency/Casualty",
            "overridden": False,
            "override_reason": msg,
            "triggered_rule_ids": list(target.get("triggered_rules") or []) if target else [],
        }
        self.db.store.append_audit(hospital_id, audit_entry)
        self.audit.log_decision(audit_entry)
        payload = self.get_queue_payload(hospital_id)
        payload["action_message"] = msg
        payload["audit_count"] = len(self.db.store.read_audits(hospital_id, 200))
        return payload

    def call_next(self, hospital_id: str, visit_id: str | None = None) -> Dict[str, Any]:
        with self._queue_lock:
            rows = self.db.store.list_queue(hospital_id)
            if not rows:
                return self.get_queue_payload(hospital_id)
            if visit_id:
                removed = [x for x in rows if x["visit_id"] == visit_id]
            else:
                ordered = sorted(rows, key=self._sort_key)
                verified_first = [x for x in ordered if x.get("counter_verified")]
                removed = [verified_first[0] if verified_first else ordered[0]]
            now = _now_iso()
            seen_map = self._hosp_seen(hospital_id)
            for r in removed:
                self.db.store.delete_queue_item(hospital_id, r["visit_id"])
                snap = dict(r)
                snap["seen_ts"] = now
                snap["is_new"] = False
                snap["doctor_status"] = "completed"
                seen_map[str(r["visit_id"])] = snap
                self._append_timeline(
                    hospital_id, str(r["visit_id"]), f"Called into consultation / Marked Seen ({snap.get('department', 'OPD')})", ts=now
                )
        return self.get_queue_payload(hospital_id)

    def connect_to_doctor(
        self,
        hospital_id: str,
        visit_id: str | None = None,
        room: str = "Doctor Room 1",
        staff_name: str = "Doctor_Desk",
    ) -> Tuple[bool, Dict[str, Any]]:
        """Move a strictly QR-verified patient from Live Queue into an active Doctor Consultation Room."""
        err_msg = ""
        room_key = "Doctor Room 2" if "2" in str(room or "") else "Doctor Room 1"
        with self._queue_lock:
            rows = self.db.store.list_queue(hospital_id)
            ordered = sorted(rows, key=self._sort_key)
            if visit_id:
                target = next((x for x in ordered if x["visit_id"] == visit_id), None)
            else:
                verified_only = [x for x in ordered if x.get("counter_verified")]
                target = verified_only[0] if verified_only else None

            if target is None:
                err_msg = "No QR-verified patients waiting! Scan/verify the patient in QR Counter first before Doctor Appointment."
            elif not target.get("counter_verified"):
                err_msg = f"{target['visit_id']} has NOT passed QR Counter Verification yet — verify QR first!"
            else:
                consult_map = self._hosp_consulting(hospital_id)
                if room_key in consult_map:
                    # Auto-pick free room if requested room is occupied
                    alt = "Doctor Room 2" if room_key == "Doctor Room 1" else "Doctor Room 1"
                    if alt not in consult_map:
                        room_key = alt
                    else:
                        err_msg = "Both Doctor Rooms are currently consulting. Complete an active consultation first."

            if not err_msg and target is not None:
                now = _now_iso()
                vid = str(target["visit_id"])
                self.db.store.delete_queue_item(hospital_id, vid)
                snap = dict(target)
                snap["doctor_room"] = room_key
                snap["connected_at"] = now
                snap["doctor_status"] = "in_consultation"
                snap["is_new"] = False
                card = self._format_tracker_card(hospital_id, snap, rank=None, is_seen=False)
                card["doctor_room"] = room_key
                card["connected_at"] = now
                card["doctor_status"] = "in_consultation"
                card["status_pill"] = f"In Consultation ({room_key})"
                self._hosp_consulting(hospital_id)[room_key] = card
                self._append_timeline(hospital_id, vid, f"Connected to {room_key} for consultation ({card['department']})", ts=now)

        if err_msg:
            return False, {"ok": False, "error": err_msg, **self.get_queue_payload(hospital_id)}

        audit_entry = {
            "logged_at_utc": _now_iso(),
            "event_type": "DOCTOR_CONNECTED",
            "visit_id": vid,
            "patient_id": card.get("patient_id", ""),
            "patient_name": card.get("patient_name", ""),
            "patient_mobile": card.get("patient_mobile", ""),
            "nurse_id": staff_name,
            "source_type": "doctor_desk",
            "system_triage_level": str(card.get("triage_level", "")),
            "system_department": str(card.get("department", "")),
            "final_triage_level": str(card.get("triage_level", "")),
            "final_department": str(card.get("department", "")),
            "overridden": False,
            "override_reason": f"Connected verified patient to {room_key}",
            "triggered_rule_ids": list(card.get("triggered_rules") or []),
        }
        self.db.store.append_audit(hospital_id, audit_entry)
        self.audit.log_decision(audit_entry)
        payload = self.get_queue_payload(hospital_id)
        payload["ok"] = True
        payload["connected_patient"] = card
        payload["room"] = room_key
        payload["audit_count"] = len(self.db.store.read_audits(hospital_id, 200))
        return True, payload

    def complete_doctor_consultation(
        self,
        hospital_id: str,
        visit_id: str,
        doctor_notes: str = "",
        prescription_notes: str = "",
        staff_name: str = "Doctor_Desk",
    ) -> Dict[str, Any]:
        """Finish consultation from Doctor Room, archive as Seen, and persist clinician notes to patient DB."""
        now = _now_iso()
        completed_card: Optional[Dict[str, Any]] = None
        with self._queue_lock:
            consult_map = self._hosp_consulting(hospital_id)
            room_found = ""
            for rk, c_item in list(consult_map.items()):
                if str(c_item.get("visit_id")) == visit_id:
                    room_found = rk
                    completed_card = consult_map.pop(rk)
                    break
            if completed_card is None:
                # Fallback if completed directly from queue
                rows = self.db.store.list_queue(hospital_id)
                q_match = next((x for x in rows if x["visit_id"] == visit_id), None)
                if q_match:
                    self.db.store.delete_queue_item(hospital_id, visit_id)
                    completed_card = dict(q_match)
            if completed_card is not None:
                completed_card["seen_ts"] = now
                completed_card["doctor_status"] = "completed"
                completed_card["doctor_notes"] = (doctor_notes or "").strip()
                completed_card["prescription_notes"] = (prescription_notes or "").strip()
                self._hosp_seen(hospital_id)[visit_id] = completed_card
                self._append_timeline(
                    hospital_id,
                    visit_id,
                    f"Consultation completed in {room_found or 'Doctor Room'}"
                    + (f" — Notes: {doctor_notes[:60]}" if doctor_notes.strip() else ""),
                    ts=now,
                )

        if completed_card and completed_card.get("patient_id"):
            pdoc = self.db.get_patient(hospital_id, str(completed_card["patient_id"]))
            if pdoc:
                hist = list(pdoc.get("visit_history") or [])
                for hv in hist:
                    if hv.get("visit_id") == visit_id:
                        hv["action_taken"] = "Consultation Completed"
                        if doctor_notes.strip():
                            hv["doctor_notes"] = doctor_notes.strip()
                        if prescription_notes.strip():
                            hv["prescription_notes"] = prescription_notes.strip()
                        break
                pdoc["visit_history"] = hist
                if prescription_notes.strip():
                    existing_m = str(pdoc.get("current_medications") or "").strip()
                    pdoc["current_medications"] = (
                        f"{existing_m}; {prescription_notes.strip()}" if existing_m else prescription_notes.strip()
                    )[:300]
                self.db.store.save_patient(pdoc)

        audit_entry = {
            "logged_at_utc": now,
            "event_type": "CONSULTATION_COMPLETED",
            "visit_id": visit_id,
            "patient_id": str(completed_card.get("patient_id") or "") if completed_card else "",
            "patient_name": str(completed_card.get("patient_name") or "") if completed_card else "",
            "nurse_id": staff_name,
            "source_type": "doctor_desk",
            "system_triage_level": str(completed_card.get("triage_level") or "") if completed_card else "",
            "system_department": str(completed_card.get("department") or "") if completed_card else "",
            "final_triage_level": str(completed_card.get("triage_level") or "") if completed_card else "",
            "final_department": str(completed_card.get("department") or "") if completed_card else "",
            "overridden": False,
            "override_reason": f"Doctor consultation completed" + (f" | Rx/Notes: {doctor_notes or prescription_notes}" if (doctor_notes or prescription_notes) else ""),
            "triggered_rule_ids": list(completed_card.get("triggered_rules") or []) if completed_card else [],
        }
        self.db.store.append_audit(hospital_id, audit_entry)
        self.audit.log_decision(audit_entry)
        payload = self.get_queue_payload(hospital_id)
        payload["ok"] = True
        payload["audit_count"] = len(self.db.store.read_audits(hospital_id, 200))
        return payload

    def override_queue_item(
        self,
        hospital_id: str,
        visit_id: str,
        final_level: Any,
        final_department: str,
        reason: str = "Manual Nurse Override",
        nurse_id: str = "Nurse_Desk_01",
    ) -> Dict[str, Any]:
        lvl = _norm_level(final_level)
        dept = "Nurse Re-Assessment" if str(lvl).upper() == "ABSTAIN" else (str(final_department or "").strip() or "General Medicine")
        with self._queue_lock:
            rows = self.db.store.list_queue(hospital_id)
            target = next((x for x in rows if x["visit_id"] == visit_id), None)
            if target is None:
                return self.get_queue_payload(hospital_id)
            sys_lvl = str(target["triage_level"])
            sys_dept = str(target["department"])
            target["triage_level"] = lvl
            target["department"] = dept
            target["nurse_override"] = True
            target["vitals_verified"] = True
            target["escalation_actions"] = _build_escalation_actions(
                lvl, list(target.get("red_flags") or []), float(target.get("age_years") or 35)
            )
            self.db.store.upsert_queue_item(hospital_id, visit_id, target)
            self._append_timeline(
                hospital_id, visit_id, f"Manual Override: {_level_label(sys_lvl)} -> {_level_label(lvl)} ({dept}) | {reason}"
            )

        audit_entry = {
            "logged_at_utc": _now_iso(),
            "event_type": "NURSE_OVERRIDE",
            "visit_id": visit_id,
            "patient_id": str(target.get("patient_id") or ""),
            "patient_name": str(target.get("patient_name") or ""),
            "nurse_id": nurse_id,
            "source_type": "live_queue_override",
            "system_triage_level": sys_lvl,
            "system_department": sys_dept,
            "system_red_flags": list(target.get("red_flags") or []),
            "triggered_rule_ids": list(target.get("triggered_rules") or []),
            "final_triage_level": str(lvl),
            "final_department": dept,
            "overridden": True,
            "override_reason": reason or "Manual Nurse Override",
            "confidence": float(target.get("confidence") or 0.9),
        }
        self.db.store.append_audit(hospital_id, audit_entry)
        self.audit.log_decision(audit_entry)
        payload = self.get_queue_payload(hospital_id)
        payload["audit_count"] = len(self.db.store.read_audits(hospital_id, 200))
        return payload

    def age_queue_wait(self, hospital_id: str, minutes: float = 20.0) -> Dict[str, Any]:
        inc = max(1.0, float(minutes or 20.0))
        with self._queue_lock:
            for item in self.db.store.list_queue(hospital_id):
                item["wait_elapsed_min"] = float(item.get("wait_elapsed_min") or 0.0) + inc
                self.db.store.upsert_queue_item(hospital_id, item["visit_id"], item)
        return self.get_queue_payload(hospital_id)

    def reset_queue(self, hospital_id: str) -> Dict[str, Any]:
        with self._queue_lock:
            self.db.store.clear_queue(hospital_id)
            self._seen_by_hosp.pop(hospital_id, None)
            self._consulting_by_hosp.pop(hospital_id, None)
            self._timelines_by_hosp.pop(hospital_id, None)
        return self.get_queue_payload(hospital_id)

    def _format_tracker_card(
        self,
        hospital_id: str,
        item: Dict[str, Any],
        rank: int | None,
        is_seen: bool = False,
        est_wait_override: float | None = None,
    ) -> Dict[str, Any]:
        vid = str(item["visit_id"])
        pid = str(item.get("patient_id") or vid)
        lvl = _norm_level(item["triage_level"])
        lvl_str = str(lvl).upper()
        dept = str(item.get("department") or "Nurse Desk")
        esc = dict(item.get("escalation_actions") or _build_escalation_actions(lvl, item.get("red_flags") or [], float(item.get("age_years") or 35)))

        est_wait = 0.0 if is_seen else (float(est_wait_override) if est_wait_override is not None else 0.0)
        if is_seen:
            status_pill = "In Consultation / Seen"
        elif esc.get("blood_bank_notified"):
            status_pill = "Blood Bank Alerted"
        elif esc.get("specialist_notified"):
            status_pill = f"Escalated #{rank}"
        elif item.get("is_deteriorated"):
            status_pill = f"Deteriorated #{rank}"
        elif lvl_str == "ABSTAIN":
            status_pill = f"Needs Nurse #{rank}"
        else:
            status_pill = f"Waiting #{rank}"

        raw_rec = dict(item.get("raw_record") or {})
        cleaned = dict(item.get("cleaned_vitals") or {})
        checks = list(item.get("section8_checks") or [])
        if not checks and raw_rec:
            esc_dict = evaluate_escalation(normalize_intake_record(raw_rec, source_type="tracker")).to_dict()
            cleaned = esc_dict["cleaned_vitals"]
            checks = filter_tailored_checks(rec=raw_rec, esc_dict=esc_dict, raw_checks=_build_section8_checklist(esc_dict))

        pdoc = self.db.get_patient(hospital_id, pid) or {}
        tmap = self._timelines_by_hosp.get(hospital_id, {})
        qr_tok = _sign_qr_token(vid, lvl, dept)
        return {
            "visit_id": vid,
            "patient_id": pid,
            "patient_name": str(item.get("patient_name") or pdoc.get("patient_name") or "Walk-In Patient"),
            "patient_mobile": str(item.get("patient_mobile") or pdoc.get("mobile_number") or ""),
            "visit_history": list(pdoc.get("visit_history") or []),
            "uploaded_documents": list(pdoc.get("uploaded_documents") or []),
            "rank": rank,
            "triage_level": lvl,
            "triage_label": _level_label(lvl),
            "department": dept,
            "chief_complaint": str(item.get("chief_complaint") or "—"),
            "age_years": item.get("age_years") if item.get("age_years") is not None else 35,
            "sex": str(item.get("sex") or "Other"),
            "vitals_summary": str(item.get("vitals_summary") or "BP — | HR — | T — | SpO2 —"),
            "raw_record": raw_rec,
            "cleaned_vitals": cleaned,
            "section8_checks": checks,
            "red_flags": list(item.get("red_flags") or []),
            "masking_alerts": list(item.get("masking_alerts") or []),
            "triggered_rules": list(item.get("triggered_rules") or []),
            "guided_questions": list(item.get("guided_questions") or []),
            "confidence": round(float(item.get("confidence") or 0.9), 2),
            "acuity_score": int(item.get("acuity_score") or 30),
            "doctor_brief": dict(item.get("doctor_brief") or {}),
            "prescription_analysis": item.get("prescription_analysis"),
            "rx_impact_comparison": item.get("rx_impact_comparison"),
            "medicine_validations": list(item.get("medicine_validations") or []),
            "condition_intelligence": item.get("condition_intelligence"),
            "history_impact": item.get("history_impact"),
            "estimated_wait_min": est_wait,
            "is_emergency": lvl_str in ("1", "2", "ABSTAIN"),
            "is_deteriorated": bool(item.get("is_deteriorated", False)),
            "is_seen": is_seen,
            "counter_verified": bool(item.get("counter_verified", False)),
            "doctor_room": str(item.get("doctor_room") or ""),
            "doctor_status": str(item.get("doctor_status") or ("completed" if is_seen else ("cleared_waiting" if item.get("counter_verified") else "pending_qr"))),
            "doctor_notes": str(item.get("doctor_notes") or ""),
            "verified_at": str(item.get("verified_at") or ""),
            "verified_method": str(item.get("verified_method") or ""),
            "status_pill": status_pill,
            "escalation_actions": esc,
            "timeline": list(tmap.get(vid) or [{"ts": str(item.get("added_ts") or _now_iso()), "event": f"Triaged as {_level_label(lvl)}"}]),
            "qr_token": qr_tok,
            "qr_matrix": _build_qr_matrix(qr_tok),
            "added_ts": str(item.get("added_ts") or _now_iso()),
            "seen_ts": str(item.get("seen_ts") or ""),
        }

    def get_tracker_payload(self, hospital_id: str) -> Dict[str, Any]:
        with self._queue_lock:
            patients: List[Dict[str, Any]] = []
            for room_k, c_card in self._hosp_consulting(hospital_id).items():
                c_copy = dict(c_card)
                c_copy["status_pill"] = f"In Consultation ({room_k})"
                patients.append(c_copy)
            ordered = sorted(self.db.store.list_queue(hospital_id), key=self._sort_key)
            wait_estimates = compute_queue_wait_times(ordered)
            for idx, it in enumerate(ordered):
                patients.append(
                    self._format_tracker_card(
                        hospital_id, it, rank=idx + 1, is_seen=False, est_wait_override=wait_estimates[idx]
                    )
                )
            seen_items = sorted(
                self._hosp_seen(hospital_id).values(),
                key=lambda x: str(x.get("seen_ts") or ""),
                reverse=True,
            )
            for s in seen_items:
                patients.append(self._format_tracker_card(hospital_id, s, rank=None, is_seen=True))

        counts = {
            "all": len(patients),
            "critical": sum(1 for p in patients if (not p["is_seen"]) and str(p["triage_level"]) in ("1", "2")),
            "abstain": sum(1 for p in patients if (not p["is_seen"]) and str(p["triage_level"]).upper() == "ABSTAIN"),
            "waiting": sum(1 for p in patients if (not p["is_seen"]) and str(p["triage_level"]) in ("3", "4", "5")),
            "deteriorated": sum(1 for p in patients if p["is_deteriorated"]),
            "seen": sum(1 for p in patients if p["is_seen"]),
        }
        return {"patients": patients, "counts": counts}

    def update_patient_vitals(self, hospital_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Dynamically update a patient's vitals/symptoms in Tracker and re-run TriageEngine + Prior-Delta."""
        vid = str(body.get("visit_id") or "").strip()
        with self._queue_lock:
            rows = self.db.store.list_queue(hospital_id)
            target = next((x for x in rows if x["visit_id"] == vid), None)
            if target is None:
                return {"ok": False, "error": f"Visit {vid} not found in active queue."}
            raw_rec = dict(target.get("raw_record") or {"visit_id": vid, "age_years": target.get("age_years", 35), "sex": target.get("sex", "M")})
            for fld in ("bp_systolic", "bp_diastolic", "pulse_bpm", "temp_c", "spo2_pct"):
                if body.get(fld) not in (None, ""):
                    raw_rec[fld] = float(body[fld])
            note = str(body.get("note") or "").strip()
            if note:
                base_cc = str(raw_rec.get("chief_complaint") or "").strip()
                raw_rec["chief_complaint"] = f"{base_cc}; {note}".strip("; ")
            pdoc = self.db.get_patient(hospital_id, str(target.get("patient_id") or ""))
            if pdoc:
                raw_rec["prior_visits"] = list(pdoc.get("visit_history") or [])
                if pdoc.get("uploaded_documents") and not raw_rec.get("uploaded_doc"):
                    raw_rec["uploaded_doc"] = pdoc["uploaded_documents"][0]

        pred = self.engine.predict_one(raw_rec)
        pdoc_safe = pdoc or {
            "patient_id": str(target.get("patient_id") or vid),
            "patient_name": str(target.get("patient_name") or "Patient"),
            "mobile_number": str(target.get("patient_mobile") or ""),
        }
        is_det = str(pred["triage_level"]) in ("1", "2") and str(target.get("triage_level")) not in ("1", "2")
        updated = self._build_queue_item_from_prediction(
            raw_record=raw_rec,
            pred=pred,
            patient_doc=pdoc_safe,
            is_deteriorated=is_det or bool(target.get("is_deteriorated")),
            is_new=True,
            vitals_verified=True,
        )
        updated["counter_verified"] = bool(target.get("counter_verified", False))
        updated["verified_at"] = str(target.get("verified_at") or "")
        updated["verified_method"] = str(target.get("verified_method") or "")
        with self._queue_lock:
            self.db.store.upsert_queue_item(hospital_id, vid, updated)
            self._append_timeline(
                hospital_id,
                vid,
                f"Live Vitals Updated ({updated['vitals_summary']}) -> {_level_label(updated['triage_level'])} (Acuity {updated['acuity_score']}/100)",
            )
        return {"ok": True, **self.get_queue_payload(hospital_id), "tracker": self.get_tracker_payload(hospital_id)}

    def analyze_history_context_preview(self, hospital_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Real-time pre-triage intelligence analyzing entered previous conditions & returning patient delta."""
        pname = str(body.get("patient_name") or "").strip()
        pid = str(body.get("patient_id") or "").strip()
        pmob = str(body.get("patient_mobile") or "").strip()
        existing = None
        if pid:
            existing = self.db.get_patient(hospital_id, pid)
        if existing is None and (pname or pmob):
            for c in self.db.lookup_patients(hospital_id, pmob or pname, limit=5):
                if (pname and str(c.get("patient_name", "")).strip().lower() == pname.lower()) or (
                    pmob and len("".join(ch for ch in pmob if ch.isdigit())) >= 10 and str(c.get("mobile_digits", "")) == "".join(ch for ch in pmob if ch.isdigit())[-10:]
                ):
                    existing = c
                    break

        rec = normalize_intake_record(body, source_type="context_preview")
        esc_dict = evaluate_escalation(rec).to_dict()
        cv = esc_dict.get("cleaned_vitals") or {}
        age = float(cv.get("age_years_exact") or 35.0)
        cond_str = str(body.get("known_conditions") or "").strip() or (existing.get("known_conditions", "") if existing else "")
        med_str = str(body.get("current_medications") or "").strip() or (existing.get("current_medications", "") if existing else "")
        cc_str = str(body.get("chief_complaint") or "")
        uploaded_doc = body.get("uploaded_doc") if isinstance(body.get("uploaded_doc"), dict) else None
        if uploaded_doc is None and existing and existing.get("uploaded_documents"):
            uploaded_doc = existing["uploaded_documents"][0]

        cond_intel = evaluate_previous_condition_intelligence(
            conds_raw=cond_str, meds_raw=med_str, uploaded_doc=uploaded_doc, cc_raw=cc_str, cv=cv, age=age
        )
        med_vals, med_boost, _ = evaluate_medicine_validations(
            meds_raw=med_str, conds_raw=cond_str, uploaded_doc=uploaded_doc, cc_raw=cc_str, cv=cv, age=age
        )
        prior_visits = list(existing.get("visit_history") or []) if existing else []
        hx_impact = compute_prior_history_delta(prior_visits, cv, cc_str)
        return {
            "ok": True,
            "condition_intelligence": cond_intel,
            "medicine_validations": med_vals,
            "history_impact": hx_impact,
            "matched_patient": {
                "patient_id": existing["patient_id"],
                "patient_name": existing["patient_name"],
                "visit_count": len(prior_visits),
            } if existing else None,
        }

    def verify_qr(
        self,
        hospital_id: str,
        raw_token: str,
        mark_verified: bool = True,
        verifier_name: str = "Counter_Desk",
        method: str = "",
    ) -> Dict[str, Any]:
        token_text = (raw_token or "").strip()
        if not token_text:
            return {"valid": False, "legitimate": False, "counter_verified": False, "status": "UNRECOGNIZED", "message": "Enter a QR token JSON, Visit ID, or Mobile Number.", "patient": None}

        claims: Dict[str, Any] | None = None
        lookup_vid = token_text
        if token_text.startswith("{"):
            try:
                parsed = json.loads(token_text)
                if not isinstance(parsed, dict):
                    raise ValueError("Token must be a JSON object")
            except Exception:  # noqa: BLE001
                return {"valid": False, "legitimate": False, "counter_verified": False, "status": "TAMPERED", "message": "Malformed QR token JSON payload.", "patient": None}
            if not _verify_qr_signature(parsed):
                tamper_entry = {
                    "logged_at_utc": _now_iso(),
                    "event_type": "COUNTER_QR_TAMPERED",
                    "visit_id": str(parsed.get("visit_id") or "UNKNOWN"),
                    "patient_id": "",
                    "patient_name": "Counter Security Alert",
                    "nurse_id": verifier_name,
                    "source_type": "counter_portal",
                    "system_triage_level": str(parsed.get("triage_level") or ""),
                    "system_department": str(parsed.get("department") or ""),
                    "final_triage_level": "REJECTED",
                    "final_department": "",
                    "overridden": False,
                    "override_reason": f"Tampered QR checksum rejected at counter ({parsed.get('visit_id', 'unknown')})",
                    "triggered_rule_ids": [],
                }
                self.db.store.append_audit(hospital_id, tamper_entry)
                self.audit.log_decision(tamper_entry)
                return {
                    "valid": False,
                    "legitimate": False,
                    "counter_verified": False,
                    "status": "TAMPERED",
                    "message": f"Invalid checksum for {parsed.get('visit_id', 'unknown')}. Token may have been altered.",
                    "patient": None,
                    "token_claims": parsed,
                    "audit_count": len(self.db.store.read_audits(hospital_id, 200)),
                }
            claims = parsed
            lookup_vid = str(parsed.get("visit_id") or "").strip()

        lookup_digits = "".join(c for c in lookup_vid if c.isdigit())[-10:] if not claims else ""
        used_method = method or ("QR_SCAN" if claims else ("MOBILE_LOOKUP" if len(lookup_digits) >= 7 else "VISIT_ID"))

        def _matches_item(it: Dict[str, Any]) -> bool:
            if str(it.get("visit_id", "")).upper() == lookup_vid.upper():
                return True
            if len(lookup_digits) >= 7:
                it_digits = "".join(c for c in str(it.get("patient_mobile") or "") if c.isdigit())[-10:]
                if it_digits and it_digits == lookup_digits:
                    return True
            return False

        def _log_counter_pass(card_obj: Dict[str, Any]) -> int:
            entry = {
                "logged_at_utc": _now_iso(),
                "event_type": "COUNTER_QR_VERIFIED",
                "visit_id": str(card_obj.get("visit_id") or ""),
                "patient_id": str(card_obj.get("patient_id") or ""),
                "patient_name": str(card_obj.get("patient_name") or ""),
                "patient_mobile": str(card_obj.get("patient_mobile") or ""),
                "nurse_id": verifier_name,
                "source_type": "counter_portal",
                "system_triage_level": str(card_obj.get("triage_level") or ""),
                "system_department": str(card_obj.get("department") or ""),
                "final_triage_level": str(card_obj.get("triage_level") or ""),
                "final_department": str(card_obj.get("department") or ""),
                "overridden": False,
                "override_reason": f"Legitimate patient verified at OPD counter via {used_method}",
                "triggered_rule_ids": list(card_obj.get("triggered_rules") or []),
            }
            self.db.store.append_audit(hospital_id, entry)
            self.audit.log_decision(entry)
            return len(self.db.store.read_audits(hospital_id, 200))

        with self._queue_lock:
            ordered = sorted(self.db.store.list_queue(hospital_id), key=self._sort_key)
            for idx, it in enumerate(ordered):
                if _matches_item(it):
                    was_verified = bool(it.get("counter_verified"))
                    now_v = _now_iso()
                    if mark_verified and not was_verified:
                        it["counter_verified"] = True
                        it["verified_at"] = now_v
                        it["verified_method"] = used_method
                        self.db.store.upsert_queue_item(hospital_id, it["visit_id"], it)
                        self._append_timeline(
                            hospital_id, it["visit_id"], f"Counter Verification PASSED ({used_method}) — Marked Legitimate", ts=now_v
                        )
                    card = self._format_tracker_card(hospital_id, it, rank=idx + 1, is_seen=False)
                    aud_cnt = (
                        _log_counter_pass(card)
                        if (mark_verified and not was_verified)
                        else len(self.db.store.read_audits(hospital_id, 200))
                    )
                    msg = (
                        f"ALREADY VERIFIED & DONE — Cleared earlier ({card['triage_label']} • {card['department']})."
                        if was_verified
                        else f"LEGITIMATE PATIENT VERIFIED — Removed from verification queue & cleared for {card['department']} (Queue Rank #{idx + 1})."
                    )
                    return {
                        "valid": True,
                        "legitimate": True,
                        "counter_verified": bool(card.get("counter_verified", mark_verified)),
                        "already_verified": was_verified,
                        "verified_method": it.get("verified_method") or used_method,
                        "status": "AUTHENTIC",
                        "message": msg,
                        "patient": card,
                        "token_claims": claims,
                        "audit_count": aud_cnt,
                    }

            for room_k, c_card in self._hosp_consulting(hospital_id).items():
                if _matches_item(c_card):
                    return {
                        "valid": True,
                        "legitimate": True,
                        "counter_verified": True,
                        "already_verified": True,
                        "verified_method": c_card.get("verified_method") or used_method,
                        "status": "AUTHENTIC",
                        "message": f"ALREADY VERIFIED — Currently In Consultation ({room_k}).",
                        "patient": c_card,
                        "token_claims": claims,
                        "audit_count": len(self.db.store.read_audits(hospital_id, 200)),
                    }

            for vid_key, seen_it in self._hosp_seen(hospital_id).items():
                if _matches_item(seen_it) or vid_key.upper() == lookup_vid.upper():
                    if mark_verified:
                        seen_it["counter_verified"] = True
                        seen_it["verified_at"] = _now_iso()
                        seen_it["verified_method"] = used_method
                    card = self._format_tracker_card(hospital_id, seen_it, rank=None, is_seen=True)
                    aud_cnt = _log_counter_pass(card) if mark_verified else len(self.db.store.read_audits(hospital_id, 200))
                    return {
                        "valid": True,
                        "legitimate": True,
                        "counter_verified": True,
                        "verified_method": used_method,
                        "status": "AUTHENTIC",
                        "message": f"Verified Authentic — Patient already called into consultation ({card['department']}).",
                        "patient": card,
                        "token_claims": claims,
                        "audit_count": aud_cnt,
                    }

        audit_hits = [
            e for e in self.db.store.read_audits(hospital_id, 200)
            if str(e.get("visit_id", "")).upper() == lookup_vid.upper()
            or (len(lookup_digits) >= 7 and "".join(c for c in str(e.get("patient_mobile") or "") if c.isdigit())[-10:] == lookup_digits)
        ]
        if audit_hits:
            latest = audit_hits[0]
            lvl = _norm_level(latest.get("final_triage_level", 4))
            dept = str(latest.get("final_department") or "General Medicine")
            qr_tok = _sign_qr_token(str(latest.get("visit_id")), lvl, dept)
            return {
                "valid": True,
                "legitimate": True,
                "counter_verified": True,
                "verified_method": used_method,
                "status": "AUTHENTIC",
                "message": f"Verified Authentic (Archived in Audit Log at {latest.get('logged_at_utc', '')}).",
                "patient": {
                    "visit_id": str(latest.get("visit_id")),
                    "patient_id": str(latest.get("patient_id") or ""),
                    "patient_name": str(latest.get("patient_name") or "Archived Patient"),
                    "patient_mobile": str(latest.get("patient_mobile") or ""),
                    "triage_level": lvl,
                    "triage_label": _level_label(lvl),
                    "department": dept,
                    "chief_complaint": str(latest.get("override_reason") or "Recorded in audit log"),
                    "vitals_summary": "Logged in clinical audit trail",
                    "red_flags": list(latest.get("system_red_flags") or []),
                    "triggered_rules": list(latest.get("triggered_rule_ids") or []),
                    "status_pill": "Audit Archived",
                    "counter_verified": True,
                    "escalation_actions": {"blood_bank_notified": False, "specialist_notified": False},
                    "qr_token": qr_tok,
                    "qr_matrix": _build_qr_matrix(qr_tok),
                },
                "token_claims": claims,
            }

        return {
            "valid": False,
            "legitimate": False,
            "counter_verified": False,
            "status": "UNRECOGNIZED",
            "message": f"Visit '{lookup_vid}' was not found in this hospital's queue or audit store.",
            "patient": None,
            "token_claims": claims,
        }

    def get_counter_log(self, hospital_id: str) -> Dict[str, Any]:
        entries = self.db.store.read_audits(hospital_id, 200)
        ver_entries = [
            e for e in entries if e.get("event_type") in ("COUNTER_QR_VERIFIED", "COUNTER_QR_TAMPERED")
        ][:30]
        ordered = sorted(self.db.store.list_queue(hospital_id), key=self._sort_key)

        pending_list: List[Dict[str, Any]] = []
        verified_map: Dict[str, Dict[str, Any]] = {}
        for idx, it in enumerate(ordered):
            card = self._format_tracker_card(hospital_id, it, rank=idx + 1, is_seen=False)
            if it.get("counter_verified"):
                verified_map[card["visit_id"]] = {
                    **card,
                    "verified_at": str(it.get("verified_at") or it.get("added_ts") or ""),
                    "verified_method": str(it.get("verified_method") or "QR_SCAN"),
                }
            else:
                pending_list.append(card)

        for room_k, c_card in self._hosp_consulting(hospital_id).items():
            verified_map[str(c_card["visit_id"])] = {
                **c_card,
                "verified_at": str(c_card.get("verified_at") or c_card.get("connected_at") or ""),
                "verified_method": str(c_card.get("verified_method") or "QR_SCAN"),
                "is_seen": False,
            }

        for seen_it in self._hosp_seen(hospital_id).values():
            if seen_it.get("counter_verified"):
                card = self._format_tracker_card(hospital_id, seen_it, rank=None, is_seen=True)
                verified_map[card["visit_id"]] = {
                    **card,
                    "verified_at": str(seen_it.get("verified_at") or seen_it.get("seen_ts") or ""),
                    "verified_method": str(seen_it.get("verified_method") or "QR_SCAN"),
                }

        for e in entries:
            if e.get("event_type") == "COUNTER_QR_VERIFIED":
                vid = str(e.get("visit_id") or "")
                if vid and vid not in verified_map:
                    verified_map[vid] = {
                        "visit_id": vid,
                        "patient_id": str(e.get("patient_id") or ""),
                        "patient_name": str(e.get("patient_name") or "Verified Patient"),
                        "patient_mobile": str(e.get("patient_mobile") or ""),
                        "triage_level": e.get("final_triage_level") or "4",
                        "triage_label": _level_label(e.get("final_triage_level") or 4),
                        "department": str(e.get("final_department") or "General Medicine"),
                        "verified_at": str(e.get("logged_at_utc") or ""),
                        "verified_method": str(e.get("override_reason") or "Verified"),
                        "is_seen": True,
                        "counter_verified": True,
                    }

        verified_list = sorted(
            verified_map.values(),
            key=lambda x: str(x.get("verified_at") or ""),
            reverse=True,
        )
        tampered_cnt = sum(1 for e in entries if e.get("event_type") == "COUNTER_QR_TAMPERED")
        return {
            "entries": ver_entries,
            "pending_list": pending_list,
            "verified_list": verified_list,
            "counts": {
                "verified_legitimate": len(verified_list),
                "pending_verification": len(pending_list),
                "tampered_rejected": tampered_cnt,
                "iso_qr_enabled": HAS_QRCODE,
            },
        }

    def decode_qr_frame(
        self,
        hospital_id: str,
        image_base64: str,
        verifier_name: str = "Counter_Desk",
        run_ocr_fallback: bool = True,
        mark_verified: bool = True,
    ) -> Dict[str, Any]:
        """Real-time hybrid QR frame decoder: OpenCV QRCodeDetector -> PyZbar -> WinOCR/Tesseract Pass Reader."""
        raw_b64 = (image_base64 or "").strip()
        if not raw_b64:
            return {"decoded": False, "engine": "none", "message": "Empty frame"}
        suffix = ".jpg"
        if raw_b64.startswith("data:"):
            hdr, _, body = raw_b64.partition(",")
            if "png" in hdr.lower():
                suffix = ".png"
            raw_b64 = body
        try:
            img_bytes = base64.b64decode(raw_b64, validate=False)
        except Exception:  # noqa: BLE001
            return {"decoded": False, "engine": "none", "message": "Invalid base64 image"}
        if len(img_bytes) < 64:
            return {"decoded": False, "engine": "none", "message": "Frame too small"}

        tried: List[str] = []
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                tf.write(img_bytes)
                tmp_path = tf.name

            # Tier 1: OpenCV QRCodeDetector (handles angled/skewed phone screens)
            try:
                import cv2  # type: ignore[import-not-found]
                import numpy as np  # type: ignore[import-not-found]

                tried.append("opencv")
                arr = np.frombuffer(img_bytes, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is not None:
                    det = cv2.QRCodeDetector()
                    candidates = [frame]
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    candidates.append(gray)
                    # Boost contrast for phone screen glare
                    candidates.append(cv2.convertScaleAbs(gray, alpha=1.35, beta=-20))
                    for img_var in candidates:
                        txt, _, _ = det.detectAndDecode(img_var)
                        if txt and txt.strip():
                            ver = self.verify_qr(
                                hospital_id,
                                txt.strip(),
                                mark_verified=mark_verified,
                                verifier_name=verifier_name,
                                method="WEBCAM_OPENCV_QR",
                            )
                            return {
                                "decoded": True,
                                "engine": "opencv_qr",
                                "raw_token": txt.strip(),
                                "verification": ver,
                            }
            except Exception:  # noqa: BLE001
                pass

            # Tier 2: PyZbar + Pillow (if installed)
            try:
                from PIL import Image  # type: ignore[import-not-found]
                from pyzbar.pyzbar import decode as zbar_decode  # type: ignore[import-not-found]

                tried.append("pyzbar")
                with Image.open(tmp_path) as pim:
                    res = zbar_decode(pim)
                    for obj in res or []:
                        txt = (obj.data or b"").decode("utf-8", errors="ignore").strip()
                        if txt:
                            ver = self.verify_qr(
                                hospital_id,
                                txt,
                                mark_verified=mark_verified,
                                verifier_name=verifier_name,
                                method="WEBCAM_PYZBAR_QR",
                            )
                            return {
                                "decoded": True,
                                "engine": "pyzbar_qr",
                                "raw_token": txt,
                                "verification": ver,
                            }
            except Exception:  # noqa: BLE001
                pass
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        # Tier 3: Windows.Media.Ocr / RapidOCR / Tesseract Fallback (reads Pass Visit ID / JSON / Mobile from slip or phone)
        if run_ocr_fallback:
            tried.append("ocr")
            ocr_txt, ocr_eng = ocr_image_base64(image_base64)
            if ocr_txt:
                # 3a. Signed JSON token visible on slip
                json_m = re.search(r'\{[^{}]*"visit_id"\s*:\s*"[^"]+"[^{}]*"checksum"\s*:\s*"[^"]+"[^{}]*\}', ocr_txt)
                if json_m:
                    raw_tok = json_m.group(0)
                    ver = self.verify_qr(
                        hospital_id,
                        raw_tok,
                        mark_verified=mark_verified,
                        verifier_name=verifier_name,
                        method=f"WEBCAM_{ocr_eng.upper()}",
                    )
                    return {
                        "decoded": True,
                        "engine": f"ocr_json_{ocr_eng}",
                        "raw_token": raw_tok,
                        "verification": ver,
                    }

                # 3b. Visit ID printed on Pass header/footer (e.g. OPD-LIVE-001, DEMO-LIV-05, OPD-KIOSK-513)
                cand_ids = re.findall(r"\b(?:OPD|DEMO|URG|KIOSK|RAMESH|RAJU|MANOJ)-[A-Z0-9-]{2,18}\b", ocr_txt.upper())
                # 3c. Mobile numbers (10 digits)
                cand_mobs = re.findall(r"(?<!\d)([6-9]\d{9})(?!\d)", ocr_txt)
                for cand in [*cand_ids, *cand_mobs]:
                    probe = self.verify_qr(hospital_id, cand, mark_verified=False)
                    if probe.get("valid"):
                        ver = (
                            self.verify_qr(
                                hospital_id,
                                cand,
                                mark_verified=True,
                                verifier_name=verifier_name,
                                method=f"WEBCAM_{ocr_eng.upper()}",
                            )
                            if mark_verified
                            else probe
                        )
                        return {
                            "decoded": True,
                            "engine": f"ocr_pass_{ocr_eng}",
                            "raw_token": cand,
                            "verification": ver,
                        }

        return {
            "decoded": False,
            "engine": "+".join(tried) if tried else "none",
            "message": "Hold QR pass steady inside frame",
        }

    @staticmethod
    def _png_bytes_to_dib(png_bytes: bytes) -> Optional[bytes]:
        if len(png_bytes) < 24 or png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        pos = 8
        width = height = bit_depth = color_type = 0
        idat_parts: List[bytes] = []
        while pos + 8 <= len(png_bytes):
            length, ctype = struct.unpack(">I4s", png_bytes[pos : pos + 8])
            data_start = pos + 8
            data_end = data_start + length
            if data_end + 4 > len(png_bytes):
                break
            chunk = png_bytes[data_start:data_end]
            pos = data_end + 4
            if ctype == b"IHDR" and len(chunk) >= 13:
                width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", chunk[:13])
                if comp != 0 or filt != 0 or interlace != 0 or bit_depth != 8 or color_type not in (2, 6):
                    return None
            elif ctype == b"IDAT":
                idat_parts.append(chunk)
            elif ctype == b"IEND":
                break
        if width <= 0 or height <= 0 or not idat_parts:
            return None
        raw = zlib.decompress(b"".join(idat_parts))
        bpp = 4 if color_type == 6 else 3
        stride = width * bpp
        if len(raw) < height * (1 + stride):
            return None

        def _paeth(a: int, b: int, c: int) -> int:
            p = a + b - c
            pa = abs(p - a)
            pb = abs(p - b)
            pc = abs(p - c)
            if pa <= pb and pa <= pc:
                return a
            return b if pb <= pc else c

        prev = bytearray(stride)
        rows: List[bytes] = []
        for y in range(height):
            row_off = y * (1 + stride)
            ftype = raw[row_off]
            src = raw[row_off + 1 : row_off + 1 + stride]
            cur = bytearray(stride)
            if ftype == 0:
                cur[:] = src
            elif ftype == 1:
                for i in range(stride):
                    left = cur[i - bpp] if i >= bpp else 0
                    cur[i] = (src[i] + left) & 0xFF
            elif ftype == 2:
                for i in range(stride):
                    cur[i] = (src[i] + prev[i]) & 0xFF
            elif ftype == 3:
                for i in range(stride):
                    left = cur[i - bpp] if i >= bpp else 0
                    cur[i] = (src[i] + ((left + prev[i]) >> 1)) & 0xFF
            elif ftype == 4:
                for i in range(stride):
                    left = cur[i - bpp] if i >= bpp else 0
                    up = prev[i]
                    ul = prev[i - bpp] if i >= bpp else 0
                    cur[i] = (src[i] + _paeth(left, up, ul)) & 0xFF
            else:
                return None
            rows.append(bytes(cur))
            prev = cur

        header = struct.pack("<IiiHHIIiiII", 40, width, height, 1, 32, 0, width * height * 4, 0, 0, 0, 0)
        bgra_rows: List[bytes] = [header]
        alpha_ff = b"\xff" * width
        for y in range(height - 1, -1, -1):
            row = rows[y]
            px = bytearray(width * 4)
            px[0::4] = row[2::bpp]
            px[1::4] = row[1::bpp]
            px[2::4] = row[0::bpp]
            px[3::4] = row[3::4] if bpp == 4 else alpha_ff
            bgra_rows.append(bytes(px))
        return b"".join(bgra_rows)

    def _win32_copy_image(self, png_bytes: bytes) -> bool:
        if os.name != "nt" or not png_bytes:
            return False
        k32 = ctypes.windll.kernel32
        u32 = ctypes.windll.user32
        k32.GlobalAlloc.argtypes = (ctypes.wintypes.UINT, ctypes.c_size_t)
        k32.GlobalAlloc.restype = ctypes.c_void_p
        k32.GlobalLock.argtypes = (ctypes.c_void_p,)
        k32.GlobalLock.restype = ctypes.c_void_p
        k32.GlobalUnlock.argtypes = (ctypes.c_void_p,)
        k32.GlobalUnlock.restype = ctypes.wintypes.BOOL
        k32.GlobalFree.argtypes = (ctypes.c_void_p,)
        k32.GlobalFree.restype = ctypes.c_void_p
        u32.OpenClipboard.argtypes = (ctypes.wintypes.HWND,)
        u32.OpenClipboard.restype = ctypes.wintypes.BOOL
        u32.EmptyClipboard.argtypes = ()
        u32.EmptyClipboard.restype = ctypes.wintypes.BOOL
        u32.SetClipboardData.argtypes = (ctypes.wintypes.UINT, ctypes.c_void_p)
        u32.SetClipboardData.restype = ctypes.c_void_p
        u32.CloseClipboard.argtypes = ()
        u32.CloseClipboard.restype = ctypes.wintypes.BOOL
        u32.RegisterClipboardFormatW.argtypes = (ctypes.wintypes.LPCWSTR,)
        u32.RegisterClipboardFormatW.restype = ctypes.wintypes.UINT
        u32.IsClipboardFormatAvailable.argtypes = (ctypes.wintypes.UINT,)
        u32.IsClipboardFormatAvailable.restype = ctypes.wintypes.BOOL
        u32.IsWindow.argtypes = (ctypes.wintypes.HWND,)
        u32.IsWindow.restype = ctypes.wintypes.BOOL
        u32.CreateWindowExW.argtypes = (
            ctypes.wintypes.DWORD,
            ctypes.wintypes.LPCWSTR,
            ctypes.wintypes.LPCWSTR,
            ctypes.wintypes.DWORD,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.wintypes.HWND,
            ctypes.wintypes.HMENU,
            ctypes.wintypes.HINSTANCE,
            ctypes.wintypes.LPVOID,
        )
        u32.CreateWindowExW.restype = ctypes.wintypes.HWND

        def _alloc_hglobal(data: bytes) -> int:
            h = k32.GlobalAlloc(0x0042, len(data))  # GHND
            if not h:
                raise MemoryError("GlobalAlloc failed")
            ptr = k32.GlobalLock(h)
            if not ptr:
                k32.GlobalFree(h)
                raise MemoryError("GlobalLock failed")
            try:
                ctypes.memmove(ptr, data, len(data))
            finally:
                k32.GlobalUnlock(h)
            return h

        dib_bytes = self._png_bytes_to_dib(png_bytes)
        cf_png = u32.RegisterClipboardFormatW("PNG")
        # Win32 requires a live process-owned HWND for OpenClipboard+EmptyClipboard to succeed reliably
        clip_hwnd = getattr(self, "_clip_hwnd", None)
        if not clip_hwnd or not u32.IsWindow(clip_hwnd):
            clip_hwnd = u32.CreateWindowExW(
                0, "STATIC", "FirstPulseClip", 0, 0, 0, 0, 0,
                ctypes.c_void_p(-3), None, None, None
            )
            if clip_hwnd:
                self._clip_hwnd = clip_hwnd
        opened = False
        for _ in range(8):
            if u32.OpenClipboard(clip_hwnd):
                opened = True
                break
            time.sleep(0.05)
        if not opened:
            return False
        try:
            u32.EmptyClipboard()
            if dib_bytes:
                h_dib = _alloc_hglobal(dib_bytes)
                if not u32.SetClipboardData(8, h_dib):  # CF_DIB = 8
                    k32.GlobalFree(h_dib)
            if cf_png:
                h_png = _alloc_hglobal(png_bytes)
                if not u32.SetClipboardData(cf_png, h_png):
                    k32.GlobalFree(h_png)
        finally:
            u32.CloseClipboard()
        return bool(u32.IsClipboardFormatAvailable(8) or (cf_png and u32.IsClipboardFormatAvailable(cf_png)))

    @staticmethod
    def _detect_lan_ip() -> str:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("8.8.8.8", 80))
                ip = s.getsockname()[0]
                if ip and not ip.startswith("127."):
                    return ip
        except Exception:  # noqa: BLE001
            pass
        return ""

    @staticmethod
    def _whatsapp_status() -> Dict[str, Any]:
        um_inst = os.environ.get("ULTRAMSG_INSTANCE_ID", "").strip()
        um_tok = os.environ.get("ULTRAMSG_TOKEN", "").strip()
        meta_tok = os.environ.get("WHATSAPP_CLOUD_TOKEN", "").strip()
        meta_pid = os.environ.get("WHATSAPP_PHONE_NUMBER_ID", "").strip()
        um_ok = bool(um_inst and um_tok)
        meta_ok = bool(meta_tok and meta_pid)
        return {
            "whatsapp_api_ready": bool(um_ok or meta_ok),
            "whatsapp_provider": "ultramsg" if um_ok else ("meta_cloud" if meta_ok else "local_browser_fallback"),
            "ultramsg_instance_id": um_inst,
        }

    def configure_whatsapp(self, instance_id: str, token: str, persist: bool = True) -> Dict[str, Any]:
        inst = (instance_id or "").strip()
        tok = (token or "").strip()
        os.environ["ULTRAMSG_INSTANCE_ID"] = inst
        os.environ["ULTRAMSG_TOKEN"] = tok
        if persist:
            env_path = (REPO_ROOT / ".env") if (REPO_ROOT / ".env").exists() else (FULL_CODE_DIR / ".env")
            lines: List[str] = []
            if env_path.exists():
                lines = env_path.read_text(encoding="utf-8").splitlines()
            kv = {"ULTRAMSG_INSTANCE_ID": inst, "ULTRAMSG_TOKEN": tok}
            seen_keys = set()
            out_lines: List[str] = []
            for ln in lines:
                s = ln.strip()
                if s and not s.startswith("#") and "=" in s:
                    k = s.split("=", 1)[0].strip()
                    if k in kv:
                        out_lines.append(f"{k}={kv[k]}")
                        seen_keys.add(k)
                        continue
                out_lines.append(ln)
            for k, v in kv.items():
                if k not in seen_keys:
                    out_lines.append(f"{k}={v}")
            env_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        st = self._whatsapp_status()
        msg = (
            f"Ultramsg WhatsApp Gateway configured ({inst}) — Kiosk & Triage now auto-send QR PNGs silently in the background!"
            if st["whatsapp_api_ready"]
            else "Cleared WhatsApp API gateway — using local Chrome/Desktop automation fallback."
        )
        return {"ok": True, "message": msg, **st}

    def log_whatsapp_dispatch(
        self,
        hospital_id: str,
        visit_id: str,
        mobile_number: str,
        nurse_id: str = "Nurse_Desk_01",
        image_base64: str = "",
        base_url: str = "",
        auto_send: bool = True,
        client_mode: str = "web",
    ) -> Dict[str, Any]:
        clean_mob, mob_digits = self.db._clean_mobile(mobile_number)
        wa_digits = f"91{mob_digits}" if len(mob_digits) == 10 else "".join(c for c in clean_mob if c.isdigit())
        mode = "desktop" if str(client_mode or "").strip().lower() == "desktop" else "web"
        target: Dict[str, Any] | None = None
        with self._queue_lock:
            rows = self.db.store.list_queue(hospital_id)
            target = next((x for x in rows if x["visit_id"] == visit_id), None)
            if target:
                if clean_mob:
                    target["patient_mobile"] = clean_mob
                    self.db.store.upsert_queue_item(hospital_id, visit_id, target)
                if target.get("patient_id") and clean_mob:
                    pdoc = self.db.get_patient(hospital_id, target["patient_id"])
                    if pdoc:
                        pdoc["mobile_number"] = clean_mob
                        pdoc["mobile_digits"] = mob_digits
                        self.db.store.save_patient(pdoc)
            self._append_timeline(
                hospital_id,
                visit_id,
                f"WhatsApp QR Pass prepared/sent to {clean_mob or 'patient mobile'}",
            )

        qr_tok = _sign_qr_token(
            visit_id,
            target["triage_level"] if target else 4,
            target["department"] if target else "General Medicine",
        )
        effective_base = base_url.rstrip("/") if base_url else ""
        if effective_base and ("127.0.0.1" in effective_base or "localhost" in effective_base):
            lan_ip = self._detect_lan_ip()
            if lan_ip:
                effective_base = effective_base.replace("127.0.0.1", lan_ip).replace("localhost", lan_ip)
        pass_url = ""
        if effective_base:
            pass_url = f"{effective_base}/pass?{urlencode({'t': qr_tok, 'n': str(target.get('patient_name', 'Patient')) if target else 'Patient'})}"

        pname = str(target.get("patient_name") or "Patient") if target else "Patient"
        lvl_disp = _level_label(target["triage_level"]) if target else "Priority OPD"
        dept_disp = str(target.get("department") or "OPD") if target else "OPD"
        short_caption = (
            f"FirstPulse OPD Priority Pass — {pname} ({visit_id}) | {lvl_disp} ({dept_disp}). "
            "Show this QR image at the OPD Verification Counter before consultation."
        )
        caption = (
            f"FirstPulse OPD Priority Pass — {pname} ({visit_id})\n"
            f"Priority: {lvl_disp} | Dept: {dept_disp}\n"
            f"Please show this QR image at the OPD Verification Counter before doctor consultation."
        )
        if pass_url and "127.0.0.1" not in pass_url and "localhost" not in pass_url:
            caption += f"\nDigital Pass: {pass_url}"

        # Save PNG pass locally inside models/qr_passes/<hospital_id>/ (multi-hospital isolated)
        saved_png: Path | None = None
        if image_base64:
            try:
                raw_img = image_base64.split(",", 1)[1] if "," in image_base64 else image_base64
                img_bytes = base64.b64decode(raw_img, validate=False)
                if len(img_bytes) >= 64:
                    safe_hosp = "".join(c for c in hospital_id if c.isalnum() or c in "-_") or "default"
                    qr_dir = self.models_dir / "qr_passes" / safe_hosp
                    qr_dir.mkdir(parents=True, exist_ok=True)
                    safe_vid = "".join(c for c in visit_id if c.isalnum() or c in "-_") or "pass"
                    saved_png = qr_dir / f"{safe_vid}.png"
                    saved_png.write_bytes(img_bytes)
            except Exception:  # noqa: BLE001
                saved_png = None

        # 1. Optional Ultramsg WhatsApp API (silent background image delivery when configured)
        api_dispatched = False
        api_msg = ""
        um_inst = os.environ.get("ULTRAMSG_INSTANCE_ID", "").strip()
        um_tok = os.environ.get("ULTRAMSG_TOKEN", "").strip()
        if um_inst and um_tok and wa_digits and image_base64:
            try:
                raw_img = image_base64.split(",", 1)[1] if "," in image_base64 else image_base64
                form_data = urlencode({
                    "token": um_tok,
                    "to": f"+{wa_digits}",
                    "image": raw_img,
                    "caption": caption,
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"https://api.ultramsg.com/{um_inst}/messages/image",
                    data=form_data,
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=8) as resp:
                    if 200 <= resp.status < 300:
                        api_dispatched = True
                        api_msg = "QR Image sent directly via WhatsApp API."
            except Exception as exc:  # noqa: BLE001
                api_msg = f"Gateway API error: {exc}"

        web_chat_url = (
            (f"https://web.whatsapp.com/send?phone={wa_digits}" if saved_png is not None else f"https://web.whatsapp.com/send?phone={wa_digits}&text={quote(short_caption)}")
            if len(wa_digits) >= 10
            else ""
        )

        # 2. Pure Win32 Clipboard (CF_DIB + PNG HGLOBAL) + WhatsApp Web/Desktop Launch + Win32 SendInput Paste/Send
        desktop_launched = False
        clipboard_copied = False
        desktop_note = ""
        if (not api_dispatched) and os.name == "nt" and saved_png is not None and len(wa_digits) >= 10:
            try:
                png_raw = saved_png.read_bytes()
                clipboard_copied = self._win32_copy_image(png_raw)
                if not clipboard_copied:
                    # Fallback via PowerShell CF_BITMAP SetImage
                    clip_cmd = (
                        "Add-Type -AssemblyName System.Windows.Forms; "
                        "Add-Type -AssemblyName System.Drawing; "
                        "$bytes = [System.IO.File]::ReadAllBytes($env:FP_QR_PNG); "
                        "$msImg = New-Object System.IO.MemoryStream(,$bytes); "
                        "$rawImg = [System.Drawing.Image]::FromStream($msImg); "
                        "$bmp = New-Object System.Drawing.Bitmap($rawImg); "
                        "[System.Windows.Forms.Clipboard]::SetImage($bmp); "
                        "$bmp.Dispose(); $rawImg.Dispose(); $msImg.Dispose()"
                    )
                    env = dict(os.environ)
                    env["FP_QR_PNG"] = str(saved_png.resolve())
                    proc = subprocess.run(
                        ["powershell", "-NoProfile", "-Sta", "-Command", clip_cmd],
                        capture_output=True,
                        text=True,
                        timeout=12,
                        env=env,
                    )
                    if proc.returncode != 0:
                        raise RuntimeError((proc.stderr or proc.stdout or "Clipboard copy failed").strip())
                    clipboard_copied = True

                if mode == "desktop":
                    wa_uri = f"whatsapp://send?phone={wa_digits}"
                    os.startfile(wa_uri)  # type: ignore[attr-defined]
                    target_label = "WhatsApp Desktop"
                    wait_load_sec = 5.0
                else:
                    webbrowser.open(web_chat_url, new=2)
                    target_label = "WhatsApp Web"
                    wait_load_sec = 12.5
                desktop_launched = True

                if auto_send:
                    def _paste_and_send(launch_mode: str = mode, delay_s: float = wait_load_sec) -> None:
                        try:
                            class _MOUSEINPUT(ctypes.Structure):
                                _fields_ = [
                                    ("dx", ctypes.wintypes.LONG),
                                    ("dy", ctypes.wintypes.LONG),
                                    ("mouseData", ctypes.wintypes.DWORD),
                                    ("dwFlags", ctypes.wintypes.DWORD),
                                    ("time", ctypes.wintypes.DWORD),
                                    ("dwExtraInfo", ctypes.c_size_t),
                                ]

                            class _KEYBDINPUT(ctypes.Structure):
                                _fields_ = [
                                    ("wVk", ctypes.wintypes.WORD),
                                    ("wScan", ctypes.wintypes.WORD),
                                    ("dwFlags", ctypes.wintypes.DWORD),
                                    ("time", ctypes.wintypes.DWORD),
                                    ("dwExtraInfo", ctypes.c_size_t),
                                ]

                            class _HARDWAREINPUT(ctypes.Structure):
                                _fields_ = [
                                    ("uMsg", ctypes.wintypes.DWORD),
                                    ("wParamL", ctypes.wintypes.WORD),
                                    ("wParamH", ctypes.wintypes.WORD),
                                ]

                            class _INPUT_UNION(ctypes.Union):
                                _fields_ = [
                                    ("mi", _MOUSEINPUT),
                                    ("ki", _KEYBDINPUT),
                                    ("hi", _HARDWAREINPUT),
                                ]

                            class _INPUT(ctypes.Structure):
                                _fields_ = [
                                    ("type", ctypes.wintypes.DWORD),
                                    ("union", _INPUT_UNION),
                                ]

                            u32 = ctypes.windll.user32
                            k32 = ctypes.windll.kernel32
                            HWND = ctypes.wintypes.HWND
                            DWORD = ctypes.wintypes.DWORD
                            u32.IsWindowVisible.argtypes = (HWND,)
                            u32.IsWindowVisible.restype = ctypes.wintypes.BOOL
                            u32.IsIconic.argtypes = (HWND,)
                            u32.IsIconic.restype = ctypes.wintypes.BOOL
                            u32.ShowWindow.argtypes = (HWND, ctypes.c_int)
                            u32.ShowWindow.restype = ctypes.wintypes.BOOL
                            u32.GetWindowTextLengthW.argtypes = (HWND,)
                            u32.GetWindowTextLengthW.restype = ctypes.c_int
                            u32.GetWindowTextW.argtypes = (HWND, ctypes.wintypes.LPWSTR, ctypes.c_int)
                            u32.GetWindowTextW.restype = ctypes.c_int
                            u32.GetForegroundWindow.argtypes = ()
                            u32.GetForegroundWindow.restype = HWND
                            u32.GetWindowThreadProcessId.argtypes = (HWND, ctypes.POINTER(DWORD))
                            u32.GetWindowThreadProcessId.restype = DWORD
                            u32.AttachThreadInput.argtypes = (DWORD, DWORD, ctypes.wintypes.BOOL)
                            u32.AttachThreadInput.restype = ctypes.wintypes.BOOL
                            u32.BringWindowToTop.argtypes = (HWND,)
                            u32.BringWindowToTop.restype = ctypes.wintypes.BOOL
                            u32.SetForegroundWindow.argtypes = (HWND,)
                            u32.SetForegroundWindow.restype = ctypes.wintypes.BOOL
                            u32.MapVirtualKeyW.argtypes = (ctypes.wintypes.UINT, ctypes.wintypes.UINT)
                            u32.MapVirtualKeyW.restype = ctypes.wintypes.UINT
                            k32.GetCurrentThreadId.argtypes = ()
                            k32.GetCurrentThreadId.restype = DWORD
                            u32.SendInput.argtypes = (ctypes.wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int)
                            u32.SendInput.restype = ctypes.wintypes.UINT

                            def _send_vk(vk: int, key_up: bool = False) -> None:
                                scan = u32.MapVirtualKeyW(vk, 0) & 0xFF
                                flags = 0x0002 if key_up else 0x0000
                                inp = _INPUT(
                                    type=1,
                                    union=_INPUT_UNION(
                                        ki=_KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)
                                    ),
                                )
                                u32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))

                            def _find_target_hwnd() -> Optional[int]:
                                browser_matches: List[int] = []
                                native_matches: List[int] = []
                                wnd_proc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)

                                def _cb(hwnd: int, _lparam: int) -> bool:
                                    if u32.IsWindowVisible(hwnd):
                                        length = u32.GetWindowTextLengthW(hwnd)
                                        if length > 0:
                                            buf = ctypes.create_unicode_buffer(length + 1)
                                            u32.GetWindowTextW(hwnd, buf, length + 1)
                                            title_l = buf.value.lower()
                                            if "whatsapp" in title_l and "firstpulse" not in title_l:
                                                if any(b in title_l for b in ("chrome", "edge", "firefox", "brave", "opera")):
                                                    browser_matches.append(hwnd)
                                                else:
                                                    native_matches.append(hwnd)
                                    return True

                                u32.EnumWindows(wnd_proc(_cb), 0)
                                if launch_mode == "desktop":
                                    return native_matches[0] if native_matches else None
                                return browser_matches[0] if browser_matches else (native_matches[0] if native_matches else None)

                            def _force_focus(hwnd: int) -> None:
                                if u32.IsIconic(hwnd):
                                    u32.ShowWindow(hwnd, 9)  # SW_RESTORE only if minimized
                                fg = u32.GetForegroundWindow()
                                fg_tid = u32.GetWindowThreadProcessId(fg, None) if fg else 0
                                tgt_tid = u32.GetWindowThreadProcessId(hwnd, None)
                                cur_tid = k32.GetCurrentThreadId()
                                if fg_tid and fg_tid != cur_tid:
                                    u32.AttachThreadInput(cur_tid, fg_tid, True)
                                if tgt_tid and tgt_tid != cur_tid:
                                    u32.AttachThreadInput(cur_tid, tgt_tid, True)
                                try:
                                    u32.BringWindowToTop(hwnd)
                                    u32.SetForegroundWindow(hwnd)
                                    if u32.GetForegroundWindow() != hwnd:
                                        # Unlock Windows foreground lock via quick Alt press/release
                                        _send_vk(0x12, False)
                                        _send_vk(0x12, True)
                                        u32.SetForegroundWindow(hwnd)
                                finally:
                                    if fg_tid and fg_tid != cur_tid:
                                        u32.AttachThreadInput(cur_tid, fg_tid, False)
                                    if tgt_tid and tgt_tid != cur_tid:
                                        u32.AttachThreadInput(cur_tid, tgt_tid, False)

                            time.sleep(delay_s)
                            hwnd = _find_target_hwnd()
                            if not hwnd:
                                # Poll briefly in case browser/app took an extra 2s to show WhatsApp title
                                for _ in range(6):
                                    time.sleep(0.6)
                                    hwnd = _find_target_hwnd()
                                    if hwnd:
                                        break
                            if hwnd:
                                if u32.GetForegroundWindow() != hwnd:
                                    _force_focus(hwnd)
                                    time.sleep(0.45)
                                # Click inside WhatsApp chat compose area (62% width, 91% height) so Ctrl+V always targets input
                                try:
                                    u32.GetClientRect.argtypes = (HWND, ctypes.POINTER(ctypes.wintypes.RECT))
                                    u32.GetClientRect.restype = ctypes.wintypes.BOOL
                                    u32.ClientToScreen.argtypes = (HWND, ctypes.POINTER(ctypes.wintypes.POINT))
                                    u32.ClientToScreen.restype = ctypes.wintypes.BOOL
                                    u32.GetSystemMetrics.argtypes = (ctypes.c_int,)
                                    u32.GetSystemMetrics.restype = ctypes.c_int
                                    rc = ctypes.wintypes.RECT()
                                    if u32.GetClientRect(hwnd, ctypes.byref(rc)):
                                        pt = ctypes.wintypes.POINT(
                                            int(rc.left + (rc.right - rc.left) * 0.62),
                                            int(rc.top + (rc.bottom - rc.top) * 0.91),
                                        )
                                        if u32.ClientToScreen(hwnd, ctypes.byref(pt)):
                                            sw = u32.GetSystemMetrics(0) or 1920
                                            sh = u32.GetSystemMetrics(1) or 1080
                                            ax = max(0, min(65535, int(pt.x * 65535 / max(1, sw - 1))))
                                            ay = max(0, min(65535, int(pt.y * 65535 / max(1, sh - 1))))
                                            for mflags in (0x8001, 0x8002, 0x8004):  # MOVE|ABS, LDOWN|ABS, LUP|ABS
                                                mi = _INPUT(
                                                    type=0,
                                                    union=_INPUT_UNION(
                                                        mi=_MOUSEINPUT(dx=ax, dy=ay, mouseData=0, dwFlags=mflags, time=0, dwExtraInfo=0)
                                                    ),
                                                )
                                                u32.SendInput(1, ctypes.byref(mi), ctypes.sizeof(_INPUT))
                                                time.sleep(0.04)
                                            time.sleep(0.25)
                                except Exception:  # noqa: BLE001
                                    pass
                                # Ctrl+V to paste the QR PNG image into the focused chat compose box
                                _send_vk(0x11, False)  # VK_CONTROL down
                                _send_vk(0x56, False)  # 'V' down
                                time.sleep(0.06)
                                _send_vk(0x56, True)   # 'V' up
                                _send_vk(0x11, True)   # VK_CONTROL up
                                time.sleep(2.8)
                                # Enter to send the QR image from the media preview modal
                                _send_vk(0x0D, False)  # VK_RETURN down
                                time.sleep(0.06)
                                _send_vk(0x0D, True)   # VK_RETURN up
                            else:
                                sys.stderr.write(f"[FirstPulse WhatsApp] Could not find {launch_mode} WhatsApp window for auto-paste.\n")
                        except Exception as paste_exc:  # noqa: BLE001
                            sys.stderr.write(f"[FirstPulse WhatsApp] Auto-paste error: {paste_exc}\n")

                    threading.Thread(target=_paste_and_send, daemon=True).start()
                    desktop_note = (
                        f"Automatically dispatching QR Pass PNG to +{wa_digits} in {target_label} (~{int(round(wait_load_sec))}s)..."
                    )
                else:
                    desktop_note = f"Opened +{wa_digits} in {target_label} with QR image ready."
            except Exception as exc:  # noqa: BLE001
                desktop_note = str(exc)[:140]

        audit_entry = {
            "logged_at_utc": _now_iso(),
            "event_type": "WHATSAPP_QR_SENT",
            "visit_id": visit_id,
            "patient_id": target.get("patient_id", "") if target else "",
            "patient_name": target.get("patient_name", "") if target else "",
            "patient_mobile": clean_mob,
            "nurse_id": nurse_id,
            "source_type": "whatsapp_dispatch",
            "system_triage_level": str(target["triage_level"]) if target else "",
            "system_department": str(target["department"]) if target else "",
            "final_triage_level": str(target["triage_level"]) if target else "",
            "final_department": str(target["department"]) if target else "",
            "overridden": False,
            "override_reason": f"WhatsApp Priority Pass QR {'auto-sent via API' if api_dispatched else ('sent via ' + ('WhatsApp Desktop' if mode == 'desktop' else 'WhatsApp Web') if desktop_launched else 'dispatched')} to {clean_mob or 'patient'}",
            "triggered_rule_ids": [],
        }
        self.db.store.append_audit(hospital_id, audit_entry)
        self.audit.log_decision(audit_entry)
        return {
            "ok": True,
            "mobile_number": clean_mob,
            "wa_digits": wa_digits,
            "api_dispatched": api_dispatched,
            "desktop_launched": desktop_launched,
            "clipboard_copied": clipboard_copied,
            "client_mode": mode,
            "desktop_note": desktop_note or api_msg,
            "web_chat_url": web_chat_url,
            "pass_url": pass_url,
            "iso_qr_enabled": HAS_QRCODE,
            "audit_count": len(self.db.store.read_audits(hospital_id, 200)),
        }

    def next_batch_records(self, count: int = 10) -> List[Dict[str, Any]]:
        with self._stream_lock:
            recs: List[Dict[str, Any]] = []
            for idx in range(count):
                rec = dict(self._test_records[self._batch_cursor])
                rec["patient_name"] = _STREAM_NAMES[(self._batch_cursor + idx) % len(_STREAM_NAMES)]
                recs.append(rec)
                self._batch_cursor = (self._batch_cursor + 1) % len(self._test_records)
            return recs

    def _load_rf_defs(self) -> Dict[str, str]:
        path = self.data_dir / "red_flag_codes.csv"
        if not path.exists():
            return {}
        out: Dict[str, str] = {}
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out[row["code"].strip()] = row["definition"].strip()
        return out

    def _load_benchmarks(self) -> Dict[str, Any]:
        oof_path = self.models_dir / "oof_score.json"
        base_path = REPO_ROOT / "score_train.json"
        wait_path = self.models_dir / "wait_time_summary.json"
        if not wait_path.exists() and (self.models_dir / "oof_predictions.csv").exists():
            run_wait_time_analysis(
                data_dir=self.data_dir,
                oof_pred_path=self.models_dir / "oof_predictions.csv",
                test_pred_path=REPO_ROOT / "submission" / "H1_predictions.csv",
                out_json=wait_path,
            )

        def _read_json(p: Path) -> Dict[str, Any]:
            return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

        return {
            "triageguard_oof": _read_json(oof_path),
            "baseline_train": _read_json(base_path),
            "wait_time_impact": _read_json(wait_path),
        }


def make_handler(ctx: AppContext):
    class TriageHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Any, status: int = 200, extra_cookie: str | None = None) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            if extra_cookie is not None:
                self.send_header("Set-Cookie", extra_cookie)
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def _get_session_user(self) -> Optional[Dict[str, Any]]:
            auth_hdr = self.headers.get("Authorization", "")
            token = ""
            if auth_hdr.lower().startswith("bearer "):
                token = auth_hdr[7:].strip()
            if not token:
                cookie_hdr = self.headers.get("Cookie", "")
                if cookie_hdr:
                    c = SimpleCookie()
                    c.load(cookie_hdr)
                    if "tg_session" in c:
                        token = c["tg_session"].value
            if token:
                return ctx.db.verify_session(token)
            if not ctx.require_auth:
                return {"hospital_id": "HOSP-DEFAULT", "hospital_name": "Chandrapuri District Hospital", "staff_username": "demo", "staff_name": "Triage Nurse", "role": "Triage Nurse"}
            return None

        def _require_user(self) -> Optional[Dict[str, Any]]:
            user = self._get_session_user()
            if user is None:
                self._send_json({"error": "Hospital authentication required."}, status=401)
                return None
            return user

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            parsed_url = urlparse(self.path)
            path = parsed_url.path

            if path in ("/", "/index.html"):
                body = (STATIC_DIR / "index.html").read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/pass":
                qs = parse_qs(parsed_url.query)
                tok_str = (qs.get("t") or [""])[0]
                pname = html.escape((qs.get("n") or ["Patient"])[0])
                try:
                    claims = json.loads(tok_str)
                    if not isinstance(claims, dict) or not _verify_qr_signature(claims):
                        raise ValueError("Invalid signature")
                except Exception:  # noqa: BLE001
                    err_html = "<html><body style='font-family:sans-serif;padding:40px;text-align:center;'><h2>Invalid or Expired Pass Signature</h2></body></html>".encode("utf-8")
                    self.send_response(HTTPStatus.BAD_REQUEST)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(err_html)))
                    self.end_headers()
                    self.wfile.write(err_html)
                    return

                vid_e = html.escape(str(claims.get("visit_id", "")))
                lvl_e = html.escape(str(claims.get("triage_level", "")))
                dept_e = html.escape(str(claims.get("department", "")))
                mat = _build_qr_matrix(tok_str)
                if mat:
                    cell = 7
                    sz = len(mat) * cell
                    rects = "".join(
                        f'<rect x="{c*cell}" y="{r*cell}" width="{cell}" height="{cell}" fill="#0F172A"/>'
                        for r, row in enumerate(mat) for c, val in enumerate(row) if val
                    )
                    qr_svg = f'<svg width="{sz}" height="{sz}" viewBox="0 0 {sz} {sz}" style="background:#fff;border:10px solid #fff;border-radius:12px;">{rects}</svg>'
                else:
                    qr_svg = "<p style='color:#B91C1C;font-weight:700;'>Install qrcode on server to render ISO QR</p>"
                pass_html = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>FirstPulse Pass {vid_e}</title></head>
                <body style='margin:0;background:#F8FAFC;font-family:system-ui,-apple-system,sans-serif;display:flex;justify-content:center;padding:24px;'>
                <div style='background:#fff;border:1px solid #E5E7EB;border-radius:18px;max-width:420px;width:100%;padding:24px;text-align:center;box-shadow:0 8px 30px rgba(15,23,42,0.08);'>
                  <div style='color:#0F766E;font-weight:800;font-size:0.85rem;text-transform:uppercase;letter-spacing:0.6px;'>FirstPulse OPD &bull; Digital Priority Pass</div>
                  <h1 style='margin:8px 0 4px;font-size:1.5rem;color:#0F172A;'>{pname}</h1>
                  <div style='color:#64748B;font-size:0.9rem;margin-bottom:14px;'>Token: <strong>{vid_e}</strong> &bull; Level <strong>{lvl_e}</strong> &bull; {dept_e}</div>
                  <div style='display:inline-block;padding:8px;background:#F8FAFC;border:1px solid #E2E8F0;border-radius:14px;'>{qr_svg}</div>
                  <p style='font-size:0.82rem;color:#475569;margin:14px 0 4px;'>Hold this screen up to the <strong>OPD Verification Counter Webcam</strong> before entering the doctor's room.</p>
                </div></body></html>""".encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(pass_html)))
                self.end_headers()
                self.wfile.write(pass_html)
                return

            if path == "/api/health":
                self._send_json({"status": "ok", "departments": list(DEPARTMENTS), "red_flag_definitions": ctx.rf_defs})
                return

            if path == "/api/auth/me":
                user = self._get_session_user()
                self._send_json({"authenticated": user is not None, "user": user, **ctx._whatsapp_status()})
                return

            user = self._require_user()
            if user is None:
                return
            hid = user["hospital_id"]

            if path == "/api/db/status":
                self._send_json({**ctx.db.db_status(hid), **ctx._whatsapp_status()})
                return

            if path == "/api/presets":
                self._send_json({"presets": DEMO_PRESETS})
                return

            if path == "/api/stream/next":
                recs = ctx.next_batch_records(1)
                self._send_json({"record": recs[0] if recs else DEMO_PRESETS[0]["record"]})
                return

            if path == "/api/patients/lookup":
                qs = parse_qs(parsed_url.query)
                q = (qs.get("q") or [""])[0]
                self._send_json({"patients": ctx.db.lookup_patients(hid, q, limit=10)})
                return

            if path == "/api/patients":
                self._send_json({"patients": ctx.db.lookup_patients(hid, "", limit=100)})
                return

            if path == "/api/queue":
                self._send_json(ctx.get_queue_payload(hid))
                return

            if path == "/api/tracker":
                self._send_json(ctx.get_tracker_payload(hid))
                return

            if path == "/api/verify_qr":
                qs = parse_qs(parsed_url.query)
                token = (qs.get("token") or qs.get("visit_id") or [""])[0]
                self._send_json(ctx.verify_qr(hid, token, mark_verified=False))
                return

            if path == "/api/counter_log":
                self._send_json(ctx.get_counter_log(hid))
                return

            if path == "/api/benchmarks":
                self._send_json(ctx.benchmarks)
                return

            if path == "/api/batch_sample":
                qs = parse_qs(parsed_url.query)
                try:
                    n_req = max(1, min(50, int((qs.get("n") or ["10"])[0])))
                except ValueError:
                    n_req = 10
                recs = ctx.next_batch_records(n_req)
                t_all = time.perf_counter()
                rows: List[Dict[str, Any]] = []
                for rec in recs:
                    t0 = time.perf_counter()
                    pred = ctx.engine.predict_one(
                        SimulatedStreamAdapter.from_single_patient(rec),
                        include_rx_comparison=False,
                    )
                    ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    age_disp = f"{rec['age_months']}m" if rec.get("age_months") is not None else f"{rec.get('age_years', 0)}y"
                    rows.append(
                        {
                            "visit_id": rec["visit_id"],
                            "patient_name": rec.get("patient_name", "Walk-In"),
                            "age_sex": f"{age_disp} / {rec.get('sex', '?')}",
                            "vitals": pred.get("vitals_summary", "—"),
                            "chief_complaint": rec.get("chief_complaint") or "(blank)",
                            "triage_level": str(pred["triage_level"]),
                            "acuity_score": int(pred.get("acuity_score") or 30),
                            "department": pred["department"] or "—",
                            "red_flags": pred["red_flags"],
                            "confidence": pred["confidence"],
                            "latency_ms": ms,
                        }
                    )
                rows.sort(key=lambda r: (PRIORITY_RANK_MAP.get(r["triage_level"].upper(), 4), -r["acuity_score"]))
                self._send_json({"rows": rows, "count": len(rows), "total_ms": round((time.perf_counter() - t_all) * 1000.0, 1)})
                return

            if path == "/api/audit":
                entries = ctx.db.store.read_audits(hid, 100)
                self._send_json({"entries": entries, "count": len(entries)})
                return

            if path == "/api/audit/download":
                entries = ctx.db.store.read_audits(hid, 1000)
                buf = io.StringIO()
                cols = [
                    "logged_at_utc", "event_type", "visit_id", "patient_id", "patient_name", "nurse_id",
                    "source_type", "system_triage_level", "system_department", "final_triage_level",
                    "final_department", "overridden", "override_reason", "triggered_rule_ids",
                    "system_red_flags", "confidence",
                ]
                writer = csv.DictWriter(buf, fieldnames=cols)
                writer.writeheader()
                for e in entries:
                    row = {k: e.get(k, "") for k in cols}
                    row["triggered_rule_ids"] = ";".join(e.get("triggered_rule_ids") or [])
                    row["system_red_flags"] = ";".join(e.get("system_red_flags") or [])
                    writer.writerow(row)
                raw = buf.getvalue().encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="triageguard_audit_log.csv"')
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self._send_json({"error": f"Not found: {path}"}, status=404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json_body()
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": f"Invalid JSON body: {exc}"}, status=400)
                return

            if path == "/api/auth/register":
                ok, res = ctx.db.register_hospital(
                    hospital_name=str(body.get("hospital_name") or ""),
                    staff_name=str(body.get("staff_name") or ""),
                    username=str(body.get("username") or ""),
                    password=str(body.get("password") or ""),
                    role=str(body.get("role") or "Triage Nurse"),
                )
                if not ok:
                    self._send_json(res, status=400)
                    return
                cookie = f"tg_session={res['token']}; Path=/; HttpOnly; SameSite=Lax; Max-Age=604800"
                self._send_json({"ok": True, **res}, extra_cookie=cookie)
                return

            if path == "/api/auth/login":
                ok, res = ctx.db.login_hospital(
                    username=str(body.get("username") or ""),
                    password=str(body.get("password") or ""),
                )
                if not ok:
                    self._send_json(res, status=401)
                    return
                cookie = f"tg_session={res['token']}; Path=/; HttpOnly; SameSite=Lax; Max-Age=604800"
                self._send_json({"ok": True, **res}, extra_cookie=cookie)
                return

            if path == "/api/auth/logout":
                self._send_json({"ok": True}, extra_cookie="tg_session=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0")
                return

            user = self._require_user()
            if user is None:
                return
            hid = user["hospital_id"]

            if path == "/api/db/config":
                ok, msg = ctx.db.connect_mongo(
                    uri=str(body.get("mongodb_uri") or ""),
                    db_name=str(body.get("db_name") or "Hospital_DB"),
                    persist=True,
                    sync_hospital_id=hid,
                    sync_username=user.get("staff_username", ""),
                )
                status = 200 if ok else 400
                self._send_json({"ok": ok, "message": msg, **ctx.db.db_status(hid), **ctx._whatsapp_status()}, status=status)
                return

            if path == "/api/whatsapp/config":
                inst = str(body.get("instance_id") or "")
                wtok = str(body.get("token") or "")
                self._send_json(ctx.configure_whatsapp(inst, wtok, persist=True))
                return

            if path == "/api/triage":
                self._send_json(ctx.run_patient_triage(hid, body))
                return

            if path == "/api/queue/add":
                self._send_json(ctx.add_to_queue(hid, body))
                return

            if path == "/api/queue/rush":
                cnt = int(body.get("count", 5)) if isinstance(body, dict) else 5
                self._send_json(ctx.rush_append_five(hid, count=cnt))
                return

            if path == "/api/queue/override":
                vid = str(body.get("visit_id") or "").strip()
                if not vid:
                    self._send_json({"error": "visit_id is required"}, status=400)
                    return
                self._send_json(
                    ctx.override_queue_item(
                        hospital_id=hid,
                        visit_id=vid,
                        final_level=body.get("final_triage_level", body.get("triage_level", 3)),
                        final_department=str(body.get("final_department") or body.get("department") or "General Medicine"),
                        reason=str(body.get("reason") or "Manual Nurse Override"),
                        nurse_id=str(user.get("staff_name") or user.get("staff_username") or "Nurse_Desk_01"),
                    )
                )
                return

            if path == "/api/queue/age":
                mins = float(body.get("minutes", 20.0)) if isinstance(body, dict) else 20.0
                self._send_json(ctx.age_queue_wait(hid, minutes=mins))
                return

            if path in ("/api/queue/call_next", "/api/queue/seen"):
                vid = str(body.get("visit_id") or "").strip() or None
                self._send_json(ctx.call_next(hid, vid))
                return

            if path == "/api/queue/deteriorate":
                vid = str(body.get("visit_id") or "").strip()
                if not vid:
                    self._send_json({"error": "visit_id is required"}, status=400)
                    return
                new_spo2 = float(body.get("new_spo2", 88))
                new_note = str(body.get("new_complaint_note") or "sudden confusion / breathless")
                payload = ctx.deteriorate_patient(hid, vid, new_spo2=new_spo2, new_note=new_note)
                payload["audit_count"] = len(ctx.db.store.read_audits(hid, 200))
                self._send_json(payload)
                return

            if path == "/api/queue/escalate_action":
                vid = str(body.get("visit_id") or "").strip()
                action = str(body.get("action") or "").strip()
                if not vid or action not in ("blood_bank", "specialist"):
                    self._send_json({"error": "visit_id and action in {'blood_bank','specialist'} required"}, status=400)
                    return
                self._send_json(ctx.record_escalation_action(hid, vid, action))
                return

            if path == "/api/queue/reset":
                self._send_json(ctx.reset_queue(hid))
                return

            if path == "/api/doctor/connect":
                vid = str(body.get("visit_id") or "").strip() or None
                room = str(body.get("room") or "Doctor Room 1")
                sname = str(user.get("staff_name") or user.get("staff_username") or "Doctor_Desk")
                ok, res = ctx.connect_to_doctor(hid, visit_id=vid, room=room, staff_name=sname)
                self._send_json(res, status=200 if ok else 400)
                return

            if path == "/api/doctor/complete":
                vid = str(body.get("visit_id") or "").strip()
                if not vid:
                    self._send_json({"error": "visit_id is required"}, status=400)
                    return
                d_notes = str(body.get("doctor_notes") or "")
                rx_notes = str(body.get("prescription_notes") or "")
                sname = str(user.get("staff_name") or user.get("staff_username") or "Doctor_Desk")
                self._send_json(ctx.complete_doctor_consultation(hid, vid, doctor_notes=d_notes, prescription_notes=rx_notes, staff_name=sname))
                return

            if path == "/api/tracker/update_vitals":
                if not str(body.get("visit_id") or "").strip():
                    self._send_json({"error": "visit_id is required"}, status=400)
                    return
                self._send_json(ctx.update_patient_vitals(hid, body))
                return

            if path == "/api/verify_qr":
                token = str(body.get("token") or body.get("visit_id") or "")
                mark_v = bool(body.get("mark_verified", True))
                meth = str(body.get("method") or "")
                vname = str(user.get("staff_name") or user.get("staff_username") or "Counter_Desk")
                self._send_json(ctx.verify_qr(hid, token, mark_verified=mark_v, verifier_name=vname, method=meth))
                return

            if path == "/api/decode_qr_frame":
                img_b64 = str(body.get("image_base64") or "")
                run_ocr = bool(body.get("run_ocr_fallback", True))
                mark_v = bool(body.get("mark_verified", True))
                vname = str(user.get("staff_name") or user.get("staff_username") or "Counter_Desk")
                self._send_json(
                    ctx.decode_qr_frame(
                        hid,
                        img_b64,
                        verifier_name=vname,
                        run_ocr_fallback=run_ocr,
                        mark_verified=mark_v,
                    )
                )
                return

            if path == "/api/queue/whatsapp_log":
                vid = str(body.get("visit_id") or "").strip()
                mob = str(body.get("mobile_number") or "").strip()
                if not vid:
                    self._send_json({"error": "visit_id is required"}, status=400)
                    return
                host_hdr = str(self.headers.get("Host") or "127.0.0.1:8000")
                res = ctx.log_whatsapp_dispatch(
                    hospital_id=hid,
                    visit_id=vid,
                    mobile_number=mob,
                    nurse_id=str(user.get("staff_name") or user.get("staff_username") or "Nurse_Desk_01"),
                    image_base64=str(body.get("image_base64") or ""),
                    base_url=str(body.get("base_url") or f"http://{host_hdr}"),
                    auto_send=bool(body.get("auto_send", True)),
                    client_mode=str(body.get("client_mode") or "web"),
                )
                self._send_json(res)
                return

            if path == "/api/parse_document":
                text = str(body.get("text") or "")
                filename = str(body.get("filename") or "")
                img_b64 = str(body.get("image_base64") or "")
                self._send_json(parse_document_text(text=text, filename=filename, image_base64=img_b64))
                return

            if path == "/api/parse_voice":
                transcript = str(body.get("transcript") or body.get("text") or "")
                self._send_json(parse_voice_command(transcript))
                return

            if path == "/api/analyze_history_context":
                self._send_json(ctx.analyze_history_context_preview(hid, body))
                return

            if path == "/api/audit":
                entry = dict(body)
                entry.setdefault("logged_at_utc", _now_iso())
                entry.setdefault("event_type", "NURSE_OVERRIDE" if entry.get("overridden") else "TRIAGE_CONFIRM")
                self.db_entry = entry
                ctx.db.store.append_audit(hid, entry)
                ctx.audit.log_decision(entry)
                q_payload = ctx.add_to_queue(hid, body)
                entries = ctx.db.store.read_audits(hid, 200)
                self._send_json({"ok": True, "entry": entry, "audit_count": len(entries), **q_payload})
                return

            self._send_json({"error": f"Not found: {path}"}, status=404)

    return TriageHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="Run FirstPulse OPD Clinician-Assisting Workstation.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--models-dir", default="models")
    args = ap.parse_args()

    t0 = time.time()
    print("[FirstPulse OPD] Loading 5-fold TriageEngine & Hospital DB...", flush=True)
    if not HAS_QRCODE:
        print("[FirstPulse OPD] WARNING: 'qrcode' package not installed. Run 'pip install qrcode' for scannable ISO QR codes.", flush=True)
    ctx = AppContext(Path(args.data_dir), Path(args.models_dir), require_auth=True)
    print(f"[FirstPulse OPD] Ready in {time.time() - t0:.2f}s at http://{args.host}:{args.port}", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(ctx))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[FirstPulse OPD] Shutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
