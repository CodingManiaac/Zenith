"""Thread-safe clinical audit trail logger for TriageGuard human-in-the-loop UI."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


class ClinicalAuditLogger:
    """Appends clinician-reviewed triage decisions and overrides to a JSONL log."""

    def __init__(self, log_path: str | Path = "models/clinical_audit_log.jsonl") -> None:
        self.log_path = Path(log_path)
        self._lock = threading.Lock()

    def log_decision(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        entry = {
            "logged_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event_type": str(payload.get("event_type") or ("NURSE_OVERRIDE" if payload.get("overridden") else "TRIAGE_CONFIRM")),
            "visit_id": payload.get("visit_id", "OPD-LIVE"),
            "nurse_id": payload.get("nurse_id", "nurse_desk_1"),
            "source_type": payload.get("source_type", "nurse_ui"),
            "system_triage_level": str(payload.get("system_triage_level", "")),
            "system_department": payload.get("system_department", ""),
            "system_red_flags": payload.get("system_red_flags", []),
            "triggered_rule_ids": payload.get("triggered_rule_ids", []),
            "final_triage_level": str(payload.get("final_triage_level", "")),
            "final_department": payload.get("final_department", ""),
            "overridden": bool(payload.get("overridden", False)),
            "override_reason": str(payload.get("override_reason", "")).strip(),
            "confidence": payload.get("confidence"),
            "decision_reason": payload.get("decision_reason", ""),
        }
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def read_recent(self, limit: int = 25) -> List[Dict[str, Any]]:
        if not self.log_path.exists():
            return []
        with self._lock:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()
        out: List[Dict[str, Any]] = []
        for line in reversed(lines[-max(1, limit) :]):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out
