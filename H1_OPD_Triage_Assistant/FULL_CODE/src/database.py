"""Persistent hospital database, authentication & longitudinal patient registry.

Supports:
  - **MongoDB** (when ``pymongo`` is installed and a ``MONGODB_URI`` is configured via
    environment variable, ``models/db_config.json``, or ``POST /api/db/config``).
  - **Local Persistent SQLite Document Store** (built-in ``sqlite3`` zero-config fallback
    at ``models/triageguard_hospital.db``) storing the exact same JSON collections:
    ``hospitals``, ``patients``, ``queue_items``, and ``audit_logs``.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

try:
    import pymongo  # type: ignore[import-not-found]

    HAS_PYMONGO = True
except ImportError:
    pymongo = None
    HAS_PYMONGO = False

try:
    import dns.resolver  # type: ignore[import-not-found]  # noqa: F401

    HAS_DNSPYTHON = True
except ImportError:
    HAS_DNSPYTHON = False

try:
    import certifi  # type: ignore[import-not-found]

    HAS_CERTIFI = True
except ImportError:
    certifi = None
    HAS_CERTIFI = False


def _session_secret() -> str:
    """Return session HMAC signing key from env, or deterministic local-dev fallback."""
    return (os.environ.get("FIRSTPULSE_SESSION_SECRET") or "").strip() or "firstpulse-opd-local-dev-session-key"


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def _hash_password(password: str, salt_hex: Optional[str] = None) -> str:
    salt = bytes.fromhex(salt_hex) if salt_hex else os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"{salt.hex()}:{dk.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    if ":" not in stored:
        return False
    salt_hex, dk_hex = stored.split(":", 1)
    candidate = _hash_password(password, salt_hex=salt_hex).split(":", 1)[1]
    return hmac.compare_digest(candidate, dk_hex)


class SQLiteDocStore:
    """Thread-safe local SQLite JSON collection backend (zero external dependencies)."""

    backend_name = "sqlite_local"

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS hospitals (
                    hospital_id TEXT NOT NULL,
                    staff_username TEXT PRIMARY KEY,
                    doc_json TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS patients (
                    hospital_id TEXT NOT NULL,
                    patient_id TEXT NOT NULL,
                    patient_name_lower TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    doc_json TEXT NOT NULL,
                    PRIMARY KEY (hospital_id, patient_id)
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_pat_name ON patients (hospital_id, patient_name_lower)"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS queue_items (
                    hospital_id TEXT NOT NULL,
                    visit_id TEXT NOT NULL,
                    doc_json TEXT NOT NULL,
                    PRIMARY KEY (hospital_id, visit_id)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    hospital_id TEXT NOT NULL,
                    logged_at_utc TEXT NOT NULL,
                    doc_json TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def get_staff_by_username(self, username_lower: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT doc_json FROM hospitals WHERE staff_username = ?",
                (username_lower,),
            ).fetchone()
            return json.loads(row[0]) if row else None

    def save_staff(self, doc: Dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO hospitals (hospital_id, staff_username, doc_json) VALUES (?, ?, ?)",
                (doc["hospital_id"], doc["staff_username_lower"], json.dumps(doc, ensure_ascii=False)),
            )
            self._conn.commit()

    def get_patient(self, hospital_id: str, patient_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT doc_json FROM patients WHERE hospital_id = ? AND patient_id = ?",
                (hospital_id, patient_id),
            ).fetchone()
            return json.loads(row[0]) if row else None

    def find_patients(self, hospital_id: str, query: str, limit: int = 12) -> List[Dict[str, Any]]:
        q = query.strip().lower()
        with self._lock:
            if not q:
                rows = self._conn.execute(
                    "SELECT doc_json FROM patients WHERE hospital_id = ? ORDER BY updated_at DESC LIMIT ?",
                    (hospital_id, limit),
                ).fetchall()
            else:
                like = f"%{q}%"
                rows = self._conn.execute(
                    """
                    SELECT doc_json FROM patients
                    WHERE hospital_id = ? AND (patient_name_lower LIKE ? OR LOWER(patient_id) LIKE ? OR LOWER(doc_json) LIKE ?)
                    ORDER BY updated_at DESC LIMIT ?
                    """,
                    (hospital_id, like, like, like, limit),
                ).fetchall()
            return [json.loads(r[0]) for r in rows]

    def save_patient(self, doc: Dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO patients (hospital_id, patient_id, patient_name_lower, updated_at, doc_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    doc["hospital_id"],
                    doc["patient_id"],
                    doc["patient_name"].strip().lower(),
                    doc.get("updated_at") or _now_iso(),
                    json.dumps(doc, ensure_ascii=False),
                ),
            )
            self._conn.commit()

    def list_queue(self, hospital_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT doc_json FROM queue_items WHERE hospital_id = ?",
                (hospital_id,),
            ).fetchall()
            return [json.loads(r[0]) for r in rows]

    def upsert_queue_item(self, hospital_id: str, visit_id: str, doc: Dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO queue_items (hospital_id, visit_id, doc_json) VALUES (?, ?, ?)",
                (hospital_id, visit_id, json.dumps(doc, ensure_ascii=False)),
            )
            self._conn.commit()

    def delete_queue_item(self, hospital_id: str, visit_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM queue_items WHERE hospital_id = ? AND visit_id = ?",
                (hospital_id, visit_id),
            )
            self._conn.commit()

    def clear_queue(self, hospital_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM queue_items WHERE hospital_id = ?", (hospital_id,))
            self._conn.commit()

    def append_audit(self, hospital_id: str, entry: Dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO audit_logs (hospital_id, logged_at_utc, doc_json) VALUES (?, ?, ?)",
                (hospital_id, str(entry.get("logged_at_utc") or _now_iso()), json.dumps(entry, ensure_ascii=False)),
            )
            self._conn.commit()

    def read_audits(self, hospital_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT doc_json FROM audit_logs WHERE hospital_id = ? ORDER BY id DESC LIMIT ?",
                (hospital_id, limit),
            ).fetchall()
            return [json.loads(r[0]) for r in rows]

    def stats(self, hospital_id: str) -> Dict[str, int]:
        with self._lock:
            n_pat = self._conn.execute(
                "SELECT COUNT(*) FROM patients WHERE hospital_id = ?", (hospital_id,)
            ).fetchone()[0]
            n_q = self._conn.execute(
                "SELECT COUNT(*) FROM queue_items WHERE hospital_id = ?", (hospital_id,)
            ).fetchone()[0]
            n_aud = self._conn.execute(
                "SELECT COUNT(*) FROM audit_logs WHERE hospital_id = ?", (hospital_id,)
            ).fetchone()[0]
            return {"patients": int(n_pat), "active_queue": int(n_q), "audit_entries": int(n_aud)}

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass


class MongoDocStore:
    """MongoDB collection backend mirroring SQLiteDocStore collections."""

    backend_name = "mongodb"

    def __init__(self, uri: str, db_name: str = "Hospital_DB") -> None:
        if not HAS_PYMONGO:
            raise RuntimeError("pymongo is not installed. Run: pip install \"pymongo[srv]\" certifi")
        if uri.strip().lower().startswith("mongodb+srv://") and not HAS_DNSPYTHON:
            raise RuntimeError("MongoDB Atlas SRV requires dnspython. Run: pip install \"pymongo[srv]\" certifi")
        self.uri = uri
        self.db_name = db_name
        client_kwargs: Dict[str, Any] = {"serverSelectionTimeoutMS": 5000}
        if HAS_CERTIFI and ("mongodb+srv://" in uri.lower() or "tls=true" in uri.lower() or "ssl=true" in uri.lower()):
            client_kwargs["tlsCAFile"] = certifi.where()
        self.client = pymongo.MongoClient(uri, **client_kwargs)
        self.client.admin.command("ping")
        self.db = self.client[db_name]
        self.db.hospitals.create_index("staff_username_lower", unique=True)
        self.db.patients.create_index([("hospital_id", 1), ("patient_id", 1)], unique=True)
        self.db.patients.create_index([("hospital_id", 1), ("patient_name_lower", 1)])
        self.db.queue_items.create_index([("hospital_id", 1), ("visit_id", 1)], unique=True)
        self.db.audit_logs.create_index([("hospital_id", 1), ("logged_at_utc", -1)])

    @staticmethod
    def _clean(doc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not doc:
            return None
        d = dict(doc)
        d.pop("_id", None)
        return d

    def get_staff_by_username(self, username_lower: str) -> Optional[Dict[str, Any]]:
        return self._clean(self.db.hospitals.find_one({"staff_username_lower": username_lower}))

    def save_staff(self, doc: Dict[str, Any]) -> None:
        self.db.hospitals.replace_one({"staff_username_lower": doc["staff_username_lower"]}, dict(doc), upsert=True)

    def get_patient(self, hospital_id: str, patient_id: str) -> Optional[Dict[str, Any]]:
        return self._clean(self.db.patients.find_one({"hospital_id": hospital_id, "patient_id": patient_id}))

    def find_patients(self, hospital_id: str, query: str, limit: int = 12) -> List[Dict[str, Any]]:
        q = query.strip().lower()
        filt: Dict[str, Any] = {"hospital_id": hospital_id}
        if q:
            safe_q = re.escape(q)
            filt["$or"] = [
                {"patient_name_lower": {"$regex": safe_q}},
                {"patient_id": {"$regex": safe_q, "$options": "i"}},
                {"mobile_digits": {"$regex": safe_q}},
                {"mobile_number": {"$regex": safe_q, "$options": "i"}},
            ]
        cur = self.db.patients.find(filt).sort("updated_at", -1).limit(limit)
        return [self._clean(d) for d in cur if d]

    def save_patient(self, doc: Dict[str, Any]) -> None:
        d = dict(doc)
        d["patient_name_lower"] = d["patient_name"].strip().lower()
        self.db.patients.replace_one(
            {"hospital_id": d["hospital_id"], "patient_id": d["patient_id"]}, d, upsert=True
        )

    def list_queue(self, hospital_id: str) -> List[Dict[str, Any]]:
        return [self._clean(d) for d in self.db.queue_items.find({"hospital_id": hospital_id}) if d]

    def upsert_queue_item(self, hospital_id: str, visit_id: str, doc: Dict[str, Any]) -> None:
        d = dict(doc)
        d["hospital_id"] = hospital_id
        self.db.queue_items.replace_one({"hospital_id": hospital_id, "visit_id": visit_id}, d, upsert=True)

    def delete_queue_item(self, hospital_id: str, visit_id: str) -> None:
        self.db.queue_items.delete_one({"hospital_id": hospital_id, "visit_id": visit_id})

    def clear_queue(self, hospital_id: str) -> None:
        self.db.queue_items.delete_many({"hospital_id": hospital_id})

    def append_audit(self, hospital_id: str, entry: Dict[str, Any]) -> None:
        d = dict(entry)
        d["hospital_id"] = hospital_id
        self.db.audit_logs.insert_one(d)

    def read_audits(self, hospital_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        cur = self.db.audit_logs.find({"hospital_id": hospital_id}).sort("_id", -1).limit(limit)
        return [self._clean(d) for d in cur if d]

    def stats(self, hospital_id: str) -> Dict[str, int]:
        return {
            "patients": int(self.db.patients.count_documents({"hospital_id": hospital_id})),
            "active_queue": int(self.db.queue_items.count_documents({"hospital_id": hospital_id})),
            "audit_entries": int(self.db.audit_logs.count_documents({"hospital_id": hospital_id})),
        }

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:  # noqa: BLE001
            pass


class HospitalDatabase:
    """High-level auth + longitudinal patient + queue + audit manager."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.models_dir / "db_config.json"
        self.sqlite_store = SQLiteDocStore(self.models_dir / "triageguard_hospital.db")
        self.store: Any = self.sqlite_store
        self.mongo_uri: str = ""
        self.mongo_error: str = ""
        self._load_saved_mongo_if_configured()

    def close(self) -> None:
        if self.store is not None and self.store is not self.sqlite_store and hasattr(self.store, "close"):
            self.store.close()
        if self.sqlite_store is not None and hasattr(self.sqlite_store, "close"):
            self.sqlite_store.close()

    @staticmethod
    def _has_uri_placeholders(uri: str) -> bool:
        low = (uri or "").lower()
        return any(
            token in low
            for token in (
                "<username>",
                "<db_username>",
                "<user>",
                "<password>",
                "<db_password>",
                "<cluster",
                "<vishcluster",
            )
        )

    def _load_saved_mongo_if_configured(self) -> None:
        env_vars: Dict[str, str] = {}
        env_file = self.models_dir.parent / ".env"
        if env_file.exists():
            try:
                for line in env_file.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if not s or s.startswith("#") or "=" not in s:
                        continue
                    k, v = s.split("=", 1)
                    env_vars[k.strip()] = v.strip().strip('"').strip("'")
            except Exception:  # noqa: BLE001
                pass

        uri = (os.environ.get("MONGODB_URI") or env_vars.get("MONGODB_URI") or "").strip()
        db_name = (os.environ.get("MONGODB_DB") or env_vars.get("MONGODB_DB") or "Hospital_DB").strip() or "Hospital_DB"
        if not uri and self.config_path.exists():
            try:
                cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
                uri = str(cfg.get("mongodb_uri") or "").strip()
                db_name = str(cfg.get("db_name") or "Hospital_DB").strip() or "Hospital_DB"
            except Exception:  # noqa: BLE001
                uri = ""
        if uri and not self._has_uri_placeholders(uri):
            ok, msg = self.connect_mongo(uri, db_name=db_name, persist=False)
            if not ok:
                self.mongo_error = msg

    def _sync_sqlite_to_mongo(self, mongo: MongoDocStore, hospital_id: str, username: str = "") -> int:
        synced = 0
        if username:
            staff = self.sqlite_store.get_staff_by_username(username.strip().lower())
            if staff and not mongo.get_staff_by_username(staff["staff_username_lower"]):
                mongo.save_staff(staff)
                synced += 1
        if hospital_id:
            for p in self.sqlite_store.find_patients(hospital_id, "", limit=500):
                if not mongo.get_patient(hospital_id, p["patient_id"]):
                    mongo.save_patient(p)
                    synced += 1
            for q in self.sqlite_store.list_queue(hospital_id):
                mongo.upsert_queue_item(hospital_id, q["visit_id"], q)
                synced += 1
        return synced

    def connect_mongo(
        self,
        uri: str,
        db_name: str = "Hospital_DB",
        persist: bool = True,
        sync_hospital_id: str = "",
        sync_username: str = "",
    ) -> Tuple[bool, str]:
        clean_uri = (uri or "").strip()
        if not clean_uri:
            self.store = self.sqlite_store
            self.mongo_uri = ""
            self.mongo_error = ""
            if persist and self.config_path.exists():
                self.config_path.unlink()
            return True, "Switched back to local persistent SQLite store."

        if self._has_uri_placeholders(clean_uri):
            msg = "Replace placeholder <user> / <password> / <cluster> tokens in MONGODB_URI first."
            self.mongo_error = msg
            return False, msg

        if not HAS_PYMONGO:
            msg = "pymongo is not installed. Run: pip install \"pymongo[srv]\" certifi"
            self.mongo_error = msg
            return False, msg

        resolved_db = (db_name or "").strip() or "Hospital_DB"
        try:
            uri_db = urlparse(clean_uri).path.strip("/")
        except Exception:  # noqa: BLE001
            uri_db = ""
        if uri_db and resolved_db in ("Hospital_DB", "triageguard"):
            resolved_db = uri_db

        try:
            mongo = MongoDocStore(clean_uri, db_name=resolved_db)
            synced = self._sync_sqlite_to_mongo(mongo, sync_hospital_id, sync_username) if sync_hospital_id else 0
            self.store = mongo
            self.mongo_uri = clean_uri
            self.mongo_error = ""
            if persist:
                self.config_path.write_text(
                    json.dumps({"mongodb_uri": clean_uri, "db_name": resolved_db}, indent=2),
                    encoding="utf-8",
                )
            extra = f" (synced {synced} local record(s) to Atlas)" if synced else ""
            return True, f"Connected to MongoDB Atlas database '{resolved_db}' successfully{extra}."
        except Exception as exc:  # noqa: BLE001
            msg = f"MongoDB connection failed: {exc}"
            self.mongo_error = msg
            return False, msg

    def db_status(self, hospital_id: str) -> Dict[str, Any]:
        counts = self.store.stats(hospital_id)
        masked_uri = ""
        if self.mongo_uri:
            masked_uri = self.mongo_uri.split("@")[-1] if "@" in self.mongo_uri else self.mongo_uri[:32]
        return {
            "backend": self.store.backend_name,
            "pymongo_installed": HAS_PYMONGO,
            "mongo_connected": self.store.backend_name == "mongodb",
            "mongo_host": masked_uri,
            "mongo_error": self.mongo_error,
            "local_db_path": str(self.sqlite_store.db_path),
            "counts": counts,
        }

    # ------------------------------------------------------------------
    # Hospital & Staff Authentication
    # ------------------------------------------------------------------
    @staticmethod
    def _sign_session(user_doc: Dict[str, Any]) -> str:
        payload = {
            "hospital_id": user_doc["hospital_id"],
            "hospital_name": user_doc["hospital_name"],
            "staff_username": user_doc["staff_username"],
            "staff_name": user_doc["staff_name"],
            "role": user_doc.get("role", "Triage Nurse"),
            "exp": int(time.time()) + 86400 * 7,
        }
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        sig = hmac.new(_session_secret().encode("utf-8"), raw.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
        import base64

        b64 = base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii")
        return f"{b64}.{sig}"

    @staticmethod
    def verify_session(token: str) -> Optional[Dict[str, Any]]:
        if not token or "." not in token:
            return None
        try:
            import base64

            b64, sig = token.strip().split(".", 1)
            raw = base64.urlsafe_b64decode(b64.encode("ascii")).decode("utf-8")
            expected = hmac.new(
                _session_secret().encode("utf-8"), raw.encode("utf-8"), hashlib.sha256
            ).hexdigest()[:24]
            if not hmac.compare_digest(sig, expected):
                return None
            obj = json.loads(raw)
            if int(obj.get("exp", 0)) < int(time.time()):
                return None
            return obj
        except Exception:  # noqa: BLE001
            return None

    def register_hospital(
        self,
        hospital_name: str,
        staff_name: str,
        username: str,
        password: str,
        role: str = "Triage Nurse",
    ) -> Tuple[bool, Dict[str, Any]]:
        uname = (username or "").strip()
        uname_low = uname.lower()
        hname = (hospital_name or "").strip()
        sname = (staff_name or "").strip() or uname
        if len(hname) < 2 or len(uname_low) < 3 or len(password or "") < 4:
            return False, {"error": "Hospital name (>=2 chars), username (>=3 chars), and password (>=4 chars) required."}

        if self.store.get_staff_by_username(uname_low):
            return False, {"error": f"Staff account '{uname}' already exists. Please sign in instead."}

        slug = "".join(c for c in hname.upper() if c.isalnum())[:8] or "HOSP"
        hosp_id = f"HOSP-{slug}-{secrets.token_hex(2).upper()}"
        doc = {
            "hospital_id": hosp_id,
            "hospital_name": hname,
            "staff_username": uname,
            "staff_username_lower": uname_low,
            "staff_name": sname,
            "role": role.strip() or "Triage Nurse",
            "password_hash": _hash_password(password),
            "created_at": _now_iso(),
        }
        self.store.save_staff(doc)
        token = self._sign_session(doc)
        return True, {
            "token": token,
            "user": {
                "hospital_id": hosp_id,
                "hospital_name": hname,
                "staff_username": uname,
                "staff_name": sname,
                "role": doc["role"],
            },
        }

    def login_hospital(self, username: str, password: str) -> Tuple[bool, Dict[str, Any]]:
        uname_low = (username or "").strip().lower()
        doc = self.store.get_staff_by_username(uname_low)
        if not doc or not _verify_password(password or "", doc.get("password_hash", "")):
            return False, {"error": "Invalid staff username or password."}
        token = self._sign_session(doc)
        return True, {
            "token": token,
            "user": {
                "hospital_id": doc["hospital_id"],
                "hospital_name": doc["hospital_name"],
                "staff_username": doc["staff_username"],
                "staff_name": doc["staff_name"],
                "role": doc.get("role", "Triage Nurse"),
            },
        }

    # ------------------------------------------------------------------
    # Longitudinal Patient Profiles (Unique ID + Name + History + Docs)
    # ------------------------------------------------------------------
    def _merge_semicolon_field(self, old_val: str, new_val: str) -> str:
        items: List[str] = []
        seen: set[str] = set()
        for src in (old_val, new_val):
            for part in (src or "").replace(",", ";").split(";"):
                p = part.strip()
                if not p or p.lower() in {"nil", "none", "na", "n/a", "-"}:
                    continue
                if p.lower() not in seen:
                    seen.add(p.lower())
                    items.append(p)
        return "; ".join(items)

    def lookup_patients(self, hospital_id: str, query: str, limit: int = 12) -> List[Dict[str, Any]]:
        return self.store.find_patients(hospital_id, query, limit=limit)

    def get_patient(self, hospital_id: str, patient_id: str) -> Optional[Dict[str, Any]]:
        return self.store.get_patient(hospital_id, patient_id)

    @staticmethod
    def _clean_mobile(mobile: str) -> Tuple[str, str]:
        raw = (mobile or "").strip()
        digits = "".join(c for c in raw if c.isdigit())
        if len(digits) == 10:
            return f"+91{digits}", digits
        if len(digits) > 10 and digits.startswith("91"):
            return f"+{digits}", digits[-10:]
        return raw, digits

    def resolve_or_create_patient(
        self,
        hospital_id: str,
        patient_name: str,
        patient_id: str = "",
        mobile_number: str = "",
        age_years: Any = 35,
        age_months: Any = None,
        sex: str = "M",
        pregnant: str = "",
        known_conditions: str = "",
        current_medications: str = "",
        uploaded_doc: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        pid = (patient_id or "").strip()
        pname = (patient_name or "").strip() or "Walk-In Patient"
        clean_mob, mob_digits = self._clean_mobile(mobile_number)

        existing: Optional[Dict[str, Any]] = None
        if pid:
            existing = self.store.get_patient(hospital_id, pid)
        if existing is None and len(mob_digits) >= 7:
            m_hits = [
                p for p in self.store.find_patients(hospital_id, mob_digits, limit=10)
                if p.get("mobile_digits") == mob_digits
            ]
            if m_hits:
                existing = m_hits[0]
        if existing is None and pname != "Walk-In Patient":
            matches = [
                p for p in self.store.find_patients(hospital_id, pname, limit=10)
                if p.get("patient_name", "").strip().lower() == pname.lower()
            ]
            if matches:
                existing = matches[0]

        now = _now_iso()
        if existing is None:
            new_pid = pid or f"PT-{secrets.token_hex(3).upper()}"
            doc = {
                "hospital_id": hospital_id,
                "patient_id": new_pid,
                "patient_name": pname,
                "patient_name_lower": pname.lower(),
                "mobile_number": clean_mob,
                "mobile_digits": mob_digits,
                "age_years": int(age_years) if age_years is not None else 35,
                "age_months": int(age_months) if age_months is not None else None,
                "sex": str(sex or "M"),
                "pregnant": str(pregnant or ""),
                "known_conditions": self._merge_semicolon_field("", known_conditions),
                "current_medications": self._merge_semicolon_field("", current_medications),
                "uploaded_documents": [uploaded_doc] if uploaded_doc else [],
                "visit_history": [],
                "created_at": now,
                "updated_at": now,
            }
            self.store.save_patient(doc)
            return doc

        # Merge returning patient details cleanly
        existing["patient_name"] = pname if pname != "Walk-In Patient" else existing["patient_name"]
        existing["patient_name_lower"] = existing["patient_name"].strip().lower()
        if clean_mob:
            existing["mobile_number"] = clean_mob
            existing["mobile_digits"] = mob_digits
        if age_years is not None:
            existing["age_years"] = int(age_years)
        if age_months is not None:
            existing["age_months"] = int(age_months)
        if sex:
            existing["sex"] = str(sex)
        if pregnant is not None:
            existing["pregnant"] = str(pregnant)
        existing["known_conditions"] = self._merge_semicolon_field(
            existing.get("known_conditions", ""), known_conditions
        )
        existing["current_medications"] = self._merge_semicolon_field(
            existing.get("current_medications", ""), current_medications
        )
        if uploaded_doc:
            docs = list(existing.get("uploaded_documents") or [])
            docs.insert(0, uploaded_doc)
            existing["uploaded_documents"] = docs[:15]
        existing["updated_at"] = now
        self.store.save_patient(existing)
        return existing

    def record_patient_visit(
        self,
        hospital_id: str,
        patient_doc: Dict[str, Any],
        visit_summary: Dict[str, Any],
    ) -> Dict[str, Any]:
        pid = patient_doc["patient_id"]
        fresh = self.store.get_patient(hospital_id, pid) or patient_doc
        hist = [v for v in (fresh.get("visit_history") or []) if v.get("visit_id") != visit_summary.get("visit_id")]
        hist.insert(0, visit_summary)
        fresh["visit_history"] = hist[:25]
        fresh["updated_at"] = _now_iso()
        self.store.save_patient(fresh)
        return fresh
