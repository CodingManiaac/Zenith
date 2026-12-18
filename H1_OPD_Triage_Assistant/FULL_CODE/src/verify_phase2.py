"""Comprehensive Phase 2 & Production API Verification Suite.

Run from the pack root:
    python FULL_CODE/src/verify_phase2.py
"""
from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

FULL_CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = FULL_CODE_DIR.parent
for p in (str(FULL_CODE_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.main import PRIORITY_RANK_MAP, AppContext, DEMO_PRESETS, compute_queue_wait_times, make_handler  # noqa: E402
from src.queue_simulator import run_wait_time_analysis  # noqa: E402

REQUIRED_QUEUE_KEYS = (
    "visit_id",
    "patient_id",
    "patient_name",
    "triage_level",
    "triage_label",
    "department",
    "chief_complaint",
    "age_years",
    "sex",
    "vitals_summary",
    "red_flags",
    "masking_alerts",
    "triggered_rules",
    "guided_questions",
    "confidence",
    "estimated_wait_min",
    "is_emergency",
    "is_deteriorated",
    "is_new",
    "escalation_actions",
    "qr_token",
    "added_ts",
)


def _assert_canonical_queue(payload: dict) -> None:
    assert "queue" in payload and "kpis" in payload
    q = payload["queue"]
    k = payload["kpis"]
    assert k["patients_waiting"] == len(q)

    em_items = [it for it in q if str(it["triage_level"]).upper() in ("1", "2", "ABSTAIN")]
    assert k["emergencies_at_front"] == len(em_items)

    expected_waits = compute_queue_wait_times(q)
    for idx, item in enumerate(q):
        for key in REQUIRED_QUEUE_KEYS:
            assert key in item, f"Missing canonical key: {key}"
            assert item[key] is not None, f"Null canonical key: {key}"
        expected_wait = expected_waits[idx]
        assert item["estimated_wait_min"] == expected_wait, f"Wait mismatch at idx {idx}: {item['estimated_wait_min']} != {expected_wait}"


def main() -> None:
    print("[1/4] Running OPD 2-Doctor Queue Simulator (arrival_log.csv)...")
    wt = run_wait_time_analysis(
        data_dir=Path("data"),
        oof_pred_path=Path("models/oof_predictions.csv"),
        test_pred_path=Path("submission/H1_predictions.csv"),
        out_json=Path("models/wait_time_summary.json"),
    )
    print(f"      Simulated {wt['total_visits_simulated']} visits | FCFS MAE={wt['fcfs_simulator_mae_vs_logged_min']}m")

    print("[2/4] Starting local FirstPulse OPD server with auth & persistent DB...")
    from src.audit_logger import ClinicalAuditLogger  # noqa: E402
    from src.database import SQLiteDocStore  # noqa: E402

    ctx = AppContext(Path("data"), Path("models"), require_auth=True)
    tmp_audit = Path("models/_verify_audit_tmp.jsonl")
    tmp_db = Path("models/_verify_hospital_tmp.db")
    for fp in (tmp_audit, tmp_db):
        if fp.exists():
            fp.unlink()
    ctx.audit = ClinicalAuditLogger(tmp_audit)
    ctx.db.close()
    ctx.db.sqlite_store = SQLiteDocStore(tmp_db)
    ctx.db.store = ctx.db.sqlite_store
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(ctx))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"

        def _req(path: str, data_obj: dict | None = None, token: str | None = None, method: str = "GET") -> dict:
            hdrs = {"Content-Type": "application/json"}
            if token:
                hdrs["Authorization"] = f"Bearer {token}"
            payload = json.dumps(data_obj).encode("utf-8") if data_obj is not None else (b"{}" if method == "POST" else None)
            req = urllib.request.Request(f"{base}{path}", data=payload, headers=hdrs, method=method)
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read().decode("utf-8")
                return json.loads(raw) if raw.startswith("{") else {"raw": raw}

        # Verify 401 before login
        try:
            _req("/api/queue")
            raise AssertionError("Expected 401 when unauthenticated")
        except urllib.error.HTTPError as e:
            assert e.code == 401

        # Register + Login hospital staff account
        reg = _req("/api/auth/register", {
            "hospital_name": "Chandrapuri Verify Hospital",
            "staff_name": "Nurse Anjali",
            "username": "verify_nurse",
            "password": "secret123",
            "role": "Triage Nurse",
        }, method="POST")
        assert reg["ok"] is True and reg["token"]
        login = _req("/api/auth/login", {"username": "verify_nurse", "password": "secret123"}, method="POST")
        tok = login["token"]
        auth_hdr = {"Content-Type": "application/json", "Authorization": f"Bearer {tok}"}

        print("[3/4] Testing clean empty DB queue, Rush (+5), Deteriorate, Call Next, Tracker & QR...")
        q0 = _req("/api/queue", token=tok)
        _assert_canonical_queue(q0)
        assert q0["kpis"]["patients_waiting"] == 0, "Expected clean 0-patient queue on fresh hospital"

        # Rush: strictly +5 patients, sorted L1 -> ABSTAIN -> L2 -> L3 -> L4 -> L5
        q_rush = _req("/api/queue/rush", {}, token=tok, method="POST")
        _assert_canonical_queue(q_rush)
        assert q_rush["kpis"]["patients_waiting"] == 5
        ranks = [PRIORITY_RANK_MAP[str(it["triage_level"]).upper()] for it in q_rush["queue"]]
        assert ranks == sorted(ranks), f"Queue not strictly sorted: {ranks}"
        print(
            f"      Rush OK: waiting={q_rush['kpis']['patients_waiting']}, "
            f"emergencies={q_rush['kpis']['emergencies_at_front']}, "
            f"avg_em_wait={q_rush['kpis']['avg_emergency_wait_min']}m"
        )

        # Deteriorate: pick any routine/non-L1 patient and drop SpO2 to 88 -> must jump to #1!
        target_vid = next((it["visit_id"] for it in q_rush["queue"] if str(it["triage_level"]) in ("3", "4", "5")), q_rush["queue"][-1]["visit_id"])
        q_det = _req("/api/queue/deteriorate", {
            "visit_id": target_vid, "new_spo2": 88, "new_complaint_note": "sudden confusion / breathless"
        }, token=tok, method="POST")
        _assert_canonical_queue(q_det)
        assert q_det["queue"][0]["visit_id"] == target_vid
        assert q_det["queue"][0]["is_deteriorated"] is True
        assert int(q_det["queue"][0]["triage_level"]) <= 2
        print(f"      Deteriorate OK: {target_vid} jumped to #1 (Level {q_det['queue'][0]['triage_level']})")

        # Call Next
        q_next = _req("/api/queue/call_next", {}, token=tok, method="POST")
        _assert_canonical_queue(q_next)
        assert q_next["kpis"]["patients_waiting"] == 4

        tr = _req("/api/tracker", token=tok)
        assert "patients" in tr and "counts" in tr
        assert tr["counts"]["seen"] >= 1
        assert tr["counts"]["all"] == len(tr["patients"])
        for p in tr["patients"]:
            for k in ("visit_id", "patient_id", "patient_name", "triage_level", "triage_label", "department",
                      "chief_complaint", "vitals_summary", "cleaned_vitals", "section8_checks",
                      "timeline", "status_pill", "qr_token", "estimated_wait_min"):
                assert k in p and p[k] is not None, f"Tracker field missing/null: {k}"
            assert len(p["timeline"]) >= 1
        print(f"      Tracker OK: total={tr['counts']['all']}, seen={tr['counts']['seen']}, deteriorated={tr['counts']['deteriorated']}")

        # Returning Patient Longitudinal Lookup + DB Persistence Test
        ramesh_rec = {
            "visit_id": "RAMESH-V1", "patient_name": "Ramesh Kumar", "patient_mobile": "9876543210", "age_years": 56, "sex": "M",
            "arrival_mode": "walk-in", "bp_systolic": 134, "bp_diastolic": 84, "pulse_bpm": 88,
            "temp_c": 37.0, "spo2_pct": 98,
            "chief_complaint": "persistent cough since 5 days",
            "known_conditions": "T2DM", "current_medications": "metformin 500",
        }
        pred_r1 = _req("/api/triage", ramesh_rec, token=tok, method="POST")
        _req("/api/audit", {
            "visit_id": "RAMESH-V1", "patient_name": "Ramesh Kumar", "patient_mobile": "9876543210",
            "system_triage_level": str(pred_r1["triage_level"]),
            "final_triage_level": str(pred_r1["triage_level"]),
            "final_department": pred_r1["department"],
            "raw_record": ramesh_rec, "prediction": pred_r1,
        }, token=tok, method="POST")
        lk_mob = _req("/api/patients/lookup?q=9876543210", token=tok)
        assert len(lk_mob["patients"]) == 1 and lk_mob["patients"][0]["mobile_number"] == "+919876543210"
        wa_out = _req("/api/queue/whatsapp_log", {"visit_id": "RAMESH-V1", "mobile_number": "9876543210"}, token=tok, method="POST")
        assert wa_out["ok"] is True and wa_out["wa_digits"] == "919876543210"
        v_mob = _req("/api/verify_qr", {"token": "9876543210"}, token=tok, method="POST")
        assert v_mob["valid"] is True and v_mob["patient"]["visit_id"] == "RAMESH-V1"
        lk = _req("/api/patients/lookup?q=Ramesh", token=tok)
        assert len(lk["patients"]) == 1
        ramesh_pid = lk["patients"][0]["patient_id"]
        assert ramesh_pid.startswith("PT-") and len(lk["patients"][0]["visit_history"]) == 1
        # Second visit with blank conditions -> prior history auto-loaded!
        pred_r2 = _req("/api/triage", {
            "visit_id": "RAMESH-V2", "patient_name": "Ramesh Kumar", "patient_id": ramesh_pid,
            "age_years": 56, "sex": "M", "arrival_mode": "walk-in",
            "bp_systolic": 128, "bp_diastolic": 80, "pulse_bpm": 96, "temp_c": 37.1, "spo2_pct": 97,
            "chief_complaint": "severe abdominal pain and vomiting",
            "known_conditions": "", "current_medications": "",
        }, token=tok, method="POST")
        assert pred_r2["is_returning"] is True and len(pred_r2["prior_visits"]) == 1
        assert pred_r2.get("history_impact", {}).get("has_prior") is True
        assert "Diabetes Mellitus" in pred_r2["doctor_brief"]["history_conditions"]
        print(f"      Returning Patient Persistence OK: {ramesh_pid} auto-loaded prior Diabetes & visit history")

        # QR Verification endpoint: authentic signed token, Visit ID lookup, tampered checksum, unrecognized
        valid_tok = q_next["queue"][0]["qr_token"]
        v_ok = _req("/api/verify_qr", {"token": valid_tok}, token=tok, method="POST")
        assert v_ok["valid"] is True and v_ok["status"] == "AUTHENTIC"
        assert v_ok["counter_verified"] is True and v_ok["legitimate"] is True
        assert v_ok["patient"]["visit_id"] == q_next["queue"][0]["visit_id"]
        clog = _req("/api/counter_log", token=tok)
        assert clog["counts"]["verified_legitimate"] >= 1 and len(clog["entries"]) >= 1
        verified_vid = q_next["queue"][0]["visit_id"]
        assert all(p["visit_id"] != verified_vid for p in clog["pending_list"]), "Verified patient must be removed from pending_list"
        assert any(v["visit_id"] == verified_vid for v in clog["verified_list"]), "Verified patient must appear in verified_list"

        qs = urllib.parse.urlencode({"visit_id": q_next["queue"][0]["visit_id"]})
        v_get = _req(f"/api/verify_qr?{qs}", token=tok)
        assert v_get["valid"] is True and v_get["status"] == "AUTHENTIC"

        tampered_obj = json.loads(valid_tok)
        tampered_obj["triage_level"] = 5
        v_bad = _req("/api/verify_qr", {"token": json.dumps(tampered_obj)}, token=tok, method="POST")
        assert v_bad["valid"] is False and v_bad["status"] == "TAMPERED"

        v_unk = _req("/api/verify_qr", {"token": "OPD-DOES-NOT-EXIST-999"}, token=tok, method="POST")
        assert v_unk["valid"] is False and v_unk["status"] == "UNRECOGNIZED"
        print("      QR Verification OK: authentic + GET Visit ID + tampered rejection + unrecognized")

        print("[4/4] Testing /api/triage (Bleed & ABSTAIN), /api/queue/escalate_action, /api/batch_sample, /api/audit, /api/db/status...")
        res_bld = _req("/api/triage", DEMO_PRESETS[2]["record"], token=tok, method="POST")
        assert int(res_bld["triage_level"]) <= 2
        assert res_bld["escalation_actions"]["needs_blood_bank"] is True
        assert 3 <= len(res_bld["section8_checks"]) <= 10
        assert len(res_bld["masking_checks"]) == 4

        for act in ("blood_bank", "specialist"):
            esc_out = _req("/api/queue/escalate_action", {"visit_id": res_bld["visit_id"], "action": act}, token=tok, method="POST")
            assert "action_message" in esc_out

        res_abs = _req("/api/triage", DEMO_PRESETS[3]["record"], token=tok, method="POST")
        assert res_abs["triage_level"] == "ABSTAIN"
        assert len(res_abs["guided_questions"]) >= 2

        res_anx = _req("/api/triage", {
            "visit_id": "DYN-ANX-01", "age_years": 32, "sex": "M", "arrival_mode": "walk-in",
            "bp_systolic": 120, "bp_diastolic": 80, "pulse_bpm": 84, "temp_c": 37.0, "spo2_pct": 98,
            "chief_complaint": "I get anxiety for small things and frequently I get tensed and everything starts",
            "known_conditions": "", "current_medications": "",
        }, token=tok, method="POST")
        assert int(res_anx["triage_level"]) in (4, 5) and res_anx["department"] == "Psychiatry"
        assert all(c["name"] != "Pregnancy BP" for c in res_anx["section8_checks"])

        doc_res = _req("/api/parse_document", {
            "filename": "rx_summary.txt",
            "text": "Dx: T2DM, High Cholesterol, Fatty Liver. Rx: Metformin 500mg, Atorvastatin 20mg, Atenolol 50mg. LDL: 168",
        }, token=tok, method="POST")
        assert "T2DM" in doc_res["conditions"] and "atorvastatin" in doc_res["medications"]
        assert len(doc_res["column_mapping"]) >= 4 and "suitability_summary" in doc_res
        doc_dolo = _req("/api/parse_document", {
            "filename": "rx_dolo.txt",
            "text": "Tab. Dolo 650 SOS, Paracetamol 500mg, Azithromycin 500mg",
        }, token=tok, method="POST")
        assert "Dolo 650" in doc_dolo["medications"] and "paracetamol" in doc_dolo["medications"] and "azithromycin" in doc_dolo["medications"]

        doc_anti = _req("/api/parse_document", {
            "filename": "rx_handwritten.txt",
            "text": "Cetrizine\nDiphenhy drgmine",
        }, token=tok, method="POST")
        assert "cetirizine" in doc_anti["medications"] and "diphenhydramine" in doc_anti["medications"]
        assert any("2nd-Gen Antihistamine" in m.get("tablet_type", "") for m in doc_anti["column_mapping"])
        assert any("1st-Gen Antihistamine" in m.get("tablet_type", "") for m in doc_anti["column_mapping"])

        t_rx = _req("/api/triage", {
            "visit_id": "DYN-RX-99", "age_years": 60, "sex": "M", "arrival_mode": "walk-in",
            "bp_systolic": 134, "bp_diastolic": 84, "pulse_bpm": 76, "temp_c": 36.8, "spo2_pct": 98,
            "chief_complaint": "pet mein gas aur ghabrahat",
            "known_conditions": doc_res["conditions_str"],
            "current_medications": doc_res["medications_str"],
            "uploaded_doc": doc_res,
        }, token=tok, method="POST")
        assert t_rx["prescription_analysis"] and len(t_rx["prescription_analysis"]["column_mapping"]) >= 4
        assert t_rx.get("rx_impact_comparison") and t_rx["rx_impact_comparison"]["with_rx"]["acuity_score"] >= t_rx["rx_impact_comparison"]["without_rx"]["acuity_score"]

        # Duplicate Dolo 650 + Paracetamol medicine validation check
        t_dolo = _req("/api/triage", {
            "visit_id": "DYN-DOLO-01", "age_years": 36, "sex": "M", "arrival_mode": "walk-in",
            "bp_systolic": 122, "bp_diastolic": 78, "pulse_bpm": 88, "temp_c": 37.9, "spo2_pct": 98,
            "chief_complaint": "high fever since 2 days",
            "known_conditions": "", "current_medications": doc_dolo["medications_str"],
            "uploaded_doc": doc_dolo,
        }, token=tok, method="POST")
        assert any(v.get("code") == "DUPLICATE_PARACETAMOL_STACK" for v in t_dolo.get("medicine_validations", []))

        # Live Previous Conditions & Context Intelligence preview API
        hx_prev = _req("/api/analyze_history_context", {
            "known_conditions": "Stroke / TIA Hx; Diabetes",
            "current_medications": "aspirin; metformin",
            "chief_complaint": "dizziness and weakness since 1 hour",
            "bp_systolic": 162, "bp_diastolic": 94,
        }, token=tok, method="POST")
        assert hx_prev["ok"] is True and hx_prev["condition_intelligence"]["triggered_count"] >= 2
        assert any(r["code"] == "COND_STROKE_NEURO_RISK" for r in hx_prev["condition_intelligence"]["active_rules"])

        # Strict verification gate -> Doctor Desk connect & complete + live vitals update
        unverified_vid = q_next["queue"][1]["visit_id"]
        unver_err = None
        try:
            _req("/api/doctor/connect", {"visit_id": unverified_vid, "room": "Doctor Room 1"}, token=tok, method="POST")
        except urllib.error.HTTPError as e:
            unver_err = e.code
        assert unver_err == 400, f"Unverified patient {unverified_vid} should be blocked from doctor connect (got {unver_err})"

        # RAMESH-V1 was already verified on line 197 -> connect to Doctor Room 1, then complete
        doc_conn = _req("/api/doctor/connect", {"visit_id": "RAMESH-V1", "room": "Doctor Room 1"}, token=tok, method="POST")
        assert doc_conn["ok"] is True and any(r["occupied"] and r["patient"]["visit_id"] == "RAMESH-V1" for r in doc_conn["consulting_rooms"])
        comp_res = _req("/api/doctor/complete", {
            "visit_id": "RAMESH-V1",
            "doctor_notes": "Managed in OPD Room 1", "prescription_notes": "Rest and hydration",
        }, token=tok, method="POST")
        assert comp_res["ok"] is True and not any(r["occupied"] for r in comp_res["consulting_rooms"])

        # Live vitals update in Tracker
        upd_trk = _req("/api/tracker/update_vitals", {
            "visit_id": unverified_vid, "spo2_pct": 89, "pulse_bpm": 124, "note": "Breathlessness progressed"
        }, token=tok, method="POST")
        assert upd_trk["ok"] is True

        # Multi-hospital strict data isolation check
        reg2 = _req("/api/auth/register", {
            "username": "verify_nurse_hosp2",
            "password": "verify-pass-456",
            "hospital_name": "Verify Second Hospital",
            "staff_name": "Nurse Priya",
            "role": "OPD Nurse",
        }, method="POST")
        tok2 = reg2["token"]
        q_h2 = _req("/api/queue", token=tok2)
        t_h2 = _req("/api/tracker", token=tok2)
        assert len(q_h2["queue"]) == 0 and len(t_h2["patients"]) == 0, "Hospital 2 leaked Hospital 1 data!"

        res_cert = _req("/api/triage", {
            "visit_id": "DYN-CERT-04", "age_years": 27, "sex": "M", "arrival_mode": "walk-in",
            "bp_systolic": 120, "bp_diastolic": 78, "pulse_bpm": 76, "temp_c": 36.8, "spo2_pct": 99,
            "chief_complaint": "I need a medical certificate for office leave",
            "known_conditions": "", "current_medications": "",
        }, token=tok, method="POST")
        assert int(res_cert["triage_level"]) == 5 and "certificate" in res_cert["level_reasoning"]["why_important"].lower()

        res_liv = _req("/api/triage", {
            "visit_id": "DYN-LIV-05", "age_years": 44, "sex": "M", "arrival_mode": "walk-in",
            "bp_systolic": 118, "bp_diastolic": 76, "pulse_bpm": 86, "temp_c": 36.8, "spo2_pct": 98,
            "chief_complaint": "jaundice, yellow eyes and dark urine since 4 days",
            "known_conditions": "Liver Disease", "current_medications": "lactulose",
        }, token=tok, method="POST")
        assert int(res_liv["triage_level"]) <= 4 and any("Hepatic" in c["name"] for c in res_liv["section8_checks"])

        # Strict Level 1-2 vs Level 3 border checks
        for vid_chk, cc_chk in (
            ("CAP-CHOKE-01", "previously had a choke in breathing yesterday, fine now"),
            ("CAP-PALP-02", "patient has observed abnormal palpitation since morning"),
            ("CAP-FEV-03", "severe fever and chills since 2 days"),
            ("CAP-NAUS-04", "severe nausea and vomiting since morning"),
        ):
            r_cap = _req("/api/triage", {
                "visit_id": vid_chk, "age_years": 38, "sex": "M", "arrival_mode": "walk-in",
                "bp_systolic": 122, "bp_diastolic": 78, "pulse_bpm": 88, "temp_c": 37.8, "spo2_pct": 98,
                "chief_complaint": cc_chk, "known_conditions": "", "current_medications": "",
            }, token=tok, method="POST")
            assert int(r_cap["triage_level"]) >= 3, f"{vid_chk} ({cc_chk}) escaped to Level {r_cap['triage_level']}"

        r_stroke = _req("/api/triage", {
            "visit_id": "CRIT-STRK-05", "age_years": 64, "sex": "M", "arrival_mode": "ambulance-referred",
            "bp_systolic": 168, "bp_diastolic": 96, "pulse_bpm": 92, "temp_c": 37.0, "spo2_pct": 96,
            "chief_complaint": "sudden stroke, face drooping and one-sided arm paralysis",
            "known_conditions": "HTN", "current_medications": "",
        }, token=tok, method="POST")
        assert int(r_stroke["triage_level"]) <= 2, f"True stroke should be L1/L2, got {r_stroke['triage_level']}"

        v_res = _req("/api/parse_voice", {
            "transcript": "58 male diabetic with high fever and chills"
        }, token=tok, method="POST")
        assert float(v_res["temp_c"]) >= 39.0 and int(v_res["pulse_bpm"]) >= 100 and "T2DM" in v_res["known_conditions"]

        q_ov = _req("/api/queue/override", {
            "visit_id": q_next["queue"][0]["visit_id"],
            "final_triage_level": 2,
            "final_department": "Emergency/Casualty",
            "reason": "Manual nurse check"
        }, token=tok, method="POST")
        _assert_canonical_queue(q_ov)

        q_aged = _req("/api/queue/age", {"minutes": 40}, token=tok, method="POST")
        _assert_canonical_queue(q_aged)

        q_crowd = _req("/api/queue/rush", {"count": 10}, token=tok, method="POST")
        _assert_canonical_queue(q_crowd)
        assert q_crowd["kpis"]["patients_waiting"] >= 14

        dec_empty = _req("/api/decode_qr_frame", {"image_base64": "", "run_ocr_fallback": False}, token=tok, method="POST")
        assert dec_empty.get("decoded") is False

        batch = _req("/api/batch_sample?n=35", token=tok)
        assert len(batch["rows"]) == 35
        db_st = _req("/api/db/status", token=tok)
        assert db_st["counts"]["patients"] >= 5
        aud = _req("/api/audit", token=tok)
        assert len(aud["entries"]) >= 1
        req_dl = urllib.request.Request(f"{base}/api/audit/download", headers=auth_hdr)
        with urllib.request.urlopen(req_dl, timeout=5) as r:
            assert "patient_id" in r.read().decode("utf-8")

    finally:
        server.shutdown()
        server.server_close()
        ctx.db.close()
        for fp in (tmp_audit, tmp_db):
            if fp.exists():
                try:
                    fp.unlink()
                except OSError:
                    pass

    print("\nALL PRODUCTION VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
