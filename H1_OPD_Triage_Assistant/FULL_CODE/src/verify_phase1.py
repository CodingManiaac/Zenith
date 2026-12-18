"""Comprehensive verification suite for Phase 1 TriageEngine & submission/H1_predictions.csv.

Run from the pack root:
    python FULL_CODE/src/verify_phase1.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

FULL_CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = FULL_CODE_DIR.parent
for p in (str(FULL_CODE_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import evaluate  # noqa: E402
from src.escalation_rules import evaluate_escalation  # noqa: E402
from src.inference import TriageEngine  # noqa: E402
from src.io_adapters import (  # noqa: E402
    BatchCSVAdapter,
    HardwareSensorAdapter,
    SimulatedStreamAdapter,
)
from src.vitals_cleaner import compute_age_years  # noqa: E402


def verify_submission_and_invariants(data_dir: Path, sub_path: Path) -> None:
    print("[1/4] Verifying submission schema & 1:1 test visit_id match...")
    sub_loaded = evaluate.load_submission(str(sub_path))
    test_df = BatchCSVAdapter(data_dir / "intake_test.csv").load_dataframe()

    assert len(sub_loaded) == len(test_df), f"Row count mismatch: {len(sub_loaded)} vs {len(test_df)}"
    assert set(sub_loaded["visit_id"]) == set(test_df["visit_id"]), "visit_id set mismatch with intake_test.csv!"

    merged = test_df.merge(sub_loaded, on="visit_id", how="inner")

    # Clinical & Primer Invariants on Test Predictions
    l1_l2_bad_dept = merged[(merged["p_level"].isin([1, 2])) & (merged["p_dept"] != "Emergency/Casualty")]
    assert len(l1_l2_bad_dept) == 0, f"Found {len(l1_l2_bad_dept)} L1/L2 rows not routed to Emergency/Casualty!"

    abs_nonempty_dept = merged[(merged["p_level"] == 0) & (merged["p_dept"] != "")]
    assert len(abs_nonempty_dept) == 0, f"Found {len(abs_nonempty_dept)} ABSTAIN rows with non-empty department!"

    non_abs_empty_dept = merged[(merged["p_level"] != 0) & (merged["p_dept"] == "")]
    assert len(non_abs_empty_dept) == 0, f"Found {len(non_abs_empty_dept)} non-ABSTAIN rows with empty department!"

    # Section 8 Mandatory Escalation Invariant on ALL 8,872 test rows
    print("[2/4] Verifying Section 8 critical-vital overrides & infant rules on 8,872 test rows...")
    l1_violations = 0
    l2_violations = 0
    infant_fever_rf_missing = 0
    infant_l5_violations = 0

    for row in merged.to_dict(orient="records"):
        esc = evaluate_escalation(row)
        pred_lvl = int(row["p_level"])  # 0 = ABSTAIN, 1..5 = level
        age_exact = compute_age_years(row.get("age_years"), row.get("age_months"))

        if esc.forced_level == 1 and pred_lvl != 1:
            l1_violations += 1
        if esc.forced_level == 2 and pred_lvl not in (1, 2):
            l2_violations += 1
        if "RF_HIGH_FEVER_INFANT" in esc.forced_red_flags and "RF_HIGH_FEVER_INFANT" not in row["p_flags"]:
            infant_fever_rf_missing += 1
        if age_exact < 0.25 and pred_lvl == 5:
            infant_l5_violations += 1

    print(
        f"      L1 override violations: {l1_violations} | "
        f"L2 override violations: {l2_violations} | "
        f"Infant fever RF missing: {infant_fever_rf_missing} | "
        f"Infant <3m Level-5 violations: {infant_l5_violations}"
    )
    assert l1_violations == 0
    assert l2_violations == 0
    assert infant_fever_rf_missing == 0
    assert infant_l5_violations == 0


def verify_live_engine_and_adapters(models_dir: Path) -> None:
    print("[3/4] Verifying TriageEngine.predict_one() latency, adapters, and clinical edge cases...")
    t0 = time.time()
    engine = TriageEngine.load(models_dir / "triage_engine.joblib")
    print(f"      Model loaded in {time.time() - t0:.2f}s")

    # Case A: SimulatedStreamAdapter — atypical diabetic cardiac equivalent ("gas + ghabrahat")
    stream = SimulatedStreamAdapter.from_single_patient(
        {
            "visit_id": "TEST-ATYP-01",
            "arrival_ts": "2026-09-02T09:15:00",
            "age_years": 68,
            "sex": "M",
            "arrival_mode": "brought by family",
            "bp_systolic": 140,
            "bp_diastolic": 88,
            "pulse_bpm": 78,
            "temp_c": 36.8,
            "spo2_pct": 97,
            "chief_complaint": "subah se pet mein gas aur ghabrahat ho rahi hai, paseena aa raha hai",
            "known_conditions": "T2DM; HTN",
            "current_medications": "metformin 500; atenolol 50",
        }
    )
    t1 = time.perf_counter()
    res_a = engine.predict_one(stream)
    dt_a = (time.perf_counter() - t1) * 1000.0
    print(
        f"      Case A (Atypical Diabetic + Beta-Blocker, {dt_a:.1f}ms): "
        f"level={res_a['triage_level']}, dept={res_a['department']}, "
        f"flags={res_a['red_flags']}, alerts={len(res_a['clinical_alerts'])}"
    )
    assert int(res_a["triage_level"]) <= 2, f"Expected emergency for atypical cardiac case, got {res_a}"

    # Case B: HardwareSensorAdapter — dirty vitals / critical SpO2 override (84%)
    hw = HardwareSensorAdapter(
        patient_context={
            "visit_id": "TEST-HW-01",
            "arrival_ts": "2026-09-02T09:20:00",
            "age_years": 54,
            "sex": "F",
            "arrival_mode": "walk-in",
            "bp_systolic": 70,
            "bp_diastolic": 110,  # swapped BP!
            "chief_complaint": "thoda sa saans phool raha hai",
        },
        simulated_frames=['{"temp_c": 102.2, "pulse_bpm": 118, "spo2_pct": 84}'],
    )
    t2 = time.perf_counter()
    res_b = engine.predict_one(hw)
    dt_b = (time.perf_counter() - t2) * 1000.0
    print(
        f"      Case B (Hardware Sensor + Swapped BP + F->C + SpO2 84%, {dt_b:.1f}ms): "
        f"level={res_b['triage_level']}, rules={[r['rule_id'] for r in res_b['triggered_critical_rules']]}, "
        f"reason={res_b['decision_reason']}"
    )
    assert int(res_b["triage_level"]) == 1, f"Expected Level 1 for SpO2 84%, got {res_b}"

    # Case C: Section 7 Unassessable ("OPD" + 0 usable vitals)
    res_c = engine.predict_one(
        {
            "visit_id": "TEST-UNASSESS-01",
            "arrival_ts": "2026-09-02T09:25:00",
            "age_years": 35,
            "sex": "M",
            "arrival_mode": "walk-in",
            "bp_systolic": 0,
            "bp_diastolic": 0,
            "chief_complaint": "OPD",
        }
    )
    print(
        f"      Case C (Unassessable): level={res_c['triage_level']}, "
        f"dept={res_c['department']!r}, p_unassess={res_c['unassessable_probability']}"
    )
    assert res_c["triage_level"] == "ABSTAIN" and res_c["department"] == ""


def inspect_oof_missed_emergencies(data_dir: Path, models_dir: Path) -> None:
    print("[4/4] Inspecting OOF missed emergencies & red-flag errors (top 10 examples)...")
    train_df = pd.read_csv(data_dir / "intake_train.csv", encoding="utf-8")
    truth_df = pd.read_csv(data_dir / "train_labels.csv", dtype=str, keep_default_na=False, encoding="utf-8")
    oof_df = pd.read_csv(models_dir / "oof_predictions.csv", dtype=str, keep_default_na=False, encoding="utf-8")

    m = train_df.merge(truth_df, on="visit_id").merge(
        oof_df, on="visit_id", suffixes=("_true", "_pred")
    )
    missed = m[(m["true_emergency"] == "1") & (~m["triage_level_pred"].isin(["1", "2", "ABSTAIN"]))]
    print(f"      Total missed emergencies in OOF: {len(missed)} / {int((m['true_emergency'] == '1').sum())}")
    for _, r in missed.head(10).iterrows():
        print(
            f"      - {r['visit_id']} | true={r['triage_level_true']} rf={r['red_flags_true']} | "
            f"pred={r['triage_level_pred']} (conf={r['confidence']}) | "
            f"age={r['age_years']}y | arr={r['arrival_mode']} | "
            f"BP={r['bp_systolic']}/{r['bp_diastolic']} HR={r['pulse_bpm']} T={r['temp_c']} SpO2={r['spo2_pct']} | "
            f"CC={str(r['chief_complaint'])[:80]!r}"
        )


def main() -> None:
    data_dir = Path("data")
    models_dir = Path("models")
    sub_path = Path("submission/H1_predictions.csv")

    verify_submission_and_invariants(data_dir, sub_path)
    verify_live_engine_and_adapters(models_dir)
    inspect_oof_missed_emergencies(data_dir, models_dir)
    print("\nALL PHASE 1 VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
