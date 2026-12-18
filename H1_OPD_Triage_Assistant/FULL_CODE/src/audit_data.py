"""Deep Exploratory Data & Rule Audit for TriageGuard (Phase 0, Task 0.3).

Run from the pack root (e.g., ``H1_OPD_Triage_Assistant``):
    python FULL_CODE/src/audit_data.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

# Allow running directly (`python FULL_CODE/src/audit_data.py`) or as `python -m src.audit_data`
FULL_CODE_DIR = Path(__file__).resolve().parent.parent
if str(FULL_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(FULL_CODE_DIR))

from src.escalation_rules import evaluate_escalation  # noqa: E402
from src.io_adapters import BatchCSVAdapter  # noqa: E402
from src.vitals_cleaner import clean_vitals_df, compute_age_years  # noqa: E402

FEVER_TEXT_REGEX = (
    r"\bfever\b|\bbukhar\b|\bbukhaar\b|\bhararat\b|\btaap\b|\bthandi\b|\bchills\b|"
    r"\bjwar\b|\bkaichal\b|\bjvaram\b|\bबुखार\b|\bताप\b"
)


def _age_band(age_exact: float) -> str:
    if age_exact < 0.25:
        return "<3m"
    if age_exact < 2.0:
        return "3m-<2y"
    if age_exact < 12.0:
        return "2-<12y"
    if age_exact < 16.0:
        return "12-<16y"
    if age_exact < 60.0:
        return "16-<60y"
    return "60+y"


def _audit_vitals(df: pd.DataFrame, cleaned: pd.DataFrame) -> Dict[str, Any]:
    raw_s = pd.to_numeric(df["bp_systolic"], errors="coerce")
    raw_d = pd.to_numeric(df["bp_diastolic"], errors="coerce")
    raw_hr = pd.to_numeric(df["pulse_bpm"], errors="coerce")
    raw_t = pd.to_numeric(df["temp_c"], errors="coerce")
    raw_o = pd.to_numeric(df["spo2_pct"], errors="coerce")

    ages = pd.Series(
        [compute_age_years(y, m) for y, m in zip(df["age_years"], df["age_months"])],
        index=df.index,
    )
    bands = ages.map(_age_band)

    per_band = {}
    for band in ["<3m", "3m-<2y", "2-<12y", "12-<16y", "16-<60y", "60+y"]:
        sub = cleaned.loc[bands == band]
        n = len(sub)
        if n == 0:
            continue
        per_band[band] = {
            "n": int(n),
            "bp_pair_missing_pct": round(100.0 * float(sub["bp_pair_missing"].mean()), 2),
            "hr_missing_pct": round(100.0 * float(sub["hr_missing"].mean()), 2),
            "temp_missing_pct": round(100.0 * float(sub["temp_missing"].mean()), 2),
            "spo2_missing_pct": round(100.0 * float(sub["spo2_missing"].mean()), 2),
            "mean_usable_vitals": round(float(sub["n_usable_vitals"].mean()), 3),
        }

    return {
        "n_rows": int(len(df)),
        "bp_zero_any": int(((raw_s == 0) | (raw_d == 0)).sum()),
        "bp_zero_both": int(((raw_s == 0) & (raw_d == 0)).sum()),
        "bp_swapped": int(cleaned["bp_swapped"].sum()),
        "bp_out_of_range_or_zero": int(cleaned["bp_zero_or_invalid"].sum()),
        "bp_pair_missing_after_clean": int(cleaned["bp_pair_missing"].sum()),
        "temp_f_in_c_col": int(cleaned["temp_converted_from_f"].sum()),
        "temp_out_of_range_after_f": int(cleaned["temp_out_of_range"].sum()),
        "temp_missing_raw": int(raw_t.isna().sum()),
        "hr_out_of_range": int(cleaned["hr_out_of_range"].sum()),
        "hr_missing_raw": int(raw_hr.isna().sum()),
        "spo2_out_of_range": int(cleaned["spo2_out_of_range"].sum()),
        "spo2_missing_raw": int(raw_o.isna().sum()),
        "usable_vitals_dist": {
            str(k): int(v) for k, v in cleaned["n_usable_vitals"].value_counts().sort_index().items()
        },
        "missing_by_age_band": per_band,
    }


def _split_flags(val: Any) -> List[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return []
    return [tok.strip().upper() for tok in s.replace(",", ";").split(";") if tok.strip()]


def run_audit(data_dir: Path, out_json: Path | None = None) -> Dict[str, Any]:
    train_df = BatchCSVAdapter(data_dir / "intake_train.csv").load_dataframe()
    test_df = BatchCSVAdapter(data_dir / "intake_test.csv").load_dataframe()
    labels_df = pd.read_csv(data_dir / "train_labels.csv", dtype=str, keep_default_na=False, encoding="utf-8")
    rf_ref = pd.read_csv(data_dir / "red_flag_codes.csv", encoding="utf-8")
    dept_ref = pd.read_csv(data_dir / "departments.csv", encoding="utf-8")
    arrival_df = pd.read_csv(data_dir / "arrival_log.csv", encoding="utf-8")

    labels_df["triage_level_int"] = labels_df["triage_level"].astype(int)
    labels_df["true_emergency_int"] = labels_df["true_emergency"].astype(int)
    labels_df["assessable_int"] = labels_df["assessable"].astype(int)

    merged = train_df.merge(labels_df, on="visit_id", how="inner")
    if len(merged) != len(train_df):
        raise RuntimeError(f"Train/label join mismatch: {len(merged)} vs {len(train_df)}")

    # 1. Label distributions
    triage_counts = {
        str(k): int(v) for k, v in labels_df["triage_level_int"].value_counts().sort_index().items()
    }
    emerg_counts = {
        str(k): int(v) for k, v in labels_df["true_emergency_int"].value_counts().sort_index().items()
    }
    assess_counts = {
        str(k): int(v) for k, v in labels_df["assessable_int"].value_counts().sort_index().items()
    }

    dept_counts_raw = labels_df["department"].value_counts().to_dict()
    dept_counts = {d: int(dept_counts_raw.get(d, 0)) for d in dept_ref["department"]}

    rf_counter: Counter[str] = Counter()
    n_multi_rf = 0
    n_any_rf = 0
    for raw_rf in labels_df["red_flags"]:
        codes = sorted(set(_split_flags(raw_rf)))
        if codes:
            n_any_rf += 1
        if len(codes) > 1:
            n_multi_rf += 1
        rf_counter.update(codes)
    rf_counts = {code: int(rf_counter.get(code, 0)) for code in rf_ref["code"]}

    # 2. Vitals cleaning audit (train & test)
    clean_train = clean_vitals_df(train_df)
    clean_test = clean_vitals_df(test_df)
    vitals_train_audit = _audit_vitals(train_df, clean_train)
    vitals_test_audit = _audit_vitals(test_df, clean_test)

    # 3. Train vs Test temporal drift check
    def _cohort_profile(df: pd.DataFrame, cleaned: pd.DataFrame) -> Dict[str, Any]:
        ages = pd.Series(
            [compute_age_years(y, m) for y, m in zip(df["age_years"], df["age_months"])],
            index=df.index,
        )
        cc = df["chief_complaint"].fillna("").astype(str)
        fever_text = cc.str.contains(FEVER_TEXT_REGEX, case=False, regex=True)
        fever_temp = cleaned["temp_c"] >= 38.0
        preg_counts = df["pregnant"].fillna("").astype(str).replace("", "N/A").value_counts().to_dict()
        arrival_counts = df["arrival_mode"].fillna("").value_counts(normalize=True).to_dict()
        return {
            "n_rows": int(len(df)),
            "date_min": str(df["arrival_ts"].min()),
            "date_max": str(df["arrival_ts"].max()),
            "arrival_mode_pct": {k: round(100.0 * float(v), 2) for k, v in arrival_counts.items()},
            "fever_temp_ge_38_pct": round(100.0 * float(fever_temp.mean()), 2),
            "fever_text_pct": round(100.0 * float(fever_text.mean()), 2),
            "fever_either_pct": round(100.0 * float((fever_temp | fever_text).mean()), 2),
            "age_mean": round(float(ages.mean()), 2),
            "age_median": round(float(ages.median()), 2),
            "age_lt_3m_pct": round(100.0 * float((ages < 0.25).mean()), 2),
            "age_lt_12y_pct": round(100.0 * float((ages < 12.0).mean()), 2),
            "age_ge_60y_pct": round(100.0 * float((ages >= 60.0).mean()), 2),
            "pregnant_Y_pct_of_all": round(100.0 * float((df["pregnant"] == "Y").mean()), 2),
            "pregnant_counts": {str(k): int(v) for k, v in preg_counts.items()},
            "complaint_blank_pct": round(100.0 * float((cc.str.strip() == "").mean()), 2),
            "known_conditions_blank_pct": round(
                100.0 * float((df["known_conditions"].fillna("").astype(str).str.strip() == "").mean()), 2
            ),
            "current_meds_blank_pct": round(
                100.0 * float((df["current_medications"].fillna("").astype(str).str.strip() == "").mean()), 2
            ),
            "any_vital_missing_pct": round(
                100.0 * float((cleaned["n_usable_vitals"] < 4).mean()), 2
            ),
        }

    drift_train = _cohort_profile(train_df, clean_train)
    drift_test = _cohort_profile(test_df, clean_test)

    # 4. Escalation rule verification on intake_train.csv vs train_labels.csv
    records = merged.to_dict(orient="records")
    forced_levels: List[int | None] = []
    amber_floors: List[int | None] = []
    rule_hit_counts: Counter[str] = Counter()
    amber_hit_counts: Counter[str] = Counter()

    for rec in records:
        esc = evaluate_escalation(rec)
        forced_levels.append(esc.forced_level)
        amber_floors.append(esc.amber_floor_level)
        for r in esc.triggered_rules:
            rule_hit_counts[r.rule_id] += 1
        for r in esc.amber_rules:
            amber_hit_counts[r.rule_id] += 1

    merged["esc_forced_level"] = forced_levels
    merged["esc_amber_level"] = amber_floors
    merged["n_usable_vitals"] = clean_train["n_usable_vitals"].values
    merged["n_usable_vitals_sbp"] = clean_train["n_usable_vitals_sbp"].values

    crit_mask = merged["esc_forced_level"].notna()
    crit_df = merged.loc[crit_mask]
    # Under-triaged true emergency when critical escalation fires = forced_level > 2 on true_emergency == 1
    under_triaged_after_esc = int(
        ((crit_df["true_emergency_int"] == 1) & (crit_df["esc_forced_level"] > 2)).sum()
    )
    crit_true_emerg_precision = float((crit_df["true_emergency_int"] == 1).mean()) if len(crit_df) else 0.0
    l1_df = merged.loc[merged["esc_forced_level"] == 1]
    l2_df = merged.loc[merged["esc_forced_level"] == 2]

    # Inspect unassessable cases (assessable == 0)
    unassess_df = merged.loc[merged["assessable_int"] == 0]
    unassess_usable_dist = {
        str(k): int(v) for k, v in unassess_df["n_usable_vitals"].value_counts().sort_index().items()
    }
    unassess_usable_sbp_dist = {
        str(k): int(v) for k, v in unassess_df["n_usable_vitals_sbp"].value_counts().sort_index().items()
    }

    # 5. Arrival log summary (for Phase 2 stretch goal planning)
    arr_train = arrival_df.merge(
        labels_df[["visit_id", "true_emergency_int", "triage_level_int"]],
        on="visit_id",
        how="inner",
    )
    arr_ts = pd.to_datetime(arr_train["arrival_ts"])
    fcfs_ts = pd.to_datetime(arr_train["fcfs_consult_start_ts"])
    fcfs_wait_min = (fcfs_ts - arr_ts).dt.total_seconds() / 60.0
    arr_train["fcfs_wait_min"] = fcfs_wait_min
    em_wait = arr_train.loc[arr_train["true_emergency_int"] == 1, "fcfs_wait_min"]
    nonem_wait = arr_train.loc[arr_train["true_emergency_int"] == 0, "fcfs_wait_min"]

    report: Dict[str, Any] = {
        "labels": {
            "n_train": int(len(labels_df)),
            "triage_level_counts": triage_counts,
            "true_emergency_counts": emerg_counts,
            "assessable_counts": assess_counts,
            "department_counts": dept_counts,
            "visits_with_any_red_flag": int(n_any_rf),
            "visits_with_multiple_red_flags": int(n_multi_rf),
            "red_flag_counts": rf_counts,
        },
        "vitals_audit": {
            "train": vitals_train_audit,
            "test": vitals_test_audit,
        },
        "temporal_drift": {
            "train": drift_train,
            "test": drift_test,
        },
        "escalation_verification": {
            "n_critical_triggered": int(crit_mask.sum()),
            "n_level1_triggered": int(len(l1_df)),
            "n_level2_triggered": int(len(l2_df)),
            "critical_true_emergency_precision": round(crit_true_emerg_precision, 4),
            "n_true_emergencies_caught_by_vitals_alone": int((crit_df["true_emergency_int"] == 1).sum()),
            "n_total_true_emergencies": int((merged["true_emergency_int"] == 1).sum()),
            "n_under_triaged_true_emergencies_when_critical_triggered": under_triaged_after_esc,
            "level1_true_level_dist": {
                str(k): int(v) for k, v in l1_df["triage_level_int"].value_counts().sort_index().items()
            },
            "level2_true_level_dist": {
                str(k): int(v) for k, v in l2_df["triage_level_int"].value_counts().sort_index().items()
            },
            "critical_rule_hits": dict(rule_hit_counts.most_common()),
            "amber_triggered": int(merged["esc_amber_level"].notna().sum()),
            "amber_rule_hits": dict(amber_hit_counts.most_common()),
        },
        "unassessable_audit": {
            "n_unassessable": int(len(unassess_df)),
            "n_usable_vitals_dist": unassess_usable_dist,
            "n_usable_vitals_sbp_dist": unassess_usable_sbp_dist,
            "unassessable_true_emergency_count": int((unassess_df["true_emergency_int"] == 1).sum()),
        },
        "arrival_log_fcfs_baseline": {
            "total_rows": int(len(arrival_df)),
            "opd_days": int(arrival_df["opd_date"].nunique()),
            "mean_consult_minutes": round(float(arrival_df["consult_minutes"].mean()), 3),
            "train_emergency_fcfs_wait_mean_min": round(float(em_wait.mean()), 2),
            "train_emergency_fcfs_wait_median_min": round(float(em_wait.median()), 2),
            "train_emergency_fcfs_wait_p90_min": round(float(em_wait.quantile(0.9)), 2),
            "train_non_emergency_fcfs_wait_mean_min": round(float(nonem_wait.mean()), 2),
        },
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


def print_audit_report(rep: Dict[str, Any]) -> None:
    sep = "=" * 72
    print(sep)
    print("TRIAGEGUARD PHASE 0 — EXPLORATORY DATA & RULE AUDIT")
    print(sep)

    lb = rep["labels"]
    n_tr = lb["n_train"]
    print(f"\n[1] TRAIN LABEL DISTRIBUTIONS (n={n_tr})")
    print("  Triage Levels:", {k: f"{v} ({100*v/n_tr:.2f}%)" for k, v in lb["triage_level_counts"].items()})
    print("  True Emergency (1/2):", lb["true_emergency_counts"])
    print("  Assessable (0/1):", lb["assessable_counts"])
    print(f"  Visits with >=1 red flag: {lb['visits_with_any_red_flag']} | >=2 red flags: {lb['visits_with_multiple_red_flags']}")
    print("  Departments (13):")
    for dept, cnt in sorted(lb["department_counts"].items(), key=lambda x: -x[1]):
        print(f"    - {dept:<28s}: {cnt:5d} ({100*cnt/n_tr:5.2f}%)")
    print("  Red Flags (30 codes, sorted by count):")
    for code, cnt in sorted(lb["red_flag_counts"].items(), key=lambda x: (-x[1], x[0])):
        print(f"    - {code:<28s}: {cnt:5d}")

    print("\n[2] DIRTY & MISSING VITALS AUDIT (TRAIN vs TEST)")
    for split in ("train", "test"):
        va = rep["vitals_audit"][split]
        print(f"  --- {split.upper()} (n={va['n_rows']}) ---")
        print(
            f"    BP zero(any/both): {va['bp_zero_any']}/{va['bp_zero_both']} | "
            f"BP swapped: {va['bp_swapped']} | BP invalid/zero: {va['bp_out_of_range_or_zero']} | "
            f"BP missing(clean): {va['bp_pair_missing_after_clean']}"
        )
        print(
            f"    Temp F->C converted: {va['temp_f_in_c_col']} | Temp invalid: {va['temp_out_of_range_after_f']} | "
            f"Temp raw missing: {va['temp_missing_raw']}"
        )
        print(
            f"    HR invalid: {va['hr_out_of_range']} (raw missing {va['hr_missing_raw']}) | "
            f"SpO2 invalid: {va['spo2_out_of_range']} (raw missing {va['spo2_missing_raw']})"
        )
        print(f"    Usable vitals (0..4): {va['usable_vitals_dist']}")
        print("    Missingness by age band:")
        for band, stats in va["missing_by_age_band"].items():
            print(
                f"      {band:<8s} (n={stats['n']:5d}): BP_miss={stats['bp_pair_missing_pct']:5.1f}%, "
                f"HR_miss={stats['hr_missing_pct']:4.1f}%, Temp_miss={stats['temp_missing_pct']:4.1f}%, "
                f"SpO2_miss={stats['spo2_missing_pct']:4.1f}%"
            )

    print("\n[3] TRAIN vs TEST TEMPORAL DRIFT CHECK")
    dt_tr = rep["temporal_drift"]["train"]
    dt_te = rep["temporal_drift"]["test"]
    print(f"  Train window: {dt_tr['date_min']} .. {dt_tr['date_max']} (n={dt_tr['n_rows']})")
    print(f"  Test  window: {dt_te['date_min']} .. {dt_te['date_max']} (n={dt_te['n_rows']})")
    print(f"  Arrival mode % — Train: {dt_tr['arrival_mode_pct']} | Test: {dt_te['arrival_mode_pct']}")
    print(
        f"  Fever (Temp>=38 / Text / Either) — "
        f"Train: {dt_tr['fever_temp_ge_38_pct']}% / {dt_tr['fever_text_pct']}% / {dt_tr['fever_either_pct']}% | "
        f"Test: {dt_te['fever_temp_ge_38_pct']}% / {dt_te['fever_text_pct']}% / {dt_te['fever_either_pct']}%"
    )
    print(
        f"  Age mean/median (<3m / <12y / >=60y) — "
        f"Train: {dt_tr['age_mean']}/{dt_tr['age_median']} ({dt_tr['age_lt_3m_pct']}% / {dt_tr['age_lt_12y_pct']}% / {dt_tr['age_ge_60y_pct']}%) | "
        f"Test: {dt_te['age_mean']}/{dt_te['age_median']} ({dt_te['age_lt_3m_pct']}% / {dt_te['age_lt_12y_pct']}% / {dt_te['age_ge_60y_pct']}%)"
    )
    print(
        f"  Pregnant=Y % of all — Train: {dt_tr['pregnant_Y_pct_of_all']}% | Test: {dt_te['pregnant_Y_pct_of_all']}%"
    )
    print(
        f"  Blankness (complaint/conds/meds/any_vital) — "
        f"Train: {dt_tr['complaint_blank_pct']}%/{dt_tr['known_conditions_blank_pct']}%/{dt_tr['current_meds_blank_pct']}%/{dt_tr['any_vital_missing_pct']}% | "
        f"Test: {dt_te['complaint_blank_pct']}%/{dt_te['known_conditions_blank_pct']}%/{dt_te['current_meds_blank_pct']}%/{dt_te['any_vital_missing_pct']}%"
    )

    print("\n[4] SECTION 8 ESCALATION RULE VERIFICATION ON TRAIN")
    ev = rep["escalation_verification"]
    print(
        f"  Critical rules triggered on {ev['n_critical_triggered']} visits "
        f"(L1={ev['n_level1_triggered']}, L2={ev['n_level2_triggered']})"
    )
    print(
        f"  True emergencies caught by critical vitals alone: "
        f"{ev['n_true_emergencies_caught_by_vitals_alone']}/{ev['n_total_true_emergencies']} "
        f"(precision={ev['critical_true_emergency_precision']:.4f})"
    )
    print(
        f"  Under-triaged true emergencies when Section 8 triggers: "
        f"{ev['n_under_triaged_true_emergencies_when_critical_triggered']} (MUST BE 0)"
    )
    print(f"  L1 trigger true-level dist: {ev['level1_true_level_dist']}")
    print(f"  L2 trigger true-level dist: {ev['level2_true_level_dist']}")
    print(f"  Critical rule hits: {ev['critical_rule_hits']}")
    print(f"  Amber rules triggered: {ev['amber_triggered']} | hits: {ev['amber_rule_hits']}")

    ua = rep["unassessable_audit"]
    print(
        f"\n[5] UNASSESSABLE AUDIT (n={ua['n_unassessable']}): "
        f"usable_vitals(pair)={ua['n_usable_vitals_dist']} | "
        f"usable_vitals(sbp)={ua['n_usable_vitals_sbp_dist']} | "
        f"true_emerg={ua['unassessable_true_emergency_count']}"
    )

    al = rep["arrival_log_fcfs_baseline"]
    print(
        f"\n[6] ARRIVAL LOG FCFS BASELINE (rows={al['total_rows']}, days={al['opd_days']}): "
        f"mean_consult={al['mean_consult_minutes']}m | "
        f"emergency FCFS wait mean={al['train_emergency_fcfs_wait_mean_min']}m, "
        f"median={al['train_emergency_fcfs_wait_median_min']}m, "
        f"p90={al['train_emergency_fcfs_wait_p90_min']}m | "
        f"non-emerg mean={al['train_non_emergency_fcfs_wait_mean_min']}m"
    )
    print(sep)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Phase 0 data & rule audit for TriageGuard.")
    ap.add_argument("--data-dir", default="data", help="Path to competition data directory.")
    ap.add_argument("--out-json", default="", help="Optional path to save full audit JSON.")
    args = ap.parse_args()

    out_path = Path(args.out_json) if args.out_json else None
    rep = run_audit(Path(args.data_dir), out_json=out_path)
    print_audit_report(rep)


if __name__ == "__main__":
    main()
