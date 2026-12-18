"""OPD 2-Doctor Discrete-Event Queue Simulator & Wait-Time Stretch Goal.

Validates against ``data/arrival_log.csv`` FCFS timestamps, then simulates
TriageGuard priority queueing (L1 -> ABSTAIN -> L2 -> L3 -> L4 -> L5)
across all 38 OPD days (30,327 visits) to quantify wait-time reduction for
true emergencies.

Run from the pack root:
    python FULL_CODE/src/queue_simulator.py
"""
from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

PRIORITY_MAP: Dict[str, float] = {
    "1": 1.0,
    "ABSTAIN": 1.5,
    "2": 2.0,
    "3": 3.0,
    "4": 4.0,
    "5": 5.0,
}


def simulate_two_doctor_queue(
    day_df: pd.DataFrame,
    use_priority: bool = True,
    aging_step_minutes: float | None = None,
) -> np.ndarray:
    """Simulate 2-doctor OPD queue for one day; return wait_minutes array aligned to day_df.

    When ``aging_step_minutes`` is set (e.g., 20.0), routine L3–L5 patients gain
    1 priority tier per ``aging_step_minutes`` waited (capped strictly below L2 at 2.1)
    so Level 5 patients never starve while true emergencies stay untouched at the front.
    """
    n = len(day_df)
    arr_sec = day_df["arr_sec"].to_numpy(dtype=np.float64)
    dur_sec = day_df["consult_minutes"].to_numpy(dtype=np.float64) * 60.0
    tokens = day_df["token_no"].to_numpy(dtype=np.int64)
    if use_priority:
        prio = day_df["priority_rank"].to_numpy(dtype=np.float64)
    else:
        prio = np.zeros(n, dtype=np.float64)

    order = np.lexsort((tokens, arr_sec))
    waits_min = np.zeros(n, dtype=np.float64)

    if aging_step_minutes is None:
        # Min-heap of waiting patients: (priority, arr_sec, token_no, orig_idx)
        wait_heap: List[Tuple[float, float, int, int]] = []
        doc_free = [0.0, 0.0]
        ptr = 0
        served = 0

        while served < n:
            doc_idx = 0 if doc_free[0] <= doc_free[1] else 1
            t_cur = doc_free[doc_idx]

            while ptr < n and arr_sec[order[ptr]] <= t_cur + 1e-9:
                idx = int(order[ptr])
                heapq.heappush(wait_heap, (float(prio[idx]), float(arr_sec[idx]), int(tokens[idx]), idx))
                ptr += 1

            if not wait_heap:
                next_idx = int(order[ptr])
                next_arr = float(arr_sec[next_idx])
                while ptr < n and arr_sec[order[ptr]] <= next_arr + 1e-9:
                    idx = int(order[ptr])
                    heapq.heappush(wait_heap, (float(prio[idx]), float(arr_sec[idx]), int(tokens[idx]), idx))
                    ptr += 1
                t_cur = max(t_cur, next_arr)

            _, a_s, _, p_idx = heapq.heappop(wait_heap)
            start_s = max(t_cur, a_s)
            waits_min[p_idx] = (start_s - a_s) / 60.0
            doc_free[doc_idx] = start_s + float(dur_sec[p_idx])
            served += 1
        return waits_min

    # Dynamic priority-aging queue (prevents Level 5 starvation)
    waiting: List[int] = []
    doc_free = [0.0, 0.0]
    ptr = 0
    served = 0
    aging_sec = max(60.0, float(aging_step_minutes) * 60.0)

    while served < n:
        doc_idx = 0 if doc_free[0] <= doc_free[1] else 1
        t_cur = doc_free[doc_idx]

        while ptr < n and arr_sec[order[ptr]] <= t_cur + 1e-9:
            waiting.append(int(order[ptr]))
            ptr += 1

        if not waiting:
            next_arr = float(arr_sec[int(order[ptr])])
            while ptr < n and arr_sec[order[ptr]] <= next_arr + 1e-9:
                waiting.append(int(order[ptr]))
                ptr += 1
            t_cur = max(t_cur, next_arr)

        # Pick lowest effective priority among waiting patients
        best_pos = 0
        best_key = (999.0, 0.0, 0)
        for pos, idx in enumerate(waiting):
            base_p = float(prio[idx])
            a_s = float(arr_sec[idx])
            if base_p <= 2.0:
                eff_p = base_p
            else:
                waited = max(0.0, t_cur - a_s)
                eff_p = max(2.1, base_p - (waited / aging_sec))
            key = (eff_p, a_s, int(tokens[idx]))
            if key < best_key:
                best_key = key
                best_pos = pos

        p_idx = waiting.pop(best_pos)
        a_s = float(arr_sec[p_idx])
        start_s = max(t_cur, a_s)
        waits_min[p_idx] = (start_s - a_s) / 60.0
        doc_free[doc_idx] = start_s + float(dur_sec[p_idx])
        served += 1

    return waits_min


def _summarize_waits(waits: np.ndarray) -> Dict[str, float]:
    if len(waits) == 0:
        return {"n": 0, "mean_min": 0.0, "median_min": 0.0, "p90_min": 0.0, "max_min": 0.0}
    return {
        "n": int(len(waits)),
        "mean_min": round(float(np.mean(waits)), 2),
        "median_min": round(float(np.median(waits)), 2),
        "p90_min": round(float(np.quantile(waits, 0.90)), 2),
        "max_min": round(float(np.max(waits)), 2),
    }


def run_wait_time_analysis(
    data_dir: Path,
    oof_pred_path: Path,
    test_pred_path: Path,
    out_json: Path | None = None,
) -> Dict[str, Any]:
    arr = pd.read_csv(data_dir / "arrival_log.csv", encoding="utf-8")
    truth = pd.read_csv(data_dir / "train_labels.csv", dtype=str, keep_default_na=False, encoding="utf-8")
    oof = pd.read_csv(oof_pred_path, dtype=str, keep_default_na=False, encoding="utf-8")
    test_p = pd.read_csv(test_pred_path, dtype=str, keep_default_na=False, encoding="utf-8")

    # Combine OOF train predictions + test predictions so every day in arrival_log has TriageGuard priority
    all_preds = pd.concat(
        [
            oof[["visit_id", "triage_level"]].assign(split="train"),
            test_p[["visit_id", "triage_level"]].assign(split="test"),
        ],
        ignore_index=True,
    )
    df = arr.merge(all_preds, on="visit_id", how="left")
    df = df.merge(
        truth[["visit_id", "triage_level", "true_emergency"]].rename(
            columns={"triage_level": "true_level"}
        ),
        on="visit_id",
        how="left",
    )

    df["pred_level"] = df["triage_level"].fillna("4").astype(str).str.strip().str.upper()
    df["priority_rank"] = df["pred_level"].map(PRIORITY_MAP).fillna(4.0)

    arr_dt = pd.to_datetime(df["arrival_ts"])
    fcfs_dt = pd.to_datetime(df["fcfs_consult_start_ts"])
    day_start = pd.to_datetime(df["opd_date"] + "T08:00:00")
    df["arr_sec"] = (arr_dt - day_start).dt.total_seconds()
    df["fcfs_logged_wait_min"] = (fcfs_dt - arr_dt).dt.total_seconds() / 60.0

    fcfs_sim_wait = np.zeros(len(df), dtype=np.float64)
    prio_sim_wait = np.zeros(len(df), dtype=np.float64)
    aged_sim_wait = np.zeros(len(df), dtype=np.float64)

    for _, day_idx in df.groupby("opd_date", sort=True).groups.items():
        idx_arr = np.asarray(list(day_idx), dtype=np.int64)
        sub = df.iloc[idx_arr]
        fcfs_sim_wait[idx_arr] = simulate_two_doctor_queue(sub, use_priority=False)
        prio_sim_wait[idx_arr] = simulate_two_doctor_queue(sub, use_priority=True)
        aged_sim_wait[idx_arr] = simulate_two_doctor_queue(sub, use_priority=True, aging_step_minutes=20.0)

    df["fcfs_sim_wait_min"] = fcfs_sim_wait
    df["prio_sim_wait_min"] = prio_sim_wait
    df["aged_sim_wait_min"] = aged_sim_wait

    # Simulator fidelity check vs logged fcfs_consult_start_ts
    sim_mae = float(np.mean(np.abs(df["fcfs_sim_wait_min"] - df["fcfs_logged_wait_min"])))

    # Train split (exact ground-truth true_emergency == 1)
    tr = df[df["split"] == "train"].copy()
    tr_em = tr[tr["true_emergency"] == "1"]
    tr_non = tr[tr["true_emergency"] == "0"]
    tr_l1 = tr[tr["true_level"] == "1"]
    tr_l2 = tr[tr["true_level"] == "2"]

    fcfs_em_mean = float(tr_em["fcfs_logged_wait_min"].mean())
    prio_em_mean = float(tr_em["prio_sim_wait_min"].mean())
    reduction_pct = 100.0 * (fcfs_em_mean - prio_em_mean) / max(1e-6, fcfs_em_mean)

    # Test split (predicted emergencies)
    te = df[df["split"] == "test"].copy()
    te_em = te[te["pred_level"].isin(["1", "2"])]

    # Per-true-level wait breakdown on train
    by_true_level = {}
    for lvl in ["1", "2", "3", "4", "5"]:
        sub = tr[tr["true_level"] == lvl]
        by_true_level[lvl] = {
            "fcfs": _summarize_waits(sub["fcfs_logged_wait_min"].to_numpy()),
            "triageguard": _summarize_waits(sub["prio_sim_wait_min"].to_numpy()),
            "triageguard_anti_starvation": _summarize_waits(sub["aged_sim_wait_min"].to_numpy()),
        }

    summary: Dict[str, Any] = {
        "total_visits_simulated": int(len(df)),
        "opd_days": int(df["opd_date"].nunique()),
        "fcfs_simulator_mae_vs_logged_min": round(sim_mae, 4),
        "train_true_emergencies": {
            "fcfs_logged": _summarize_waits(tr_em["fcfs_logged_wait_min"].to_numpy()),
            "triageguard_priority": _summarize_waits(tr_em["prio_sim_wait_min"].to_numpy()),
            "mean_wait_reduction_min": round(fcfs_em_mean - prio_em_mean, 2),
            "mean_wait_reduction_pct": round(reduction_pct, 2),
        },
        "train_level1_resuscitation": {
            "fcfs_logged": _summarize_waits(tr_l1["fcfs_logged_wait_min"].to_numpy()),
            "triageguard_priority": _summarize_waits(tr_l1["prio_sim_wait_min"].to_numpy()),
        },
        "train_level2_emergent": {
            "fcfs_logged": _summarize_waits(tr_l2["fcfs_logged_wait_min"].to_numpy()),
            "triageguard_priority": _summarize_waits(tr_l2["prio_sim_wait_min"].to_numpy()),
        },
        "train_non_emergencies": {
            "fcfs_logged": _summarize_waits(tr_non["fcfs_logged_wait_min"].to_numpy()),
            "triageguard_priority": _summarize_waits(tr_non["prio_sim_wait_min"].to_numpy()),
        },
        "train_by_true_level": by_true_level,
        "test_predicted_emergencies": {
            "fcfs_logged": _summarize_waits(te_em["fcfs_logged_wait_min"].to_numpy()),
            "triageguard_priority": _summarize_waits(te_em["prio_sim_wait_min"].to_numpy()),
        },
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulate OPD wait-time reduction under TriageGuard.")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--oof", default="models/oof_predictions.csv")
    ap.add_argument("--test-pred", default="submission/H1_predictions.csv")
    ap.add_argument("--out", default="models/wait_time_summary.json")
    args = ap.parse_args()

    res = run_wait_time_analysis(
        data_dir=Path(args.data_dir),
        oof_pred_path=Path(args.oof),
        test_pred_path=Path(args.test_pred),
        out_json=Path(args.out),
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
