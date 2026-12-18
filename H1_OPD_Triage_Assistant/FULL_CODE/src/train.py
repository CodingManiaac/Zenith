"""Phase 1 training, 5-fold stratified OOF calibration, and test submission pipeline.

Run from the pack root (e.g., ``H1_OPD_Triage_Assistant``):
    python FULL_CODE/src/train.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

FULL_CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = FULL_CODE_DIR.parent
for p in (str(FULL_CODE_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import evaluate  # noqa: E402
from src.decision_engine import (  # noqa: E402
    DEPARTMENTS,
    DecisionConfig,
    decide_triage_batch,
    route_departments_batch,
)
from src.escalation_rules import evaluate_escalation  # noqa: E402
from src.features import extract_structured_dataframe  # noqa: E402
from src.inference import TriageEngine  # noqa: E402
from src.io_adapters import BatchCSVAdapter  # noqa: E402
from src.models import (  # noqa: E402
    HAS_LIGHTGBM,
    RED_FLAG_CODES,
    FoldBundle,
    blend_emerg_into_triage,
    fit_fold_bundle,
)


def _split_flags(val: Any) -> List[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return []
    return [tok.strip().upper() for tok in s.replace(",", ";").split(";") if tok.strip()]


def _encode_targets(labels_df: pd.DataFrame) -> Dict[str, np.ndarray]:
    y_level = labels_df["triage_level"].astype(int).to_numpy() - 1  # 0..4
    y_emerg = labels_df["true_emergency"].astype(int).to_numpy()
    y_assess = labels_df["assessable"].astype(int).to_numpy()
    y_unassess = 1 - y_assess

    dept_to_idx = {d: idx for idx, d in enumerate(DEPARTMENTS)}
    y_dept = labels_df["department"].map(dept_to_idx).fillna(0).astype(int).to_numpy()

    rf_to_idx = {c: idx for idx, c in enumerate(RED_FLAG_CODES)}
    y_rf = np.zeros((len(labels_df), len(RED_FLAG_CODES)), dtype=np.int32)
    for i, raw_rf in enumerate(labels_df["red_flags"]):
        for code in _split_flags(raw_rf):
            if code in rf_to_idx:
                y_rf[i, rf_to_idx[code]] = 1

    return {
        "y_level": y_level,
        "y_emerg": y_emerg,
        "y_assess": y_assess,
        "y_unassess": y_unassess,
        "y_dept": y_dept,
        "y_rf": y_rf,
    }


def _tune_rf_thresholds_oof(
    y_rf: np.ndarray,
    rf_probs: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Tune global + shrinkage per-code thresholds on OOF to maximize red_flag_micro_F1."""
    # Step 1: global threshold sweep
    best_g_thr = 0.30
    best_g_f1 = -1.0
    for thr in np.linspace(0.10, 0.65, 23):
        pred = rf_probs >= thr
        tp = int((pred & (y_rf == 1)).sum())
        fp = int((pred & (y_rf == 0)).sum())
        fn = int((~pred & (y_rf == 1)).sum())
        f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
        if f1 > best_g_f1:
            best_g_f1 = f1
            best_g_thr = float(thr)

    # Step 2: per-code coordinate refinement (shrunk toward global threshold on rare codes)
    thresholds = np.full(y_rf.shape[1], best_g_thr, dtype=np.float64)
    total_tp = int(((rf_probs >= thresholds[None, :]) & (y_rf == 1)).sum())
    total_fp = int(((rf_probs >= thresholds[None, :]) & (y_rf == 0)).sum())
    total_fn = int(((rf_probs < thresholds[None, :]) & (y_rf == 1)).sum())

    for j in range(y_rf.shape[1]):
        yj = y_rf[:, j] == 1
        pj = rf_probs[:, j]
        n_pos = int(yj.sum())
        if n_pos < 8:
            # Very rare tail: keep conservative floor around 0.14 to recover rare flags without noisy FPs
            thresholds[j] = max(0.14, min(0.45, best_g_thr))
            continue

        cur_pred = pj >= thresholds[j]
        cur_tp = int((cur_pred & yj).sum())
        cur_fp = int((cur_pred & ~yj).sum())
        cur_fn = int((~cur_pred & yj).sum())

        base_tp = total_tp - cur_tp
        base_fp = total_fp - cur_fp
        base_fn = total_fn - cur_fn

        best_j_thr = thresholds[j]
        best_j_f1 = (2 * total_tp) / max(1, 2 * total_tp + total_fp + total_fn)
        for cand in np.linspace(0.08, 0.70, 32):
            cp = pj >= cand
            ctp = int((cp & yj).sum())
            cfp = int((cp & ~yj).sum())
            cfn = int((~cp & yj).sum())
            f1 = (2 * (base_tp + ctp)) / max(1, 2 * (base_tp + ctp) + (base_fp + cfp) + (base_fn + cfn))
            if f1 > best_j_f1 + 1e-6:
                best_j_f1 = f1
                best_j_thr = float(cand)

        if best_j_thr != thresholds[j]:
            thresholds[j] = best_j_thr
            new_pred = pj >= best_j_thr
            total_tp = base_tp + int((new_pred & yj).sum())
            total_fp = base_fp + int((new_pred & ~yj).sum())
            total_fn = base_fn + int((~new_pred & yj).sum())

    final_f1 = (2 * total_tp) / max(1, 2 * total_tp + total_fp + total_fn)
    return thresholds, float(final_f1)


def _build_submission_df(
    df: pd.DataFrame,
    struct_df: pd.DataFrame,
    escs: List[Any],
    triage_probs: np.ndarray,
    unassess_prob: np.ndarray,
    dept_probs: np.ndarray,
    rf_probs: np.ndarray,
    rf_thresholds: np.ndarray,
    cfg: DecisionConfig,
) -> pd.DataFrame:
    forced_levels = [e.forced_level for e in escs]
    amber_floors = [e.amber_floor_level for e in escs]
    ages = struct_df["age_exact_years"].tolist()

    rf_binary = rf_probs >= rf_thresholds[None, :]
    rf_idx_map = {c: idx for idx, c in enumerate(RED_FLAG_CODES)}
    for i, e in enumerate(escs):
        for code in e.forced_red_flags:
            if code in rf_idx_map:
                rf_binary[i, rf_idx_map[code]] = True

    actions, confidences, _ = decide_triage_batch(
        probs_1_to_5=triage_probs,
        p_unassess=unassess_prob,
        forced_levels=forced_levels,
        amber_floors=amber_floors,
        age_years_exact=ages,
        rf_probs=rf_probs,
        rf_detected_mask=rf_binary.any(axis=1),
        cfg=cfg,
    )

    specialty_cols = ["kw_eye", "kw_ent", "kw_dental", "kw_derm", "kw_ortho", "kw_surgery"]
    is_specialty = np.zeros(len(df), dtype=bool)
    for c in specialty_cols:
        if c in struct_df.columns:
            is_specialty |= struct_df[c].values > 0.5
    medical_mask = (~is_specialty).tolist()

    depts = route_departments_batch(
        actions=actions,
        dept_probs=dept_probs,
        dept_classes=DEPARTMENTS,
        age_years_exact=ages,
        medical_mask=medical_mask,
    )

    rf_strings: List[str] = []
    for i in range(len(df)):
        if actions[i] == "ABSTAIN":
            codes = list(escs[i].forced_red_flags)
        else:
            codes = [RED_FLAG_CODES[j] for j in range(len(RED_FLAG_CODES)) if rf_binary[i, j]]
        rf_strings.append(";".join(sorted(set(codes))))

    return pd.DataFrame(
        {
            "visit_id": df["visit_id"].astype(str).values,
            "triage_level": [str(a) for a in actions],
            "department": depts,
            "red_flags": rf_strings,
            "confidence": [round(float(c), 4) for c in confidences],
        }
    )


def _score_df_in_memory(sub_df: pd.DataFrame, truth_df: pd.DataFrame) -> Dict[str, Any]:
    """Run exact evaluate.score() on an in-memory submission DataFrame."""
    sub = sub_df.copy()
    sub["p_level"] = sub["triage_level"].map(lambda x: 0 if str(x).upper() == "ABSTAIN" else int(x))
    sub["p_dept"] = sub["department"].astype(str)
    sub["p_flags"] = sub["red_flags"].map(lambda x: sorted(set(_split_flags(x))))
    sub["p_conf"] = pd.to_numeric(sub["confidence"], errors="coerce")
    return evaluate.score(sub, truth_df)


def train_and_evaluate(
    data_dir: Path,
    models_dir: Path,
    sub_out: Path,
    n_splits: int = 5,
    random_state: int = 42,
) -> None:
    t0 = time.time()
    print(f"[TriageGuard Phase 1] Backend GBDT: {'LightGBM' if HAS_LIGHTGBM else 'HistGradientBoosting (sklearn)'}")

    train_raw = BatchCSVAdapter(data_dir / "intake_train.csv").load_dataframe()
    test_raw = BatchCSVAdapter(data_dir / "intake_test.csv").load_dataframe()
    truth_df = evaluate.load_truth(str(data_dir / "train_labels.csv"))

    # Align train_raw and truth_df identically on visit_id
    truth_indexed = truth_df.set_index("visit_id").loc[train_raw["visit_id"]].reset_index()
    targets = _encode_targets(truth_indexed)

    print(f"[1/5] Extracting structured features for train ({len(train_raw)})...")
    tr_struct = extract_structured_dataframe(train_raw)
    tr_escs = [evaluate_escalation(rec) for rec in train_raw.to_dict(orient="records")]

    n_tr = len(train_raw)
    oof_triage = np.zeros((n_tr, 5), dtype=np.float64)
    oof_emerg = np.zeros(n_tr, dtype=np.float64)
    oof_unassess = np.zeros(n_tr, dtype=np.float64)
    oof_dept = np.zeros((n_tr, len(DEPARTMENTS)), dtype=np.float64)
    oof_rf = np.zeros((n_tr, len(RED_FLAG_CODES)), dtype=np.float64)

    strat_target = np.where(targets["y_unassess"] == 1, 5, targets["y_level"])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    bundles: List[FoldBundle] = []
    for fold_id, (tr_idx, val_idx) in enumerate(skf.split(np.zeros(n_tr), strat_target)):
        ft0 = time.time()
        print(f"[2/5] Training Fold {fold_id + 1}/{n_splits} (train={len(tr_idx)}, val={len(val_idx)})...")
        bundle = fit_fold_bundle(
            fold_id=fold_id,
            tr_df=train_raw.iloc[tr_idx].reset_index(drop=True),
            tr_struct=tr_struct.iloc[tr_idx].reset_index(drop=True),
            y_level_tr=targets["y_level"][tr_idx],
            y_emerg_tr=targets["y_emerg"][tr_idx],
            y_unassess_tr=targets["y_unassess"][tr_idx],
            y_dept_tr=targets["y_dept"][tr_idx],
            y_assess_tr=targets["y_assess"][tr_idx],
            y_rf_tr=targets["y_rf"][tr_idx],
            random_state=random_state,
        )
        bundles.append(bundle)

        val_comps = bundle.predict_components(
            train_raw.iloc[val_idx].reset_index(drop=True),
            struct_df=tr_struct.iloc[val_idx].reset_index(drop=True),
        )
        oof_triage[val_idx] = val_comps["triage_probs"]
        oof_emerg[val_idx] = val_comps["emerg_prob"]
        oof_unassess[val_idx] = val_comps["unassess_prob"]
        oof_dept[val_idx] = val_comps["dept_probs"]
        oof_rf[val_idx] = val_comps["rf_probs"]
        print(f"      Fold {fold_id + 1} finished in {time.time() - ft0:.1f}s")

    print("[3/5] Tuning red-flag thresholds & Bayes decision calibration on OOF...")
    rf_thresholds, oof_rf_f1 = _tune_rf_thresholds_oof(targets["y_rf"], oof_rf)
    print(f"      OOF Red-Flag Micro-F1 (post-threshold): {oof_rf_f1:.4f}")

    # Tune probability blend & Bayes cost multipliers on OOF
    best_score = -1.0
    best_params: Dict[str, Any] = {}
    best_oof_sub: pd.DataFrame | None = None

    for ew in (0.45, 0.65):
        for temp in (0.95, 1.15):
            cal_tri = blend_emerg_into_triage(oof_triage, oof_emerg, emerg_weight=ew, temp=temp)
            for em_mult in (0.95, 1.15, 1.35):
                for abs_mult in (0.95, 1.15):
                    for abs_min_p in (0.28, 0.36):
                        for amber_floor in (False, True):
                            cfg = DecisionConfig(
                                emerg_cost_multiplier=em_mult,
                                abstain_cost_multiplier=abs_mult,
                                abstain_min_prob=abs_min_p,
                                rf_escalate_prob=0.50,
                                l1_prob_threshold=0.45,
                                enforce_amber_floor=amber_floor,
                            )
                            sub_cand = _build_submission_df(
                                df=train_raw,
                                struct_df=tr_struct,
                                escs=tr_escs,
                                triage_probs=cal_tri,
                                unassess_prob=oof_unassess,
                                dept_probs=oof_dept,
                                rf_probs=oof_rf,
                                rf_thresholds=rf_thresholds,
                                cfg=cfg,
                            )
                            res = _score_df_in_memory(sub_cand, truth_indexed)
                            if res["primary_score"] > best_score:
                                best_score = res["primary_score"]
                                best_params = {
                                    "emerg_blend_weight": ew,
                                    "triage_temp": temp,
                                    "cfg": cfg,
                                    "res": res,
                                }
                                best_oof_sub = sub_cand

    assert best_oof_sub is not None
    print(
        f"      Best OOF Decision Config: emerg_blend={best_params['emerg_blend_weight']}, "
        f"temp={best_params['triage_temp']}, cfg={best_params['cfg']}"
    )
    models_dir.mkdir(parents=True, exist_ok=True)
    oof_path = models_dir / "oof_predictions.csv"
    best_oof_sub.to_csv(oof_path, index=False, encoding="utf-8")

    # Run official evaluate.py loader & scorer on saved OOF file
    print("\n[4/5] OFFICIAL 5-FOLD OOF EVALUATION (via evaluate.py)")
    sub_loaded = evaluate.load_submission(str(oof_path))
    oof_res = evaluate.score(sub_loaded, truth_df)
    evaluate.report(oof_res)
    with open(models_dir / "oof_score.json", "w", encoding="utf-8") as f:
        json.dump(oof_res, f, indent=2)

    # Chronological Last-20% Check (sorted by arrival_ts)
    order = np.argsort(pd.to_datetime(train_raw["arrival_ts"]).to_numpy())
    cut = int(0.80 * n_tr)
    last20_ids = set(train_raw.iloc[order[cut:]]["visit_id"].astype(str))
    sub_last20 = sub_loaded[sub_loaded["visit_id"].isin(last20_ids)].copy()
    truth_last20 = truth_df[truth_df["visit_id"].isin(last20_ids)].copy()
    print("\n[4b] CHRONOLOGICAL LAST-20% HOLDOUT CHECK (later monsoon window)")
    chrono_res = evaluate.score(sub_last20, truth_last20)
    evaluate.report(chrono_res)

    # Save unified TriageEngine artifact & generate test submission
    engine = TriageEngine(
        bundles=bundles,
        decision_cfg=best_params["cfg"],
        rf_thresholds=rf_thresholds,
        emerg_blend_weight=best_params["emerg_blend_weight"],
        triage_temp=best_params["triage_temp"],
    )
    model_path = engine.save(models_dir / "triage_engine.joblib")
    print(f"\n[5/5] Saved TriageEngine to {model_path}")

    test_pred = engine.predict_batch(test_raw)
    sub_out.parent.mkdir(parents=True, exist_ok=True)
    test_pred.to_csv(sub_out, index=False, encoding="utf-8")

    # Validate submission format with official evaluate.load_submission()
    validated_sub = evaluate.load_submission(str(sub_out))
    print(f"Validated test submission: {sub_out} ({len(validated_sub)} rows)")
    print("Test triage_level distribution:")
    print(test_pred["triage_level"].value_counts().sort_index().to_string())
    print("Test department distribution:")
    print(test_pred["department"].replace("", "<ABSTAIN_EMPTY>").value_counts().to_string())
    n_test_rf_rows = int((test_pred["red_flags"].str.strip() != "").sum())
    print(f"Test visits with >=1 predicted red flag: {n_test_rf_rows}/{len(test_pred)}")
    print(f"Total Phase 1 pipeline time: {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train TriageGuard Phase 1 pipeline and generate submission.")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--out", default="submission/H1_predictions.csv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train_and_evaluate(
        data_dir=Path(args.data_dir),
        models_dir=Path(args.models_dir),
        sub_out=Path(args.out),
        n_splits=args.folds,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
